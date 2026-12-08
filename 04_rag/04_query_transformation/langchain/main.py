"""
[주제] 질의 변환(Multi-query, HyDE, 질의 분해) — LangChain

학습 목표
- 사용자 질문을 그대로 검색하지 않고 LLM으로 바꿔 검색하는 세 방법을 비교한다.
- 각 방법이 만든 질의와 검색 결과가 원래 질문 검색(기준선)과 어떻게 다른지 본다.

핵심 개념
- Multi-query: 질문을 여러 표현으로 바꿔 각각 검색하고 합집합을 쓴다. 표현 차이로 놓치는 청크를 줄인다.
  LangChain 기본 제공 `MultiQueryRetriever`(langchain_classic)를 쓴다.
- HyDE(Hypothetical Document Embeddings): 질문 대신 "그럴듯한 가상 답변 문단"을 임베딩해 검색한다.
  질문(의문문)보다 답 문단이 문서 청크와 문체가 비슷해 벡터가 가까워진다는 아이디어다.
  LangChain v1에는 HyDE 전용 구성 요소가 없어(옛 HypotheticalDocumentEmbedder는 classic의 LLMChain 기반) LCEL로 직접 잇는다.
- 질의 분해: 여러 조건이 섞인 질문을 하위 질문으로 나눠 따로 검색한 뒤 모은 문맥으로 원래 질문에 답한다.
  두 라이브러리 모두 같은 동작을 보장하려고 LLM 호출 + 줄 나누기로 직접 구현한다.
- Runnable/LCEL: `prompt | llm | parser`처럼 단계를 파이프로 잇는 LangChain의 실행 단위.

실행 미검증: 사용자 결정으로 Ollama에 접속해 실행하지 않았다(py_compile·import 확인만).

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/04_query_transformation/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]

ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"
MQ_PROMPT = "다음 질문을 사내 문서 검색에 쓸 수 있게 서로 다른 표현의 한국어 질문 3개로 바꿔라. 한 줄에 하나씩, 번호 없이 질문만 써라.\n\n질문: {question}"
HYDE_PROMPT = "다음 질문에 답하는 사내 규정 문단을 3문장으로 지어 써라. 사실 여부는 신경 쓰지 말고 문서처럼 써라.\n\n질문: {question}"
DECOMP_PROMPT = "다음 질문에 답하려면 무엇을 따로 찾아야 하는지 하위 질문 2~3개로 나눠라. 한 줄에 하나씩, 번호 없이 질문만 써라.\n\n질문: {question}"

MQ_Q = "노트북을 잃어버렸는데 뭘 해야 하나요?"
HYDE_Q = "계정이 잠겼을 때 바로 풀려면?"
DECOMP_Q = "재택근무 중에 화상회의로 기밀 자료를 보여 주려면 어떤 조건을 지켜야 하나요?"

SCORE_KIND = "cosine"  # InMemoryVectorStore 기본 유사도 = 코사인


# ---------------------------------------------------------------------------
# 0. 청크 만들기 — 두 구현이 글자 단위로 같은 청크를 쓰도록 라이브러리 분할기 없이 직접 나눈다.
# ---------------------------------------------------------------------------
def load_chunks() -> list[Document]:
    chunks: list[Document] = []
    for path in MAIN_CORPUS:
        section = ""
        n = 0
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            para = para.strip()
            if not para:
                continue
            lines = para.split("\n")
            if lines[0].startswith("#"):
                section = lines[0].lstrip("# ").strip()
                para = "\n".join(lines[1:]).strip()
                if not para:
                    continue
            if len(para) < 20:
                continue
            cid = f"{path.stem}-{n:02d}"
            n += 1
            # Document.id를 청크 id로 두면 저장소 안에서도 같은 id로 찾을 수 있다.
            chunks.append(Document(id=cid, page_content=para, metadata={"id": cid, "source": path.name, "section": section}))
    return chunks


def clean_lines(text: str, max_n: int) -> list[str]:
    """LLM 출력 줄 정리(두 구현 같은 규칙): strip → 빈 줄 제거 → 앞 번호·기호 제거 → 최대 개수로 자르기."""
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^(?:\d+[.)]|[-*•])\s*", "", line.strip()).strip()
        if line:
            out.append(line)
    return out[:max_n]


def print_hits(hits: list[tuple[Document, float | None]], indent: str = "  ") -> None:
    for doc, score in hits:
        s = f"{score:.4f} ({SCORE_KIND})" if score is not None else "점수 없음"
        print(f"{indent}[{doc.metadata['id']}] {s} | {doc.page_content[:60].replace(chr(10), ' ')}")


def answer(llm_chain, question: str, docs: list[Document]) -> str:
    context = "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in docs)
    return llm_chain.invoke({"context": context, "question": question})


class PrintingRetriever(BaseRetriever):
    """질의 하나당 top k를 찾고 (질의, 청크 id, 점수)를 print하는 얇은 Retriever.

    MultiQueryRetriever는 하위 retriever가 돌려준 Document만 받아 점수가 사라진다.
    각 질의가 무엇을 찾았는지 보이려고 검색 시점에 점수를 print한다.
    점수를 metadata에 넣지 않는 이유: 같은 청크라도 점수가 달라지면 Document가 서로 달라져
    MultiQueryRetriever의 중복 제거(Document 동등 비교)가 깨진다.
    """

    store: InMemoryVectorStore
    k: int = 3

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        hits = self.store.similarity_search_with_score(query, k=self.k)
        print(f"  질의: {query}")
        print_hits(hits, indent="    ")
        return [d for d, _ in hits]


def main() -> None:
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    chunks = load_chunks()
    store = InMemoryVectorStore(emb)
    # page_content만 임베딩된다(metadata는 임베딩에 들어가지 않음).
    store.add_documents(chunks)
    print(f"청크 {len(chunks)}개 색인 완료\n")

    answer_chain = PromptTemplate.from_template(ANSWER_PROMPT) | llm | StrOutputParser()
    results: list[tuple[str, str, str, list[str]]] = []  # (단계, 질문, 답변, 근거 id)

    def baseline(question: str) -> None:
        """기준선: 원래 질문을 그대로 임베딩해 top 3. 각 방법과 비교할 기준."""
        print(f"--- 기준선: {question}")
        hits = store.similarity_search_with_score(question, k=3)
        print_hits(hits)
        docs = [d for d, _ in hits]
        ans = answer(answer_chain, question, docs)
        print(f"  답변: {ans}\n")
        results.append(("기준선", question, ans, [d.metadata["id"] for d in docs]))

    # -----------------------------------------------------------------------
    # A. Multi-query — MultiQueryRetriever(기본 제공)
    # -----------------------------------------------------------------------
    print("=" * 70 + "\nA. Multi-query\n" + "=" * 70)
    baseline(MQ_Q)
    # from_llm(prompt=MQ_PROMPT)도 되지만 그 경우 기본 파서(LineListOutputParser)는 빈 줄만 지우고
    # 번호 제거·개수 제한을 하지 않는다. 두 구현의 줄 정리 규칙을 맞추려고 llm_chain을 직접 넘긴다.
    mq_chain = PromptTemplate.from_template(MQ_PROMPT) | llm | StrOutputParser() | RunnableLambda(lambda t: clean_lines(t, 3))
    mq = MultiQueryRetriever(
        retriever=PrintingRetriever(store=store, k=3),
        llm_chain=mq_chain,
        include_original=True,  # 주의: 원래 질문은 생성 질의 "뒤"에 붙는다(라이브러리 동작).
    )
    print(f"--- Multi-query: {MQ_Q} (생성 3개 → 원래 질문 순서로 검색)")
    union = mq.invoke(MQ_Q)  # 질의별 top 3 → 첫 등장 순서 유지 + 중복 제거
    print(f"  합집합 {len(union)}개: {[d.metadata['id'] for d in union]}")
    top5 = union[:5]
    print(f"  답변에 쓸 상위 5개: {[d.metadata['id'] for d in top5]}")
    ans = answer(answer_chain, MQ_Q, top5)
    print(f"  답변: {ans}\n")
    results.append(("Multi-query", MQ_Q, ans, [d.metadata["id"] for d in top5]))

    # -----------------------------------------------------------------------
    # B. HyDE — LCEL로 직접: 가상 문단 생성 → 가상 문단만 임베딩해 검색
    # -----------------------------------------------------------------------
    print("=" * 70 + "\nB. HyDE\n" + "=" * 70)
    baseline(HYDE_Q)
    hyde_chain = PromptTemplate.from_template(HYDE_PROMPT) | llm | StrOutputParser()
    hypo = hyde_chain.invoke({"question": HYDE_Q}).strip()
    print(f"--- HyDE: {HYDE_Q}\n  가상 문단: {hypo}")
    # 원래 질문은 섞지 않는다: 가상 문단 텍스트만 임베딩된다.
    hits = store.similarity_search_with_score(hypo, k=3)
    print_hits(hits)
    docs = [d for d, _ in hits]
    ans = answer(answer_chain, HYDE_Q, docs)  # 답변은 원래 질문으로 한다
    print(f"  답변: {ans}\n")
    results.append(("HyDE", HYDE_Q, ans, [d.metadata["id"] for d in docs]))

    # -----------------------------------------------------------------------
    # C. 질의 분해 — LLM 호출 + 줄 나누기로 직접 구현
    # -----------------------------------------------------------------------
    print("=" * 70 + "\nC. 질의 분해\n" + "=" * 70)
    baseline(DECOMP_Q)
    decomp_chain = PromptTemplate.from_template(DECOMP_PROMPT) | llm | StrOutputParser()
    subs = clean_lines(decomp_chain.invoke({"question": DECOMP_Q}), 3)
    print(f"--- 질의 분해: {DECOMP_Q}\n  하위 질문 {len(subs)}개: {subs}")
    docs, seen = [], set()
    for sub in subs:
        hits = store.similarity_search_with_score(sub, k=2)
        print(f"  하위 질문: {sub}")
        print_hits(hits, indent="    ")
        for d, _ in hits:
            if d.metadata["id"] not in seen:
                seen.add(d.metadata["id"])
                docs.append(d)
    print(f"  모은 청크(중복 제거) {len(docs)}개: {[d.metadata['id'] for d in docs]}")
    ans = answer(answer_chain, DECOMP_Q, docs)  # 하위 질문이 아니라 원래 질문에 답한다
    print(f"  답변: {ans}\n")
    results.append(("질의 분해", DECOMP_Q, ans, [d.metadata["id"] for d in docs]))

    print("=" * 70 + "\n요약: 질문별 답변과 근거 청크 id\n" + "=" * 70)
    for step, q, a, ids in results:
        print(f"[{step}] {q}\n  근거: {ids}\n  답변: {a}\n")


if __name__ == "__main__":
    main()
