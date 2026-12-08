"""
[주제] Corrective RAG(CRAG) — LangChain(LangGraph)

학습 목표
- 검색한 청크를 LLM이 하나씩 평가(correct / ambiguous / incorrect)하고, 평가 결과에 따라 흐름을 바꾸는 보정 RAG를 본다.
  - CORRECT: correct 청크가 하나라도 있으면 correct 청크만 근거로 답한다.
  - AMBIGUOUS: correct는 없고 ambiguous가 있으면 내부 청크(ambiguous) + 재작성 질문으로 찾은 외부 결과를 함께 쓴다.
  - INCORRECT: 모두 incorrect면 내부 결과를 버리고 재작성 질문으로 찾은 외부 결과만 쓴다.
- 원 논문의 웹 검색 대신 로컬 "외부 출처"(복리후생 FAQ HTML의 Q&A 3개)를 별도 벡터 저장소로 검색한다(오프라인·무료).

핵심 개념
- StateGraph(LangGraph): 공유 상태(dict)를 노드(함수)들이 읽고 고쳐 가며 흐르는 그래프. 노드는 바꾼 키만 dict로 돌려준다.
- 조건부 엣지(add_conditional_edges): 상태를 보고 다음 노드 이름을 고르는 함수. CRAG의 "판정 → 분기"가 여기서 드러난다.
- 구조화 출력(with_structured_output): LLM 답을 Pydantic 모델로 받아 score 값이 세 가지 중 하나로 고정되게 한다.

실행 미검증: 사용자 결정으로 Ollama에 접속해 실행하지 않았다(py_compile·import 확인만).

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/08_crag/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
from pathlib import Path
from typing import Literal, TypedDict

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
EXTERNAL_HTML = Path("data/parsing/benefits_faq.html")

ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"
GRADE_PROMPT = "질문에 대해 다음 문서를 평가하라. 질문의 답이 들어 있으면 correct, 관련은 있지만 답이 불충분하면 ambiguous, 관련이 없으면 incorrect.\n\n질문: {question}\n\n문서: {document}"
REWRITE_PROMPT = "다음 질문을 회사 복리후생·인사 FAQ 검색에 맞는 한 문장으로 다시 써라. 질문만 출력하라.\n\n질문: {question}"

QUESTIONS = [
    "MFA에 쓸 수 있는 인증 수단은 무엇인가요?",
    "자기계발비는 1년에 얼마까지 지원되나요?",
    "개인 휴대폰으로 회사 메일을 보려면 회사가 내 사진도 볼 수 있나요?",
]

SCORE_KIND = "cosine"  # InMemoryVectorStore 기본 유사도 = 코사인


# ---------------------------------------------------------------------------
# 0. 데이터 준비
# ---------------------------------------------------------------------------
def load_chunks() -> list[Document]:
    """내부 출처 청크 — 두 구현이 글자 단위로 같은 청크를 쓰도록 라이브러리 분할기 없이 직접 나눈다."""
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
            chunks.append(Document(id=cid, page_content=para, metadata={"id": cid, "source": path.name, "section": section}))
    return chunks


def load_external() -> list[Document]:
    """외부 출처 — FAQ HTML의 <main> 안에서 'Q.'로 시작하는 <h2>와 바로 다음 형제 요소(답)를 한 문서로 묶는다.

    답은 <p>일 때도 있고 <ul>(목록)일 때도 있어서 태그를 가리지 않고 다음 형제 요소를 쓴다.
    목록 항목은 get_text(" ")로 공백 하나씩 띄워 한 줄로 만든다. <nav>·<footer>·<script>는 <main> 밖이라 자연히 빠진다.
    """
    soup = BeautifulSoup(EXTERNAL_HTML.read_text(encoding="utf-8"), "html.parser")
    docs: list[Document] = []
    for h2 in soup.select("main > h2"):
        q = h2.get_text(strip=True)
        if not q.startswith("Q."):
            continue
        ans = h2.find_next_sibling()
        fid = f"faq-{len(docs):02d}"
        text = f"{q}\n{ans.get_text(' ', strip=True)}"
        docs.append(Document(id=fid, page_content=text, metadata={"id": fid, "source": EXTERNAL_HTML.name, "section": ""}))
    return docs


def print_hits(hits: list[tuple[Document, float]], indent: str = "  ") -> None:
    for doc, score in hits:
        print(f"{indent}[{doc.metadata['id']}] {score:.4f} ({SCORE_KIND}) | {doc.page_content[:60].replace(chr(10), ' ')}")


# ---------------------------------------------------------------------------
# 1. 그래프 상태와 구조화 출력 스키마
# ---------------------------------------------------------------------------
class Grade(BaseModel):
    """청크 하나에 대한 평가. Literal이라 LLM이 세 값 말고는 낼 수 없다(JSON 스키마로 강제)."""

    score: Literal["correct", "ambiguous", "incorrect"]


class CRAGState(TypedDict, total=False):
    question: str
    hits: list[tuple[Document, float]]  # 내부 검색 결과(청크, 점수)
    kept: list[Document]                # 판정 후 남길 내부 청크
    verdict: str                        # CORRECT | AMBIGUOUS | INCORRECT
    rewritten: str                      # 외부 검색용 재작성 질문
    external: list[Document]            # 외부 검색 결과
    answer: str
    evidence: list[str]                 # 답변에 쓴 청크 id


def build_graph(llm: ChatOllama, store: InMemoryVectorStore, ext_store: InMemoryVectorStore):
    grader = PromptTemplate.from_template(GRADE_PROMPT) | llm.with_structured_output(Grade)
    rewriter = PromptTemplate.from_template(REWRITE_PROMPT) | llm | StrOutputParser()
    answerer = PromptTemplate.from_template(ANSWER_PROMPT) | llm | StrOutputParser()

    def retrieve(state: CRAGState) -> CRAGState:
        """내부 출처(MAIN_CORPUS) 벡터 검색 top 3."""
        hits = store.similarity_search_with_score(state["question"], k=3)
        print("[retrieve] 내부 검색 top 3")
        print_hits(hits)
        return {"hits": hits}

    def grade(state: CRAGState) -> CRAGState:
        """청크마다 LLM 평가 → 명세의 판정 규칙으로 CORRECT/AMBIGUOUS/INCORRECT를 정한다."""
        print("[grade] 청크별 평가")
        graded: list[tuple[Document, str]] = []
        for doc, _ in state["hits"]:
            # 평가에는 본문만 넣는다(임베딩과 같은 기준).
            s = grader.invoke({"question": state["question"], "document": doc.page_content}).score
            print(f"  [{doc.metadata['id']}] {s}")
            graded.append((doc, s))
        scores = [s for _, s in graded]
        if "correct" in scores:
            verdict, kept = "CORRECT", [d for d, s in graded if s == "correct"]
        elif all(s == "incorrect" for s in scores):
            verdict, kept = "INCORRECT", []
        else:
            verdict, kept = "AMBIGUOUS", [d for d, s in graded if s in ("correct", "ambiguous")]
        print(f"  판정: {verdict} / 남긴 내부 청크: {[d.metadata['id'] for d in kept]}")
        return {"verdict": verdict, "kept": kept}

    def route(state: CRAGState) -> str:
        """조건부 엣지: CORRECT면 바로 답변, 아니면 질문 재작성 → 외부 검색으로 보정."""
        return "generate" if state["verdict"] == "CORRECT" else "rewrite"

    def rewrite(state: CRAGState) -> CRAGState:
        """외부 출처(복리후생·인사 FAQ)에 맞게 질문을 다시 쓴다."""
        q2 = rewriter.invoke({"question": state["question"]}).strip()
        print(f"[rewrite] 재작성 질문: {q2}")
        return {"rewritten": q2}

    def external_search(state: CRAGState) -> CRAGState:
        """외부 출처 벡터 검색 top 2(웹 검색 대신 로컬 FAQ)."""
        hits = ext_store.similarity_search_with_score(state["rewritten"], k=2)
        print("[external_search] 외부 검색 top 2")
        print_hits(hits)
        return {"external": [d for d, _ in hits]}

    def generate(state: CRAGState) -> CRAGState:
        """남긴 내부 청크 + 외부 Q&A를 "[id] text"로 이어 붙여 답한다."""
        docs = state.get("kept", []) + state.get("external", [])
        context = "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in docs)
        ans = answerer.invoke({"context": context, "question": state["question"]})
        ids = [d.metadata["id"] for d in docs]
        print(f"[generate] 근거: {ids}\n  답변: {ans}")
        return {"answer": ans, "evidence": ids}

    g = StateGraph(CRAGState)
    for name, fn in [("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite),
                     ("external_search", external_search), ("generate", generate)]:
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route, ["generate", "rewrite"])
    g.add_edge("rewrite", "external_search")
    g.add_edge("external_search", "generate")
    g.add_edge("generate", END)
    return g.compile()


def main() -> None:
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 내부·외부 출처를 서로 다른 저장소에 둔다: 외부 검색은 보정 단계에서만 따로 부른다.
    chunks = load_chunks()
    store = InMemoryVectorStore(emb)
    store.add_documents(chunks)  # page_content만 임베딩된다
    external = load_external()
    ext_store = InMemoryVectorStore(emb)
    ext_store.add_documents(external)
    print(f"내부 청크 {len(chunks)}개, 외부 Q&A {len(external)}개 색인 완료")
    for d in external:
        print(f"  [{d.metadata['id']}] {d.page_content[:60].replace(chr(10), ' ')}")

    app = build_graph(llm, store, ext_store)
    results = []
    for q in QUESTIONS:
        print("\n" + "=" * 70 + f"\n질문: {q}\n" + "=" * 70)
        out = app.invoke({"question": q})
        results.append((q, out["verdict"], out["answer"], out["evidence"]))

    print("\n" + "=" * 70 + "\n요약: 질문별 판정·답변·근거 청크 id\n" + "=" * 70)
    for q, v, a, ids in results:
        print(f"{q}\n  판정: {v}\n  근거: {ids}\n  답변: {a}\n")


if __name__ == "__main__":
    main()
