"""
[주제] Adaptive RAG(질문 분류 → 전략 선택) — LangChain(LangGraph)

학습 목표
- 질문을 먼저 분류해 전략을 고른다: 검색 없음 / 한 번 검색 / 여러 단계 검색.
- 단순한 질문에 무거운 파이프라인을 쓰지 않고, 복잡한 질문에만 분해를 써서
  LLM 호출 횟수·시간(비용)과 답변 품질의 균형을 본다.

핵심 개념
- 라우터: `llm.with_structured_output(Route)`로 route·reason을 Pydantic 객체로 받는다.
  자유 텍스트를 파싱하지 않아도 되므로 분기 조건이 안정적이다.
- StateGraph(LangGraph): 상태(dict)를 노드 함수들이 차례로 갱신하는 그래프.
  `add_conditional_edges`로 "route 노드 결과에 따라 다음 노드를 고르는" 분기를 그대로 표현한다.
- 전략 노드 세 개(no_retrieval / single / multi_step)는 각각 END로 이어진다.

실행 미검증: 사용자 결정으로 Ollama에 접속해 실행하지 않았다(py_compile·import 확인만).

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/09_adaptive_rag/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
import re
import time
from pathlib import Path
from typing import Literal, TypedDict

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

ROUTER_PROMPT = "다음 질문을 분류하라. 회사 문서와 무관한 일반 지식·인사말이면 no_retrieval, 회사 문서의 한 곳만 찾으면 되는 사실 질문이면 single, 여러 문서·조건을 모아 정리해야 하면 multi_step.\n\n질문: {question}"
DIRECT_PROMPT = "다음 질문에 한국어로 간단히 답하라.\n\n질문: {question}"
ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"
DECOMP_PROMPT = "다음 질문에 답하려면 무엇을 따로 찾아야 하는지 하위 질문 2~3개로 나눠라. 한 줄에 하나씩, 번호 없이 질문만 써라.\n\n질문: {question}"
SYNTH_PROMPT = "다음 하위 질문과 답변을 바탕으로 원래 질문에 한국어로 정리해 답하라.\n\n{sub_answers}\n\n원래 질문: {question}"

QUESTIONS = [
    "파이썬에서 리스트 길이는 어떻게 구하나요?",  # no_retrieval 기대
    "MDM 앱은 휴대폰의 어떤 영역을 관리하나요?",  # single 기대
    "재택근무를 하는 신입 개발자가 첫 주에 챙겨야 할 계정 발급과 보안 수칙을 정리해 주세요.",  # multi_step 기대
]

SCORE_KIND = "cosine"  # InMemoryVectorStore 기본 유사도 = 코사인


class Route(BaseModel):
    """라우터 구조화 출력. Literal로 세 값만 허용해 분기 키로 바로 쓴다."""

    route: Literal["no_retrieval", "single", "multi_step"]
    reason: str


class RagState(TypedDict, total=False):
    """그래프가 노드 사이로 넘기는 상태. 노드는 바꾼 키만 dict로 돌려주면 LangGraph가 합친다."""

    question: str
    route: str
    reason: str
    answer: str
    sources: list[str]
    llm_calls: int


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


def print_hits(hits: list[tuple[Document, float]], indent: str = "  ") -> None:
    for doc, score in hits:
        print(f"{indent}[{doc.metadata['id']}] {score:.4f} ({SCORE_KIND}) | {doc.page_content[:60].replace(chr(10), ' ')}")


def build_graph(llm: ChatOllama, store: InMemoryVectorStore):
    """route → (조건부 엣지) → no_retrieval | single | multi_step → END 그래프를 만든다."""
    router = PromptTemplate.from_template(ROUTER_PROMPT) | llm.with_structured_output(Route)
    direct_chain = PromptTemplate.from_template(DIRECT_PROMPT) | llm | StrOutputParser()
    answer_chain = PromptTemplate.from_template(ANSWER_PROMPT) | llm | StrOutputParser()
    decomp_chain = PromptTemplate.from_template(DECOMP_PROMPT) | llm | StrOutputParser()
    synth_chain = PromptTemplate.from_template(SYNTH_PROMPT) | llm | StrOutputParser()

    def retrieve_and_answer(question: str, k: int, indent: str) -> tuple[str, list[str]]:
        """top k 검색 + ANSWER_PROMPT 답변(LLM 1회). single과 multi_step의 하위 질문이 함께 쓴다."""
        hits = store.similarity_search_with_score(question, k=k)
        print_hits(hits, indent=indent)
        context = "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d, _ in hits)
        ans = answer_chain.invoke({"context": context, "question": question})
        return ans, [d.metadata["id"] for d, _ in hits]

    # 각 노드는 자기가 쓴 LLM 호출 수를 llm_calls에 더해 돌려준다(전략별 비용 비교용).
    def route_node(state: RagState) -> RagState:
        r: Route = router.invoke({"question": state["question"]})
        print(f"  [route] {r.route} | 이유: {r.reason}")
        return {"route": r.route, "reason": r.reason, "llm_calls": state["llm_calls"] + 1}

    def no_retrieval_node(state: RagState) -> RagState:
        print("  [no_retrieval] 검색 없이 LLM이 바로 답한다")
        ans = direct_chain.invoke({"question": state["question"]})
        return {"answer": ans, "sources": [], "llm_calls": state["llm_calls"] + 1}

    def single_node(state: RagState) -> RagState:
        print("  [single] top 3 검색 → 답변")
        ans, ids = retrieve_and_answer(state["question"], k=3, indent="    ")
        return {"answer": ans, "sources": ids, "llm_calls": state["llm_calls"] + 1}

    def multi_step_node(state: RagState) -> RagState:
        q = state["question"]
        subs = clean_lines(decomp_chain.invoke({"question": q}), 3)
        calls = 1
        print(f"  [multi_step] 하위 질문 {len(subs)}개: {subs}")
        parts, sources = [], []
        for sub in subs:
            print(f"    하위 질문: {sub}")
            sub_ans, ids = retrieve_and_answer(sub, k=2, indent="      ")
            calls += 1
            print(f"      하위 답변: {sub_ans[:100].replace(chr(10), ' ')}")
            parts.append(f"하위 질문: {sub}\n답변: {sub_ans}")
            sources += [i for i in ids if i not in sources]
        # shortcut: 하위 질문·답변 묶음 형식(sub_answers)은 명세에 없어 이 형식으로 정했다. LlamaIndex 구현과 맞춰야 한다.
        ans = synth_chain.invoke({"sub_answers": "\n\n".join(parts), "question": q})
        calls += 1
        return {"answer": ans, "sources": sources, "llm_calls": state["llm_calls"] + calls}

    graph = StateGraph(RagState)
    graph.add_node("route", route_node)
    graph.add_node("no_retrieval", no_retrieval_node)
    graph.add_node("single", single_node)
    graph.add_node("multi_step", multi_step_node)
    graph.add_edge(START, "route")
    # 조건부 엣지: 상태의 route 값이 곧 다음 노드 이름이다.
    graph.add_conditional_edges("route", lambda s: s["route"], ["no_retrieval", "single", "multi_step"])
    for name in ("no_retrieval", "single", "multi_step"):
        graph.add_edge(name, END)
    return graph.compile()


def main() -> None:
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    chunks = load_chunks()
    store = InMemoryVectorStore(emb)
    store.add_documents(chunks)  # page_content만 임베딩된다
    print(f"청크 {len(chunks)}개 색인 완료\n")

    app = build_graph(llm, store)
    rows = []
    for q in QUESTIONS:
        print("=" * 70 + f"\n질문: {q}")
        t0 = time.perf_counter()
        out = app.invoke({"question": q, "llm_calls": 0})
        sec = time.perf_counter() - t0
        print(f"  전략: {out['route']} | LLM 호출 {out['llm_calls']}회 | {sec:.1f}초")
        print(f"  근거: {out['sources']}\n  답변: {out['answer']}\n")
        rows.append((q, out["route"], out["llm_calls"], sec, out["sources"]))

    print("=" * 70 + "\n요약\n" + "=" * 70)
    print(f"{'전략':<13}{'LLM 호출':>8}{'시간(초)':>10}  질문 / 근거")
    for q, route, calls, sec, ids in rows:
        print(f"{route:<13}{calls:>8}{sec:>10.1f}  {q}\n{'':<33}근거: {ids}")


if __name__ == "__main__":
    main()
