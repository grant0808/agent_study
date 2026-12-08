"""
[주제] Self-RAG — LangChain (LangGraph StateGraph)

학습 목표
- LLM이 스스로 ① 검색이 필요한지 ② 검색된 문서가 관련 있는지 ③ 답변이 문서에 근거하는지
  ④ 답변이 질문에 답했는지를 판정하고, 판정에 따라 흐름이 갈라지는 구조를 본다.
- 이 흐름은 일직선 체인(LCEL)으로는 표현하기 어렵다. 되돌아가는 루프(재작성 → 재검색,
  재생성)가 있기 때문이다. 그래서 그래프(상태 기계)로 만든다.

핵심 개념
- StateGraph: 노드(함수)와 엣지(다음 노드)로 이루어진 LangGraph의 그래프. 모든 노드는 같은
  상태(TypedDict)를 읽고, 바꿀 필드만 dict로 돌려준다. LangGraph가 그 dict를 상태에 합친다.
- 조건부 엣지(add_conditional_edges): 상태를 보고 다음 노드 이름을 고르는 함수. 분기와 루프를 만든다.
- reducer: `Annotated[list, operator.add]`로 선언한 필드는 덮어쓰지 않고 이어 붙인다(trace에 사용).
- 구조화 출력(with_structured_output): LLM 출력을 Pydantic 모델로 받아 판정을 문자열 파싱 없이 쓴다.

그래프
  START → decide_retrieval ─no→ generate(문서 없이) → END
                          └yes→ retrieve → grade_documents ─관련 0개(재작성 1회 전)→ rewrite → retrieve
                                                         └그 외→ generate → check_grounded
  check_grounded ─no(재시도 1회 전)→ generate / ─yes→ check_useful / ─no(한도 초과)→ END "(검증 실패)"
  check_useful   ─yes→ END / ─no(재작성 1회 전)→ rewrite / ─no(한도 초과)→ END "(검증 실패)"

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/07_self_rag/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import operator
import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
TOP_K = 4
MIN_CHUNK_CHARS = 20
MAX_REWRITES = 1  # 질문 재작성 총 한도(관련 문서 0개, 답변 불충분 두 경우를 합친 횟수)
MAX_RETRIES = 1  # 근거 없는 답변을 다시 생성하는 한도

# 두 구현이 글자 단위로 같아야 하는 프롬프트들.
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context}\n\n질문: {question}"
)
RETRIEVE_PROMPT = (
    "다음 질문에 답하려면 회사 내부 문서(보안 규정, 인사 규정)를 찾아봐야 하는가? 인사말이나 일반 상식이면 no."
    "\n\n질문: {question}"
)
RELEVANCE_PROMPT = "다음 문서가 질문에 답하는 데 도움이 되는 정보를 담고 있는가?\n\n질문: {question}\n\n문서: {document}"
GROUNDED_PROMPT = (
    "다음 답변의 모든 사실이 문서에 나와 있는가? 문서에 없는 내용이 하나라도 있으면 no."
    "\n\n문서:\n{context}\n\n답변: {answer}"
)
USEFUL_PROMPT = "다음 답변이 질문에 실제로 답하고 있는가?\n\n질문: {question}\n\n답변: {answer}"
REWRITE_PROMPT = "다음 질문을 사내 문서 검색에 더 잘 맞게 한 문장으로 다시 써라. 질문만 출력하라.\n\n질문: {question}"

QUESTIONS = [
    "안녕하세요, 당신은 누구인가요?",  # 검색 불필요
    "보안 사고는 발견하고 몇 시간 안에 신고해야 하나요?",
    "VPN은 몇 분 동안 안 쓰면 자동으로 끊기나요?",  # 문서는 "업무 시간이 끝나고 2시간" → 근거 판정이 중요
]


class Grade(BaseModel):
    """판정 4종(검색 필요·관련성·근거·유용성)이 공통으로 쓰는 구조화 출력 형식."""

    decision: Literal["yes", "no"] = Field(description="판정 결과: yes 또는 no")
    reason: str = Field(description="판정 이유 한 문장")


class SelfRagState(TypedDict):
    """그래프 전체가 공유하는 상태.

    documents는 None과 []를 구분한다. None = 검색하지 않음(직접 답변 경로),
    [] = 검색했지만 관련 문서가 없음. generate가 이 차이로 프롬프트를 고른다.
    trace의 각 항목은 {"node", "decision", "next"}다. 판정 노드가 다음 경로("next")까지 정해 적고,
    조건부 엣지는 그 값을 읽기만 한다. 한도 계산과 "(검증 실패)" 표시를 한 곳(노드)에 모으기 위해서다.
    """

    question: str
    documents: list[Document] | None
    answer: str
    rewrites: int
    retries: int
    trace: Annotated[list[dict], operator.add]


def preview(text: str, n: int = 60) -> str:
    """본문 앞 n자를 한 줄로 보여 준다."""
    return text[:n].replace("\n", "⏎")


def split_file(path: Path) -> list[Document]:
    """명세의 청크 규칙으로 파일 하나를 Document 목록으로 나눈다(01_vector_rag와 같은 규칙).

    라이브러리 분할기를 쓰지 않는 이유: LlamaIndex 구현과 글자 단위로 같은 청크를 만들어
    Self-RAG 흐름의 차이만 비교하기 위해서다.
    """
    docs: list[Document] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            section = lines[0].lstrip("#").strip()
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        if len(para) < MIN_CHUNK_CHARS:
            continue
        chunk_id = f"{path.stem}-{len(docs):02d}"
        docs.append(Document(page_content=para, metadata={"id": chunk_id, "source": path.name, "section": section}))
    return docs


def format_context(docs: list[Document]) -> str:
    """청크를 "[id] 본문" 형식으로 빈 줄을 사이에 두고 이어 붙인다."""
    return "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in docs)


def build_graph(vector_store: InMemoryVectorStore, llm: ChatOllama):
    """Self-RAG 그래프를 만들어 compile한다. 노드는 vector_store·llm을 클로저로 쓴다."""
    # 같은 Grade 형식을 4개 판정이 함께 쓴다. 프롬프트만 바뀐다.
    judge = llm.with_structured_output(Grade)

    def grade(node: str, prompt: str) -> Grade:
        g = judge.invoke(prompt)
        print(f"  [{node}] 판정={g.decision} | 이유: {g.reason}")
        return g

    # ---- 노드: 상태를 받아 바꿀 필드만 dict로 돌려준다 ----
    def decide_retrieval(state: SelfRagState) -> dict:
        g = grade("decide_retrieval", RETRIEVE_PROMPT.format(question=state["question"]))
        nxt = "retrieve" if g.decision == "yes" else "generate"
        return {"trace": [{"node": "decide_retrieval", "decision": g.decision, "next": nxt}]}

    def retrieve(state: SelfRagState) -> dict:
        # as_retriever()는 점수를 버리므로 similarity_search_with_score로 점수를 metadata에 붙인다.
        results = vector_store.similarity_search_with_score(state["question"], k=TOP_K)
        print(f"  [retrieve] 질의: {state['question']}")
        docs = []
        for doc, score in results:
            print(f"    - {doc.metadata['id']} | score={score:.4f} (cosine) | {preview(doc.page_content)}")
            docs.append(Document(page_content=doc.page_content, metadata={**doc.metadata, "score": score}))
        return {"documents": docs, "trace": [{"node": "retrieve", "decision": f"{len(docs)}개", "next": "grade_documents"}]}

    def grade_documents(state: SelfRagState) -> dict:
        # 문서마다 따로 판정해 관련 있는 것만 남긴다. 관련 없는 문맥은 환각의 재료가 되기 때문이다.
        kept = []
        for d in state["documents"]:
            g = grade(
                f"grade_documents {d.metadata['id']}",
                RELEVANCE_PROMPT.format(question=state["question"], document=d.page_content),
            )
            if g.decision == "yes":
                kept.append(d)
        if kept:
            nxt = "generate"
        elif state["rewrites"] < MAX_REWRITES:
            nxt = "rewrite"
        else:
            nxt = "generate"  # 재작성 한도 초과: 빈 문맥으로 생성 → "문서에서 찾을 수 없습니다" 기대
        decision = f"관련 {len(kept)}/{len(state['documents'])}"
        return {"documents": kept, "trace": [{"node": "grade_documents", "decision": decision, "next": nxt}]}

    def rewrite(state: SelfRagState) -> dict:
        new_q = llm.invoke(REWRITE_PROMPT.format(question=state["question"])).content.strip()
        print(f"  [rewrite] {state['question']} → {new_q}")
        return {
            "question": new_q,
            "rewrites": state["rewrites"] + 1,
            "trace": [{"node": "rewrite", "decision": new_q, "next": "retrieve"}],
        }

    def generate(state: SelfRagState) -> dict:
        if state["documents"] is None:
            # 검색 불필요 경로: 명세에 별도 프롬프트가 없어 질문을 그대로 LLM에 보낸다.
            answer = llm.invoke(state["question"]).content.strip()
            nxt = END
        else:
            prompt = ANSWER_PROMPT.format(context=format_context(state["documents"]), question=state["question"])
            answer = llm.invoke(prompt).content.strip()
            nxt = "check_grounded"
        print(f"  [generate] 답변: {answer}")
        return {"answer": answer, "trace": [{"node": "generate", "decision": "-", "next": nxt}]}

    def check_grounded(state: SelfRagState) -> dict:
        g = grade(
            "check_grounded",
            GROUNDED_PROMPT.format(context=format_context(state["documents"]), answer=state["answer"]),
        )
        update: dict = {}
        if g.decision == "yes":
            nxt = "check_useful"
        elif state["retries"] < MAX_RETRIES:
            nxt = "generate"
            update["retries"] = state["retries"] + 1
        else:
            nxt = END
            update["answer"] = state["answer"] + " (검증 실패)"
        return {**update, "trace": [{"node": "check_grounded", "decision": g.decision, "next": nxt}]}

    def check_useful(state: SelfRagState) -> dict:
        g = grade("check_useful", USEFUL_PROMPT.format(question=state["question"], answer=state["answer"]))
        update: dict = {}
        if g.decision == "yes":
            nxt = END
        elif state["rewrites"] < MAX_REWRITES:
            nxt = "rewrite"
        else:
            nxt = END
            update["answer"] = state["answer"] + " (검증 실패)"
        return {**update, "trace": [{"node": "check_useful", "decision": g.decision, "next": nxt}]}

    # ---- 그래프 조립 ----
    graph = StateGraph(SelfRagState)
    for fn in (decide_retrieval, retrieve, grade_documents, rewrite, generate, check_grounded, check_useful):
        graph.add_node(fn.__name__, fn)  # 노드 이름 = 함수 이름(LlamaIndex 스텝 이름과 같게)

    def route(state: SelfRagState) -> str:
        """조건부 엣지: 방금 지나간 노드가 trace에 적은 다음 경로를 그대로 따른다."""
        return state["trace"][-1]["next"]

    graph.add_edge(START, "decide_retrieval")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_edge("rewrite", "retrieve")
    # path_map: 각 분기에서 갈 수 있는 노드 목록. 그래프 그림(get_graph)에도 이 정보가 쓰인다.
    graph.add_conditional_edges("decide_retrieval", route, ["retrieve", "generate"])
    graph.add_conditional_edges("grade_documents", route, ["generate", "rewrite"])
    graph.add_conditional_edges("generate", route, ["check_grounded", END])
    graph.add_conditional_edges("check_grounded", route, ["check_useful", "generate", END])
    graph.add_conditional_edges("check_useful", route, ["rewrite", END])
    return graph.compile()


def main() -> None:
    print("=== 1) 청크 만들기·임베딩 ===")
    chunks = [doc for path in MAIN_CORPUS for doc in split_file(path)]
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    vector_store = InMemoryVectorStore(embedding=embeddings)
    vector_store.add_documents(chunks, ids=[d.metadata["id"] for d in chunks])
    print(f"청크 {len(chunks)}개 저장 (임베딩 모델: {EMBED_MODEL})")

    # reasoning=False: qwen3의 thinking 출력을 끈다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    app = build_graph(vector_store, llm)

    print("\n=== 2) 질문별 Self-RAG 그래프 실행 ===")
    results = []
    for q in QUESTIONS:
        print(f"\n질문: {q}")
        init: SelfRagState = {"question": q, "documents": None, "answer": "", "rewrites": 0, "retries": 0, "trace": []}
        out = app.invoke(init)
        print("  trace:")
        for t in out["trace"]:
            print(f"    {t['node']:<16} 판정={t['decision']} → {t['next']}")
        source_ids = [d.metadata["id"] for d in out["documents"] or []]
        results.append((q, out["answer"], source_ids))

    print("\n=== 요약: 질문별 답변과 근거 id ===")
    for q, answer, source_ids in results:
        print(f"\nQ: {q}\nA: {answer}\n근거: {', '.join(source_ids) or '없음(검색 안 함 또는 관련 문서 없음)'}")


if __name__ == "__main__":
    main()
