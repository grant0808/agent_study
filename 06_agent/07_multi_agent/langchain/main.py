"""
[06_agent/07] 멀티 에이전트 — 감독자(Supervisor) 패턴, LangChain(LangGraph)

학습 목표
- 전문 에이전트(작업자) 여럿을 하나의 그래프로 묶는 "감독자" 패턴을 본다.
  중앙 LLM(감독자)이 매번 "다음에 누구에게 무엇을 시킬지"를 고르고, 작업자 결과를 모아 최종 답을 만든다.
- 작업자끼리는 서로를 모른다. 제어는 항상 감독자로 돌아오므로 흐름이 예측 가능하다
  (대응 구현 LlamaIndex는 작업자가 직접 다른 에이전트에게 넘기는 "핸드오프" 패턴).

핵심 개념(LangChain/LangGraph)
- create_agent: 모델 ↔ 도구 루프를 도는 에이전트(내부가 LangGraph 그래프). 여기서는 작업자 하나 = create_agent 하나.
- StateGraph: 공유 상태(dict)를 노드들이 읽고 갱신하는 그래프. 노드 = 함수, 엣지 = 다음 노드.
- 조건부 엣지(add_conditional_edges): 상태를 보고 다음 노드 이름을 돌려주는 함수로 분기한다.
  감독자의 선택(Route.next)이 곧 다음 노드 이름이 된다.
- 리듀서(Annotated[list, operator.add]): 노드가 돌려준 값을 덮어쓰지 않고 기존 리스트에 이어 붙인다.
  작업 결과(results)를 누적하는 데 쓴다.
- with_structured_output(Route): LLM 답을 pydantic 객체로 받는다. 자유 텍스트를 파싱하지 않아도 된다.
- 콜백(BaseCallbackHandler): LLM 호출이 시작될 때마다 불린다. 작업자 내부 호출까지 모두 세기 위해 쓴다.

다른 라이브러리로는?
- LlamaIndex에는 "감독자" 전용 클래스가 없다. AgentWorkflow는 핸드오프 방식이라,
  감독자를 만들려면 Workflow(@step)로 이 파일의 그래프를 직접 짜거나, 작업자를 도구로 감싸 상위 에이전트에 준다.
- 반대로 LangGraph로 핸드오프를 하려면 작업자가 Command(goto="다른 작업자")를 돌려주는 도구를 쓰면 된다
  (langgraph-swarm 패키지가 이를 묶어 제공. 이 저장소에는 설치돼 있지 않다).

실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/07_multi_agent/langchain/main.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import operator
import os
import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# 도구 원본 함수는 06_agent 공통 shared 한 곳에 있다. 여기서는 LangChain 도구로 "감싸기"만 한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, calculate, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
MIN_CHUNK_CHARS = 20
TOP_K = 3
MAX_HANDOFFS = 4  # 작업자 호출 최대 횟수. 감독자가 FINISH를 못 고르고 맴도는 것을 막는 안전장치

# 작업자 이름·설명(LlamaIndex 구현과 글자 그대로 같다).
# LangChain 감독자 구현에서는 SUPERVISOR_PROMPT에 역할이 이미 적혀 있어 설명을 LLM에 따로 보내지 않는다(출력용).
WORKER_DESCRIPTIONS = {
    "org_agent": "회사 조직(사람, 팀, 본부, 프로젝트)과 계산을 담당한다.",
    "docs_agent": "사내 보안·재택근무·온보딩 문서를 검색해 규정을 답한다.",
}
SEARCH_DOCS_DESCRIPTION = "사내 보안·재택근무·온보딩 문서에서 query와 관련된 내용을 찾는다."

ORG_PROMPT = "너는 조직 정보 담당이다. lookup_org와 calculate로 확인한 사실만 한국어로 짧게 답하라."
DOCS_PROMPT = "너는 사내 규정 담당이다. search_docs로 찾은 내용만 근거로 한국어로 짧게 답하고 근거 청크 id를 [id]로 적어라."
SUPERVISOR_PROMPT = (
    "너는 감독자다. 사용자 질문에 답하려면 어떤 작업자에게 무엇을 시킬지 정하라. "
    "작업자: org_agent(조직·계산), docs_agent(사내 규정 문서). "
    "지금까지의 작업 결과로 답할 수 있으면 FINISH를 골라라.\n\n질문: {question}\n\n지금까지의 작업 결과:\n{results}"
)
SYNTH_PROMPT = "다음 작업 결과만 근거로 질문에 한국어로 답하라.\n\n질문: {question}\n\n작업 결과:\n{results}"

MA_QUESTIONS = [
    "보안팀장은 누구이고, 보안 사고는 발견 후 몇 시간 안에 신고해야 해?",
    "재택근무는 일주일에 몇 번까지 할 수 있어?",
]


# 감독자의 결정. next가 곧 그래프의 다음 노드 이름이다.
# (docstring을 쓰지 않는 이유: 클래스 docstring은 JSON 스키마 description으로 LLM에 전달돼 명세 밖 입력이 된다.)
class Route(BaseModel):
    next: Literal["org_agent", "docs_agent", "FINISH"]
    task: str = Field(description="작업자에게 줄 지시")


class SupervisorState(TypedDict):
    question: str
    next: str  # 감독자가 고른 다음 노드
    task: str  # 감독자가 다음 작업자에게 줄 지시
    # (작업자, task, 답) 튜플을 누적한다. operator.add 리듀서라 노드는 "새 항목만" 돌려주면 된다.
    results: Annotated[list[tuple[str, str, str]], operator.add]
    answer: str


class LLMCallCounter(BaseCallbackHandler):
    """채팅 모델 호출이 시작될 때마다 1씩 센다. 모델 객체에 달면 감독자·작업자·종합 호출을 모두 센다."""

    def __init__(self) -> None:
        self.count = 0

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        self.count += 1


def split_file(path: Path) -> list[Document]:
    """04_rag 공통 청크 규칙으로 파일 하나를 Document 목록으로 나눈다(LlamaIndex 구현과 같은 청크를 만들기 위해 직접 구현)."""
    docs: list[Document] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            # 제목 줄은 section으로만 쓰고 본문에서 뺀다.
            section = lines[0].lstrip("#").strip()
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        if len(para) < MIN_CHUNK_CHARS:
            continue
        chunk_id = f"{path.stem}-{len(docs):02d}"
        docs.append(Document(page_content=para, metadata={"id": chunk_id, "source": path.name, "section": section}))
    return docs


def format_results(results: list[tuple[str, str, str]]) -> str:
    """작업 결과를 감독자·종합 프롬프트에 넣을 "- 작업자(task): 답" 줄들로 만든다."""
    return "\n".join(f"- {worker}({task}): {answer}" for worker, task, answer in results) or "(없음)"


def run_worker(name: str, agent, task: str) -> str:
    """작업자 에이전트 하나를 task로 실행하고, 도구 호출·결과를 print한 뒤 최종 답을 돌려준다."""
    answer = ""
    # stream_mode="updates": 에이전트 내부 노드(model/tools)가 끝날 때마다 추가된 메시지를 받는다.
    # create_agent 기본값은 9,999라 사실상 무제한. 25 슈퍼스텝 ≈ 모델 13회 + 도구 12회로 LlamaIndex max_iterations=12와 비슷한 규모
    config = {"recursion_limit": 25}
    for update in agent.stream({"messages": [HumanMessage(task)]}, config=config, stream_mode="updates"):
        for state in update.values():
            for msg in (state or {}).get("messages", []):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for call in msg.tool_calls:
                        print(f"    [{name} 도구 호출] {call['name']}({call['args']})")
                elif isinstance(msg, AIMessage):
                    answer = msg.content  # tool_calls가 없는 AIMessage = 작업자의 최종 답
                elif isinstance(msg, ToolMessage):
                    print(f"    [{name} 도구 결과] {str(msg.content)[:100]!r}")
    return answer


def build_graph(llm: ChatOllama, workers: dict):
    """감독자 그래프: START → supervisor ⇄ 작업자들, supervisor/작업자 → final → END."""
    router = llm.with_structured_output(Route)

    def supervisor(state: SupervisorState) -> dict:
        prompt = SUPERVISOR_PROMPT.format(question=state["question"], results=format_results(state["results"]))
        route = router.invoke([HumanMessage(prompt)])
        print(f"  [감독자] next={route.next} task={route.task!r}")
        return {"next": route.next, "task": route.task}

    def make_worker_node(name: str):
        def worker(state: SupervisorState) -> dict:
            print(f"  [{name}] 작업 시작 (지시: {state['task']!r})")
            answer = run_worker(name, workers[name], state["task"])
            print(f"  [{name}] 답: {answer}")
            return {"results": [(name, state["task"], answer)]}  # 리듀서가 기존 results 뒤에 붙인다

        return worker

    def final(state: SupervisorState) -> dict:
        prompt = SYNTH_PROMPT.format(question=state["question"], results=format_results(state["results"]))
        return {"answer": llm.invoke([HumanMessage(prompt)]).content}

    def after_supervisor(state: SupervisorState) -> str:
        return "final" if state["next"] == "FINISH" else state["next"]

    def after_worker(state: SupervisorState) -> str:
        # 작업자 호출이 MAX_HANDOFFS번 차면 감독자를 다시 부르지 않고 바로 종합한다.
        if len(state["results"]) >= MAX_HANDOFFS:
            print(f"  [한도] 작업자 호출 {MAX_HANDOFFS}회 도달 → final")
            return "final"
        return "supervisor"

    graph = StateGraph(SupervisorState)
    graph.add_node("supervisor", supervisor)
    for name in workers:
        graph.add_node(name, make_worker_node(name))
        graph.add_conditional_edges(name, after_worker, ["supervisor", "final"])
    graph.add_node("final", final)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", after_supervisor, [*workers, "final"])
    graph.add_edge("final", END)
    return graph.compile()


def main() -> None:
    print("=== 1) docs_agent용 인덱스 만들기 ===")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    docs = [d for f in MAIN_CORPUS for d in split_file(f)]
    store = InMemoryVectorStore(embedding=embeddings)  # page_content만 임베딩, 점수는 코사인 유사도
    store.add_documents(docs, ids=[d.metadata["id"] for d in docs])
    print(f"[인덱스] 청크 {len(docs)}개")

    # 저장소를 클로저로 잡아야 하므로 main 안에서 정의한다.
    @tool("search_docs", description=SEARCH_DOCS_DESCRIPTION)
    def search_docs(query: str) -> str:
        hits = store.similarity_search(query, k=TOP_K)
        return "\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in hits)

    org_tools = [
        StructuredTool.from_function(func=fn, name=fn.__name__, description=TOOL_DESCRIPTIONS[fn.__name__])
        for fn in (lookup_org, calculate)
    ]

    # callbacks를 모델 객체에 달면 이 모델을 쓰는 모든 호출(감독자 구조화 출력, 작업자 루프, 종합)이 세어진다.
    counter = LLMCallCounter()
    # reasoning=False: qwen3의 thinking을 끈다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False, callbacks=[counter])

    # 작업자 = 자기 도구와 시스템 프롬프트를 가진 독립 에이전트. 감독자 그래프의 노드 안에서 통째로 실행된다.
    workers = {
        "org_agent": create_agent(llm, org_tools, system_prompt=ORG_PROMPT, name="org_agent"),
        "docs_agent": create_agent(llm, [search_docs], system_prompt=DOCS_PROMPT, name="docs_agent"),
    }
    for name, desc in WORKER_DESCRIPTIONS.items():
        print(f"[작업자] {name}: {desc}")
    app = build_graph(llm, workers)

    print(f"\n=== 2) 질문별 감독자 실행(MAX_HANDOFFS={MAX_HANDOFFS}) ===")
    summary = []
    for i, question in enumerate(MA_QUESTIONS, 1):
        print(f"\n{'=' * 80}\n[질문 {i}] {question}\n{'=' * 80}")
        counter.count = 0
        try:
            state = app.invoke({"question": question, "results": []})
        except Exception as e:  # 재귀 한도 초과·구조화 출력 파싱 오류 등. 다음 질문은 계속 돌린다(LlamaIndex 구현과 같은 문자열).
            state = {"results": [], "answer": f"(워크플로 중단: {type(e).__name__}: {e})"}
        order = [worker for worker, _, _ in state["results"]]
        print(f"\n[최종 답] {state['answer']}")
        print(f"[감독자 선택 순서] {' → '.join(order) or '(작업자 없음)'} → FINISH/final")
        print(f"[LLM 호출 수] {counter.count}")
        summary.append((question, order, state["answer"], counter.count))

    print("\n=== 요약 ===")
    for question, order, answer, calls in summary:
        print(f"\nQ: {question}\n순서: {' → '.join(order) or '(없음)'}\nA: {answer}\nLLM 호출: {calls}")


if __name__ == "__main__":
    main()
