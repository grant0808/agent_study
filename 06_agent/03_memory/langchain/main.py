"""
[06_agent/03_memory] 단기 메모리 vs 장기 메모리 — LangChain

학습 목표
- 단기 메모리(한 대화 세션 = thread 안의 메시지 기록)와 장기 메모리(세션을 넘어 남는 사실 저장소)를 구분한다.
- 새 세션(session-B)에서는 단기 메모리가 비어 있어, 장기 메모리 도구(recall)로만 예전 사실을 꺼낼 수 있음을 본다.
  - 2번 발화("내가 어느 팀이라고 했지?"): 같은 session-A의 메시지 기록(단기)만으로 답할 수 있다.
  - 3·4번 발화(session-B): 단기 기록이 비어 있으므로 recall(장기)이 필요하다. 4번은 recall로 팀을 찾은 뒤
    lookup_org로 팀장을 찾는 두 단계 도구 호출이다.

핵심 개념
- checkpointer(InMemorySaver): LangGraph가 그래프 상태(messages)를 thread_id별로 저장하는 곳 = 단기 메모리.
  같은 thread_id로 다시 invoke/stream하면 이전 메시지에 새 메시지가 이어 붙는다.
- store(InMemoryStore): thread와 무관한 키-값 저장소 = 장기 메모리. namespace(튜플)로 사용자별 공간을 나누고,
  index를 주면 put 때 값을 임베딩해 두어 search(query=...)로 의미 검색을 할 수 있다.
- ToolRuntime: 도구 함수에 `runtime: ToolRuntime` 인자를 두면 실행 시 store·config 등이 자동 주입된다.
  이 인자는 모델에 보이는 도구 스키마에서 빠지므로 모델은 fact/query만 채운다.

실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/03_memory/langchain/main.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 실행하지 않음)
"""
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

# 도구 원본 함수는 01_tool_calling/shared 한 곳에 있다(파일 위치 기준으로 경로를 넣는다).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS  # noqa: E402
from agent_tools import lookup_org as lookup_org_fn  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

USER_ID = "user-1"
MEMORY_NAMESPACE = ("memories", USER_ID)
RECALL_TOP_K = 3

AGENT_SYSTEM_PROMPT = "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."
MEMORY_SYSTEM_PROMPT = AGENT_SYSTEM_PROMPT + " 사용자가 자기 정보를 알려 주면 remember로 저장하고, 사용자에 대해 모르는 것을 물으면 먼저 recall로 찾아본다."

MEM_SCRIPT = [
    ("session-A", "내 이름은 민지고 플랫폼팀에서 일해. 기억해 줘."),
    ("session-A", "내가 어느 팀이라고 했지?"),
    ("session-B", "내 이름과 팀이 뭐였지?"),
    ("session-B", "우리 팀 팀장은 누구야?"),
]


# --- 장기 메모리 도구 -------------------------------------------------------------------
# store를 클로저로 잡지 않고 ToolRuntime으로 주입받는다. create_agent(store=...)에 넘긴 저장소가
# 그대로 들어오므로, 도구는 "어떤 저장소인지" 몰라도 된다(LangGraph 권장 방식).
@tool("remember", description="사용자에 대해 오래 기억할 사실 한 문장을 저장한다. 사용자가 자기 정보를 알려 주면 저장한다.")
def remember(fact: str, runtime: ToolRuntime) -> str:
    # index=["text"]: 값 dict 전체(JSON 문자열)가 아니라 fact 문장만 임베딩한다(LlamaIndex의 Document.text와 맞춤).
    runtime.store.put(MEMORY_NAMESPACE, str(uuid.uuid4()), {"text": fact}, index=["text"])
    return f"저장함: {fact}"


@tool("recall", description="저장해 둔 사용자 사실 중 query와 관련된 것을 찾는다.")
def recall(query: str, runtime: ToolRuntime) -> str:
    # query를 임베딩해 저장된 사실들과 코사인 유사도로 비교, 상위 3개를 돌려준다.
    items = runtime.store.search(MEMORY_NAMESPACE, query=query, limit=RECALL_TOP_K)
    return "\n".join(item.value["text"] for item in items) if items else "기억 없음"


# 01 shared의 순수 함수를 LangChain 도구로 감싼다. 이름·설명은 LlamaIndex 구현과 글자 그대로 같다.
lookup_org = tool("lookup_org", description=TOOL_DESCRIPTIONS["lookup_org"])(lookup_org_fn)


def run_turn(agent, session_id: str, text: str) -> tuple[str, list[str]]:
    """한 발화를 session_id(thread)에서 실행한다. 도구 호출·결과를 print하고 (최종 답, 호출한 도구 이름들)을 돌려준다."""
    # thread_id가 단기 메모리의 열쇠다. 같은 값이면 checkpointer가 이전 메시지를 불러와 이어 붙인다.
    config = {"configurable": {"thread_id": session_id}}
    answer, called = "", []
    # stream_mode="updates": 노드("model"/"tools")가 끝날 때마다 그 노드가 추가한 메시지만 나온다.
    for update in agent.stream({"messages": [HumanMessage(text)]}, config=config, stream_mode="updates"):
        for state in update.values():
            for msg in (state or {}).get("messages", []):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for call in msg.tool_calls:
                        print(f"  [도구 호출] {call['name']}({call['args']})")
                        called.append(call["name"])
                elif isinstance(msg, AIMessage):
                    answer = msg.content  # tool_calls가 없는 AIMessage = 최종 답
                elif isinstance(msg, ToolMessage):
                    print(f"  [도구 결과] {msg.name}: {str(msg.content)[:100]!r}")
    return answer, called


def main() -> None:
    # 장기 메모리: 세션과 무관하게 하나만 만든다. index를 주면 put 시 임베딩, search(query=) 시 의미 검색.
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    store = InMemoryStore(index={"embed": embeddings, "dims": 1024})
    # 단기 메모리: thread_id별 메시지 기록. 프로세스가 끝나면 둘 다 사라지는 인메모리 구현이다.
    checkpointer = InMemorySaver()

    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    agent = create_agent(
        llm,
        [remember, recall, lookup_org],
        system_prompt=MEMORY_SYSTEM_PROMPT,
        checkpointer=checkpointer,
        store=store,
    )

    results = []
    for i, (session_id, text) in enumerate(MEM_SCRIPT, 1):
        print(f"\n{'=' * 80}\n[턴 {i}] 세션={session_id} | 사용자: {text}\n{'=' * 80}")
        answer, called = run_turn(agent, session_id, text)
        print(f"[답] {answer}")
        results.append((session_id, text, called, answer))

    print("\n=== 요약: 턴별 세션·도구 호출·답 ===")
    for session_id, text, called, answer in results:
        print(f"\n[{session_id}] Q: {text}\n도구: {' → '.join(called) or '(없음)'}\nA: {answer}")

    print("\n=== (1) 세션별 단기 메모리 메시지 수(checkpointer에 저장된 messages) ===")
    for session_id in dict.fromkeys(s for s, _ in MEM_SCRIPT):
        snapshot = agent.get_state({"configurable": {"thread_id": session_id}})
        print(f"  {session_id}: {len(snapshot.values.get('messages', []))}개")

    print(f"\n=== (2) 장기 저장소 {MEMORY_NAMESPACE}의 사실 전체 ===")
    # query 없이 search하면 임베딩 검색 없이 namespace의 항목을 나열한다.
    # shortcut: limit=100까지만 나열, 사실이 그보다 많아지면 offset으로 페이지를 넘긴다.
    facts = store.search(MEMORY_NAMESPACE, limit=100)
    for item in facts:
        print(f"  - {item.value['text']}")
    if not facts:
        print("  (없음)")


if __name__ == "__main__":
    main()
