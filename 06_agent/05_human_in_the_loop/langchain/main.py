"""
[주제] Human-in-the-loop(사람 승인) — LangChain

학습 목표
- 되돌릴 수 없는 행동(메시지 전송)을 하기 전에 에이전트 실행을 멈추고, 사람의 승인 값을 받아 이어서 실행한다.
- 멈춘 상태가 어디에 저장되고(checkpointer), 어떻게 이어지는지(Command(resume=...)) 본다.

핵심 개념
- interrupt(payload): LangGraph 함수. 노드(여기서는 도구 실행 노드) 안에서 부르면 그래프가 그 자리에서 멈추고,
  invoke 결과에 `__interrupt__`: [Interrupt(value=payload, id=...)]가 붙어 돌아온다(설치본 langgraph 1.2, 기본 version="v1").
- checkpointer(InMemorySaver): 매 단계의 그래프 상태(메시지 목록, 멈춘 위치)를 thread_id별로 저장한다.
  멈춘 뒤 프로세스는 invoke에서 빠져나오므로, 이어서 실행하려면 저장된 상태가 반드시 있어야 한다.
- Command(resume=값): 같은 thread_id config로 invoke하면 멈춘 노드를 "처음부터 다시" 실행하고,
  이번에는 interrupt(...)가 멈추지 않고 resume 값을 돌려준다. 그래서 interrupt 앞의 코드(print 등)는 두 번 실행된다.
  그래서 승인 요청 print는 도구 안이 아니라 호출하는 쪽(main)에서 __interrupt__를 받을 때 한다.

대안(구현하지 않음): HumanInTheLoopMiddleware
- `create_agent(..., middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_message": True})], checkpointer=...)`처럼
  쓰면 도구 함수를 고치지 않고 "도구 실행 전" 단계에서 멈춘다. 재개 값은
  `Command(resume={"decisions": [{"type": "approve"} 또는 {"type": "reject", "message": ...}]})` 형식이고,
  edit(인자 수정)·respond 결정도 지원한다. 이 파일은 멈춤 원리를 보이려고 도구 안에서 interrupt를 직접 부른다.

실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/05_human_in_the_loop/langchain/main.py
      (직접 승인하려면 HITL_INTERACTIVE=1을 앞에 붙인다)
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 실행하지 않음)
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

# 06_agent 공통 도구 원본(순수 파이썬)을 파일 위치 기준으로 import한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
HITL_INTERACTIVE = os.getenv("HITL_INTERACTIVE") == "1"

AGENT_SYSTEM_PROMPT = (
    "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. "
    "계산은 반드시 calculate 도구로 한다."
)
SYSTEM_PROMPT = AGENT_SYSTEM_PROMPT + " 메시지를 보내야 하면 받는 사람 이름을 lookup_org로 먼저 확인한다."

SEND_MESSAGE_DESCRIPTION = "사내 메신저로 to(사람 이름)에게 text를 보낸다. 보내기 전에 사용자 승인을 받는다."

HITL_REQUESTS = [
    "플랫폼팀 팀장을 찾아서 '내일 회의는 10시로 변경'이라고 메시지 보내 줘.",
    "인프라팀장에게 '서울 리전 점검 완료'라고 메시지 보내 줘.",
]

# 스크립트 승인 값: 승인 요청이 올 때마다 앞에서부터 하나씩 꺼낸다.
APPROVALS = ["approve", "reject"]

# 실제 전송 대신 여기에 쌓는다. 기대: 승인된 1건만.
SENT: list[tuple[str, str]] = []


def preview(text: str, n: int = 100) -> str:
    """도구 결과 앞 n자를 한 줄로 보여 준다."""
    return text[:n].replace("\n", "⏎")


@tool("send_message", description=SEND_MESSAGE_DESCRIPTION)
def send_message(to: str, text: str) -> str:
    payload = {"tool": "send_message", "to": to, "text": text}
    # 첫 실행: 여기서 그래프가 멈추고 payload가 invoke 결과의 __interrupt__로 나간다.
    # 재개 실행: Command(resume=decision)의 decision이 그대로 반환된다.
    decision = interrupt(payload)
    if decision == "approve":
        SENT.append((to, text))
        return f"전송 완료: {to}에게 '{text}'"
    return "사용자가 전송을 거부했다."


def decide(payload: dict) -> str:
    """승인 값을 정한다. 기본은 APPROVALS 순서대로, HITL_INTERACTIVE=1이면 콘솔 입력."""
    if HITL_INTERACTIVE:
        return input("승인할까요? (approve/reject): ").strip()
    # shortcut: 스크립트 승인 값이 바닥나면 안전하게 거부로 둔다(요청이 늘면 APPROVALS를 늘린다).
    return APPROVALS.pop(0) if APPROVALS else "reject"


def print_new_messages(messages: list, start: int) -> None:
    """지난번 이후 새로 쌓인 메시지에서 도구 호출·결과를 print한다."""
    for msg in messages[start:]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                print(f"  [도구 호출] {call['name']}({call['args']})")
        elif isinstance(msg, ToolMessage):
            print(f"  [도구 결과] {msg.name}: {preview(str(msg.content))}")


def main() -> None:
    # 공통 도구는 원본 함수를 이름·설명을 명시해 감싼다(인자 이름 keyword 그대로).
    lookup_tool = tool("lookup_org", description=TOOL_DESCRIPTIONS["lookup_org"])(lookup_org)

    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    # checkpointer가 없으면 interrupt로 멈춘 상태를 저장할 곳이 없어 재개할 수 없다.
    agent = create_agent(llm, [lookup_tool, send_message], system_prompt=SYSTEM_PROMPT, checkpointer=InMemorySaver())

    results = []
    for i, request in enumerate(HITL_REQUESTS, 1):
        print(f"\n{'=' * 80}\n[요청 {i}] {request}\n{'=' * 80}")
        # thread_id = 저장 상태의 열쇠. 요청마다 다른 대화로 둔다. 재개할 때도 같은 config를 넘겨야 이어진다.
        config = {"configurable": {"thread_id": f"hitl-{i}"}}
        result = agent.invoke({"messages": [HumanMessage(request)]}, config)
        seen = 0
        while True:
            print_new_messages(result["messages"], seen)
            seen = len(result["messages"])
            interrupts = result.get("__interrupt__")
            if not interrupts:
                break
            # 모델이 send_message를 한 턴에 여러 번 부르면 interrupt도 여러 개다.
            # resume을 {interrupt id: 결정} dict로 주면 하나든 여럿이든 각 요청에 맞는 결정이 전달된다.
            decisions = {}
            for intr in interrupts:
                print(f"  [승인 요청] {intr.value}")
                decisions[intr.id] = decide(intr.value)
                print(f"  [결정] {decisions[intr.id]}")
            result = agent.invoke(Command(resume=decisions), config)
        answer = result["messages"][-1].content
        print(f"\n[최종 답] {answer}")
        results.append((request, answer))

    print("\n=== 요약: 요청별 최종 답 ===")
    for request, answer in results:
        print(f"\nQ: {request}\nA: {answer}")
    print(f"\n=== SENT 목록 ({len(SENT)}건, 기대 1건) ===")
    for to, text in SENT:
        print(f"  - {to}: {text}")


if __name__ == "__main__":
    main()
