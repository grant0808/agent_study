"""
[08_projects/03] MCP 개인 비서 — CLI 대화·데모 진입점 (LangChain)

학습 목표
- 한 thread_id로 여러 턴을 이어 가며, 앞 턴에서 찾은 내용("방금 메모")을 다음 턴이 기억하는지 본다.
- 승인 대상 도구가 불리면 실행이 멈추고(__interrupt__), 사람의 결정(approve/reject)을 받아 이어서 실행한다.
- 턴마다 어느 서버의 어떤 도구가 불렸는지 출력해 여러 MCP 서버를 넘나드는 모습을 본다.

핵심 개념
- ainvoke 결과의 `__interrupt__`: [Interrupt(value=HITLRequest, id=...)] (설치본 langgraph 1.2, 기본 version="v1").
  HITLRequest["action_requests"]에 승인할 도구 호출(name, args, description)이 순서대로 들어 있다.
- Command(resume=...): 같은 thread_id config로 다시 부르면 멈춘 미들웨어 단계부터 이어서 실행한다.
  재개 때 멈춘 노드가 다시 실행되므로 승인 요청 print는 미들웨어 안이 아니라 여기(호출 쪽)에서 한 번만 한다.
- MCP 도구는 coroutine만 있으므로 agent.ainvoke로 부른다.

실행: PYTHONIOENCODING=utf-8 uv run python 08_projects/03_mcp_assistant/main.py --demo
      (대화 모드는 --demo 없이 실행, "exit"로 종료)
구성: assistant.py(MCP 클라이언트·에이전트), servers/notes_server.py(메모 MCP 서버)
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import argparse
import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from assistant import open_assistant

DEMO_TURNS = [
    "보안팀장이 누구야?",
    "보안 사고 신고 기한을 찾아서 '보안 사고 신고'라는 제목으로 메모해 줘.",
    "지금까지 저장한 메모 보여 줘.",
    "방금 메모 지워 줘.",
]
DEMO_APPROVALS = ["approve", "reject"]


def preview(text: str, n: int = 150) -> str:
    """앞 n자를 한 줄로 보여 준다."""
    return str(text)[:n].replace("\n", " / ")


def print_new_messages(messages: list, start: int, server_of: dict[str, str]) -> None:
    """지난번 이후 새로 쌓인 메시지에서 도구 호출(서버 이름 포함)·결과를 print한다."""
    for msg in messages[start:]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                print(f"  [도구 호출] {server_of.get(call['name'], '?')}.{call['name']}({call['args']})")
        elif isinstance(msg, ToolMessage):
            status = " (오류·거부)" if msg.status == "error" else ""
            print(f"  [도구 결과]{status} {msg.name}: {preview(msg.text)}")


async def run_turn(agent, text: str, config: dict, decide, server_of: dict[str, str]) -> str:
    """사용자 입력 한 턴을 실행한다. 승인 요청이 나오면 decide(action)로 결정을 받아 재개하고 최종 답을 돌려준다."""
    result = await agent.ainvoke({"messages": [HumanMessage(text)]}, config)
    # 같은 thread의 이전 턴 메시지도 result에 들어 있으므로, 이번 턴 입력 위치부터 출력한다.
    seen = max(i for i, m in enumerate(result["messages"]) if isinstance(m, HumanMessage))
    while True:
        print_new_messages(result["messages"], seen, server_of)
        seen = len(result["messages"])
        interrupts = result.get("__interrupt__")
        if not interrupts:
            break
        # batched 모드: 모델 응답 하나당 interrupt 하나. 그 안의 action_requests 순서대로 결정을 만든다.
        # shortcut: 기본 batched에서는 interrupt가 하나뿐이라 첫 번째만 본다. 다른 interrupt 원인이 생기면 id별 resume으로 바꾼다.
        decisions = []
        for action in interrupts[0].value["action_requests"]:
            print(f"  [승인 요청] {server_of.get(action['name'], '?')}.{action['name']}({action['args']})")
            choice = decide(action)
            print(f"  [결정] {choice}")
            decisions.append({"type": "approve"} if choice == "approve" else {"type": "reject"})
        result = await agent.ainvoke(Command(resume={"decisions": decisions}), config)
    return result["messages"][-1].text


def ask_console(action: dict) -> str:
    """콘솔에서 approve/reject를 받는다. 그 밖의 입력은 다시 묻는다."""
    while True:
        choice = input("  승인할까요? (approve/reject): ").strip().lower()
        if choice in ("approve", "reject"):
            return choice


async def main() -> None:
    parser = argparse.ArgumentParser(description="MCP 서버 세 개(company·docs·notes)를 묶은 개인 비서")
    parser.add_argument("--demo", action="store_true", help="DEMO_TURNS를 순서대로 넣고 승인은 DEMO_APPROVALS로 자동 결정")
    args = parser.parse_args()

    async with open_assistant() as (agent, tools_by_server):
        print("=== 서버별 MCP 도구 ===")
        for name, tools in tools_by_server.items():
            print(f"[{name}] {len(tools)}개")
            for t in tools:
                print(f"  - {t.name}: {t.description}")
        server_of = {t.name: name for name, tools in tools_by_server.items() for t in tools}

        if args.demo:
            approvals = list(DEMO_APPROVALS)
            # shortcut: 데모 승인 값이 바닥나면 안전하게 거부로 둔다(승인 요청이 늘면 DEMO_APPROVALS를 늘린다).
            decide = lambda action: approvals.pop(0) if approvals else "reject"  # noqa: E731
            config = {"configurable": {"thread_id": "demo"}}
            for i, turn in enumerate(DEMO_TURNS, 1):
                print(f"\n{'=' * 80}\n[턴 {i}] {turn}\n{'=' * 80}")
                answer = await run_turn(agent, turn, config, decide, server_of)
                print(f"\n[답] {answer}")
            return

        config = {"configurable": {"thread_id": "cli"}}
        print('\n대화를 시작합니다. 끝내려면 "exit"를 입력하세요.')
        while True:
            text = input("\n나> ").strip()
            if text == "exit":
                break
            if text:
                answer = await run_turn(agent, text, config, ask_console, server_of)
                print(f"\n비서> {answer}")


if __name__ == "__main__":
    asyncio.run(main())
