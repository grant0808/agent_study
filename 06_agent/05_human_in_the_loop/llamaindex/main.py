"""
[06_agent/05_human_in_the_loop] 사람 승인(Human-in-the-loop) — LlamaIndex

학습 목표
- 되돌릴 수 없는 행동(메시지 전송)을 하기 전에 에이전트 실행을 멈추고 사람의 승인을 받는다.
- 멈춘 상태가 어디에 있고(Context), 어떻게 이어서 실행되는지(HumanResponseEvent를 보내면 재개) 본다.

핵심 개념
- Context: 워크플로 실행 하나의 상태 저장소(메모리, 대기 중인 이벤트 등). FunctionTool의 첫 인자를
  `ctx: Context`로 선언하면 에이전트가 실행 중인 Context를 자동으로 넣어 준다(LLM에 보이는 인자 스키마에서는 빠진다).
- ctx.wait_for_event(HumanResponseEvent, waiter_event=InputRequiredEvent(...)):
  InputRequiredEvent를 이벤트 스트림에 한 번 내보내고, HumanResponseEvent가 올 때까지 이 단계를 멈춘다.
  설치본(llama-index-workflows 2.26)은 내부 예외(WaitingForEvent)로 단계를 멈췄다가, 이벤트가 오면
  그 단계(call_tool)를 처음부터 다시 실행(replay)한다. 그래서 wait_for_event 앞의 코드는 두 번 돌 수 있다.
- 호출하는 쪽(main)은 handler.stream_events()에서 InputRequiredEvent를 보고 결정을 정한 뒤
  handler.ctx.send_event(HumanResponseEvent(...))로 돌려보낸다. 같은 handler가 그대로 이어서 실행된다.
- LangGraph와의 차이: LangGraph는 interrupt로 invoke가 "끝나고" 상태가 checkpointer에 저장되며,
  재개는 새 invoke(Command(resume=...))다. LlamaIndex는 실행(handler)이 살아 있는 채로 이벤트를 기다린다.
  프로세스를 넘겨 재개하려면 handler.ctx.to_dict()로 Context를 직렬화해 두었다가 복원한다(여기서는 쓰지 않는다).

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/05_human_in_the_loop/llamaindex/main.py
      직접 승인하려면 HITL_INTERACTIVE=1을 붙인다.
대응 구현: ../langchain/main.py
"""
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent, ToolCall, ToolCallResult
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context, HumanResponseEvent, InputRequiredEvent
from llama_index.llms.ollama import Ollama

# 도구 원본 함수는 01_tool_calling/shared 한 곳에 있다(06 공통 규칙).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
HITL_INTERACTIVE = os.getenv("HITL_INTERACTIVE") == "1"

AGENT_SYSTEM_PROMPT = "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."
SYSTEM_PROMPT = AGENT_SYSTEM_PROMPT + " 메시지를 보내야 하면 받는 사람 이름을 lookup_org로 먼저 확인한다."

SEND_MESSAGE_DESC = "사내 메신저로 to(사람 이름)에게 text를 보낸다. 보내기 전에 사용자 승인을 받는다."

HITL_REQUESTS = [
    "플랫폼팀 팀장을 찾아서 '내일 회의는 10시로 변경'이라고 메시지 보내 줘.",
    "인프라팀장에게 '서울 리전 점검 완료'라고 메시지 보내 줘.",
]

# 스크립트 승인 값: 승인 요청이 올 때마다 앞에서 하나씩 꺼낸다(기대: 1번 요청 승인, 2번 요청 거부).
APPROVALS = ["approve", "reject"]

# 실제 전송 대신 여기에 쌓는다. 승인된 것만 들어가야 한다.
SENT: list[tuple[str, str]] = []


# ---------------------------------------------------------------- 1) 승인이 필요한 도구
async def send_message(ctx: Context, to: str, text: str) -> str:
    """승인을 받은 뒤에만 메시지를 '보낸다'(SENT에 추가). 승인 지점은 도구 함수 안이다.

    주의: 이 함수는 승인 대기 후 재개될 때 처음부터 다시 실행된다(replay). 그래서 부작용(SENT 추가)은
    반드시 wait_for_event 뒤에 둔다. 승인 요청 print도 여기서 하면 두 번 찍히므로 main에서
    InputRequiredEvent를 받을 때 한 번만 찍는다.
    """
    payload = {"tool": "send_message", "to": to, "text": text}
    # waiter_id: 같은 승인 요청을 가리키는 고정 키. 재실행 때도 같은 값이어야 "이미 받은 응답"을 찾는다.
    request_id = f"send_message:{to}:{text}"
    response = await ctx.wait_for_event(
        HumanResponseEvent,
        waiter_id=request_id,
        # InputRequiredEvent는 Event라서 정해 둔 필드 외의 키워드 인자(payload)를 그대로 담는다.
        waiter_event=InputRequiredEvent(prefix="승인할까요? (approve/reject): ", request_id=request_id, **payload),
        # 도구가 동시에 여러 번 불려도 각자 자기 응답만 받도록 request_id로 짝을 맞춘다.
        requirements={"request_id": request_id},
    )
    if response.response != "approve":
        return "사용자가 전송을 거부했다."
    SENT.append((to, text))
    return f"전송 완료: {to}에게 '{text}'"


# ---------------------------------------------------------------- 2) 사람 결정
async def decide(approvals: list[str]) -> str:
    """HITL_INTERACTIVE=1이면 사용자 입력, 아니면 스크립트 승인 값을 순서대로 꺼낸다."""
    if HITL_INTERACTIVE:
        # input()은 블로킹이라 이벤트 루프를 막지 않도록 스레드에서 부른다.
        return (await asyncio.to_thread(input, "승인할까요? (approve/reject): ")).strip()
    # 스크립트 값이 떨어지면 안전하게 거부한다.
    return approvals.pop(0) if approvals else "reject"


# ---------------------------------------------------------------- 3) 요청 하나 실행
async def ask(agent: FunctionAgent, request: str, approvals: list[str]) -> str:
    """에이전트를 돌리며 도구 호출·결과·승인 요청을 출력하고, 승인 요청에는 결정을 돌려보낸다."""
    print("\n" + "=" * 80)
    print(f"요청: {request}")
    print("=" * 80)

    handler = agent.run(user_msg=request)
    # call_tool 단계가 승인 후 재실행되면 같은 ToolCall이 스트림에 한 번 더 나온다. tool_id로 한 번만 찍는다.
    seen_calls: set[str] = set()
    async for ev in handler.stream_events():
        if isinstance(ev, InputRequiredEvent):
            payload = {k: ev.get(k) for k in ("tool", "to", "text")}
            print(f"[승인 요청] {payload}")
            decision = await decide(approvals)
            print(f"[결정] {decision}")
            # 멈춰 있는 실행의 Context에 응답 이벤트를 넣으면 wait_for_event가 풀리고 그대로 이어서 실행된다.
            handler.ctx.send_event(HumanResponseEvent(response=decision, request_id=ev.get("request_id")))
        elif isinstance(ev, ToolCallResult):
            print(f"[도구 결과] {ev.tool_name} → {str(ev.tool_output.content)[:100]!r}")
        elif isinstance(ev, ToolCall) and ev.tool_id not in seen_calls:
            seen_calls.add(ev.tool_id)
            print(f"[도구 호출] {ev.tool_name}({ev.tool_kwargs})")
    response = await handler
    answer = str(response.response.content)
    print("-" * 80)
    print(f"[최종 답] {answer}")
    return answer


async def main() -> None:
    # thinking=False: qwen3의 <think> 출력을 끈다. Ollama는 네이티브 tool_calls를 지원한다.
    llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, thinking=False, request_timeout=120.0)
    tools = [
        FunctionTool.from_defaults(fn=lookup_org, name="lookup_org", description=TOOL_DESCRIPTIONS["lookup_org"]),
        # ctx: Context 인자는 FunctionTool이 알아보고 스키마에서 뺀다 → LLM에는 to, text만 보인다.
        FunctionTool.from_defaults(fn=send_message, name="send_message", description=SEND_MESSAGE_DESC),
    ]
    # timeout 기본값(None): 사람이 오래 고민해도 워크플로가 시간 초과로 끝나지 않는다.
    agent = FunctionAgent(tools=tools, llm=llm, system_prompt=SYSTEM_PROMPT)

    approvals = list(APPROVALS)
    answers = [(request, await ask(agent, request, approvals)) for request in HITL_REQUESTS]

    print("\n=== 요청별 최종 답 ===")
    for request, answer in answers:
        print(f"Q: {request}\nA: {answer}\n")
    print(f"=== SENT ({len(SENT)}건, 기대: 1건) ===")
    for to, text in SENT:
        print(f"- {to}: {text}")


if __name__ == "__main__":
    asyncio.run(main())
