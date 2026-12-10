"""
[06_agent/02_react_agent] 직접 만든 ReAct 루프 vs FunctionAgent — LlamaIndex

학습 목표
- 에이전트의 정체는 "LLM 호출 → 도구 실행 → 결과를 다시 LLM에" 반복이라는 것을 직접 만든 루프로 본다.
  (관찰-행동 반복, 멈춤 조건 = 도구 호출이 없는 응답, 안전장치 = 최대 단계)
- 같은 질문을 LlamaIndex 기본 에이전트(FunctionAgent)로 돌려, 직접 만든 루프와 같은 일을 한다는 것을 비교한다.

핵심 개념
- chat_with_tools: 도구 스키마(JSON)를 Ollama 채팅 API의 tools 필드로 넘겨 LLM을 부른다.
  모델은 도구를 실행하지 않고, 응답 메시지 안에 ToolCallBlock(이름·인자)만 담아 돌려준다.
- get_tool_calls_from_response: 응답에서 ToolCallBlock을 꺼내 ToolSelection(tool_id, tool_name, tool_kwargs) 목록으로 바꾼다.
- 도구 메시지(role=tool): 도구 결과를 대화 기록에 넣어 다음 LLM 호출이 "관찰"로 읽게 한다.
- FunctionAgent: 위 루프를 워크플로(이벤트 기반 단계)로 구현한 기본 에이전트. stream_events()로
  ToolCall(호출)·ToolCallResult(결과) 이벤트를 받아 루프 안쪽을 볼 수 있다.

텍스트 ReAct(04_rag/06_react_rag)와의 차이
- 텍스트 ReAct는 모델이 "Thought/Action/Action Input"을 글로 쓰고 코드가 정규식으로 파싱한다.
- 여기서는 모델이 구조화된 tool_calls를 돌려주므로 파싱이 필요 없고, "생각" 글은 보이지 않는다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/02_react_agent/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core.agent.workflow import AgentOutput, FunctionAgent, ToolCall, ToolCallResult
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow.errors import WorkflowRuntimeError
from llama_index.llms.ollama import Ollama

# 도구 원본 함수는 06_agent/01_tool_calling/shared 하나에 있다. 이 파일 위치 기준으로 경로를 넣는다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, calculate, days_between, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 이 주제는 임베딩을 쓰지 않는다(템플릿 통일용).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAX_STEPS = 6
AGENT_SYSTEM_PROMPT = "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."
AG_QUESTIONS = [
    "한빛DB를 개발하는 팀의 팀장은 누구야?",
    "GPU 인스턴스 프로젝트 책임자의 상사는 누구이고, 회사 창업 연도부터 2026년까지 몇 년이 지났어?",
]
MAX_STEPS_ANSWER = "(최대 단계 도달)"

# FunctionAgent의 max_iterations는 LLM 응답(AgentOutput) 수를 세고, "횟수 >= max_iterations"이면
# 그 응답을 처리하기 전에 오류를 낸다(0.14.26 BaseWorkflowAgent.parse_agent_output).
# 그래서 MAX_STEPS+1로 넘겨야 직접 만든 루프처럼 LLM 응답 6번까지 처리된다.
LIB_MAX_ITERATIONS = MAX_STEPS + 1


def build_tools() -> list[FunctionTool]:
    """shared의 원본 함수를 FunctionTool로 감싼다. 인자 스키마는 함수 시그니처에서 자동으로 만들어진다."""
    return [
        FunctionTool.from_defaults(fn=fn, name=fn.__name__, description=TOOL_DESCRIPTIONS[fn.__name__])
        for fn in (calculate, lookup_org, days_between)
    ]


def preview(text: str, n: int = 100) -> str:
    """결과 앞 n자를 한 줄로 보여 준다(lookup_org 결과는 여러 줄이다)."""
    return str(text)[:n].replace("\n", "⏎")


# ---------------------------------------------------------------- A) 직접 만든 루프
def run_manual_agent(llm: Ollama, question: str, tools: list[FunctionTool]) -> tuple[str, list[str]]:
    """네이티브 도구 호출로 ReAct 루프를 직접 돌린다. (최종 답, 도구 호출 순서)를 돌려준다.

    FunctionAgent가 안에서 하는 일을 라이브러리 저수준 API(chat_with_tools)만으로 다시 쓴 것이다.
    """
    tools_by_name = {t.metadata.name: t for t in tools}
    # 대화 기록 = 에이전트의 작업 메모리. 매 단계 LLM은 이 기록 전체를 다시 읽는다.
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=AGENT_SYSTEM_PROMPT),
        ChatMessage(role=MessageRole.USER, content=question),
    ]
    calls: list[str] = []

    for step in range(1, MAX_STEPS + 1):
        # 행동 결정: user_msg 없이 chat_history만 넘긴다(user_msg를 주면 기록 리스트에 덧붙여진다).
        response = llm.chat_with_tools(tools, chat_history=messages)
        selections = llm.get_tool_calls_from_response(response, error_on_no_tool_call=False)

        # 멈춤 조건: 도구 호출이 없는 응답이 최종 답이다.
        if not selections:
            return str(response.message.content or ""), calls

        # 모델의 도구 호출 메시지(ToolCallBlock 포함)를 기록에 넣어야 다음 호출이 "내가 무엇을 불렀는지" 안다.
        messages.append(response.message)
        for sel in selections:
            call = f"{sel.tool_name}({sel.tool_kwargs})"
            calls.append(call)
            print(f"  [step {step}] 도구 호출: {call}")
            # 행동 실행: 모델이 아니라 이 코드가 함수를 부른다.
            # 없는 도구·잘못된 인자는 예외로 멈추지 않고 문자열 관찰로 돌려 모델이 고칠 기회를 준다
            # (FunctionAgent도 예외를 관찰로 돌려준다. 문구는 LangChain 구현과 맞췄다).
            tool = tools_by_name.get(sel.tool_name)
            if tool is None:
                observation = f"도구 오류: 없는 도구 {sel.tool_name}"
            else:
                try:
                    observation = str(tool.call(**sel.tool_kwargs).content)
                except Exception as e:  # noqa: BLE001
                    observation = f"도구 오류: {e}"
            print(f"  [step {step}] 관찰: {preview(observation)}")
            # 관찰: 도구 결과를 role=tool 메시지로 기록에 넣는다. Ollama는 tool_call_id를 쓰지 않지만
            # (tool_id에 도구 이름이 들어 있다) FunctionAgent와 같은 모양으로 넣어 둔다.
            messages.append(
                ChatMessage(
                    role=MessageRole.TOOL,
                    content=observation,
                    additional_kwargs={"tool_call_id": sel.tool_id},
                )
            )

    # 안전장치: 모델이 끝없이 도구만 부르면 여기서 끊는다.
    return MAX_STEPS_ANSWER, calls


# ---------------------------------------------------------------- B) 기본 에이전트
async def run_library_agent(agent: FunctionAgent, question: str) -> tuple[str, list[str]]:
    """FunctionAgent로 같은 질문을 돌리며 ToolCall/ToolCallResult 이벤트를 출력한다."""
    calls: list[str] = []
    step = 0  # 도구 호출이 담긴 LLM 응답 순번(A의 step, LangChain B의 step과 같은 뜻)
    # run()은 매번 새 Context(메모리)를 만든다 → 질문끼리 대화 기록이 섞이지 않는다.
    handler = agent.run(user_msg=question, max_iterations=LIB_MAX_ITERATIONS)
    try:
        async for ev in handler.stream_events():
            # 스트림에는 AgentInput·AgentOutput·AgentStream 등도 흐른다.
            # AgentOutput(LLM 응답 하나)으로 step을 세고, print는 도구 이벤트에서만 한다.
            # 한도에 닿은 7번째 응답도 AgentOutput으로 나오지만 ToolCall 이벤트가 없어 print되지 않는다.
            if isinstance(ev, AgentOutput) and ev.tool_calls:
                step += 1
            elif isinstance(ev, ToolCallResult):
                print(f"  [step {step}] 관찰: {preview(ev.tool_output.content)}")
            elif isinstance(ev, ToolCall):
                call = f"{ev.tool_name}({ev.tool_kwargs})"
                calls.append(call)
                print(f"  [step {step}] 도구 호출: {call}")
        response = await handler
        answer = str(response.response.content or "")
    except WorkflowRuntimeError as e:
        # 기본 early_stopping_method="force"는 한도에 닿으면 예외를 낸다 → 직접 만든 루프와 같은 답으로 맞춘다.
        if "Max iterations" not in str(e):
            raise
        answer = MAX_STEPS_ANSWER
    return answer, calls


async def main() -> None:
    # thinking=False: qwen3의 <think> 추론 출력을 끈다. Ollama 클래스는 FunctionCallingLLM이라
    # chat_with_tools와 FunctionAgent 모두 네이티브 tool_calls를 쓴다.
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,
        request_timeout=120.0,
    )
    tools = build_tools()
    agent = FunctionAgent(tools=tools, llm=llm, system_prompt=AGENT_SYSTEM_PROMPT)
    print(f"[설정] LLM={LLM_MODEL}, MAX_STEPS={MAX_STEPS}, 도구={[t.metadata.name for t in tools]}")

    results = []
    for i, question in enumerate(AG_QUESTIONS, 1):
        print(f"\n{'=' * 80}\n[질문 {i}] {question}\n{'=' * 80}")
        print("--- A) 직접 만든 루프 ---")
        manual = run_manual_agent(llm, question, tools)
        print(f"  [최종 답] {manual[0]}")
        print("--- B) FunctionAgent ---")
        library = await run_library_agent(agent, question)
        print(f"  [최종 답] {library[0]}")
        results.append((question, manual, library))

    # C) 질문별로 두 방식의 답과 도구 호출 순서를 나란히 본다.
    print(f"\n{'=' * 80}\nC) 질문별 비교: 도구 호출 순서와 최종 답\n{'=' * 80}")
    for question, (m_answer, m_calls), (l_answer, l_calls) in results:
        print(f"\nQ: {question}")
        print(f"  A 도구: {' → '.join(m_calls) or '(없음)'}")
        print(f"  B 도구: {' → '.join(l_calls) or '(없음)'}")
        print(f"  A 답: {m_answer}")
        print(f"  B 답: {l_answer}")


if __name__ == "__main__":
    asyncio.run(main())
