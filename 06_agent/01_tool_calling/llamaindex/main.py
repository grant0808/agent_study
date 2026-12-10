"""
[06_agent/01_tool_calling] 도구 호출(function calling) 한 번의 왕복 — LlamaIndex

학습 목표
- 파이썬 함수가 모델에게 어떤 JSON 스키마(이름·설명·인자)로 보이는지 print로 확인한다.
- 모델은 도구를 "실행"하지 않는다. 호출 요청(도구 이름 + 인자)만 내고, 실행과 결과 전달은 이 코드가 한다.
- 1차 호출 → 도구 실행 → 2차 호출, 이 한 번의 왕복으로는 여러 단계 질문(lookup 두 번)을 못 끝낼 수 있다.
  그때 멈추고 "루프가 필요하다"를 보여 준다. 그 루프가 다음 주제 02_react_agent다.

핵심 개념
- FunctionTool: 파이썬 함수를 도구로 감싼다. 함수 시그니처(타입 힌트)로 인자 JSON 스키마를 만든다.
- tool.metadata.to_openai_tool(): 모델에게 넘어가는 도구 스키마(OpenAI 함수 호출 형식). Ollama도 이 형식을 받는다.
- llm.chat_with_tools(tools, chat_history=...): 도구 스키마를 함께 넘겨 채팅한다(LangChain bind_tools + invoke).
- llm.get_tool_calls_from_response(...): 응답 메시지의 ToolCallBlock을 ToolSelection(id, 이름, 인자) 목록으로 꺼낸다.
- ChatMessage(role="tool"): 도구 결과를 대화에 붙이는 메시지(LangChain ToolMessage).

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 설치본 소스 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/01_tool_calling/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core.llms import ChatMessage
from llama_index.core.llms.llm import ToolSelection
from llama_index.core.tools import FunctionTool
from llama_index.llms.ollama import Ollama

# 도구 원본 함수는 shared 한 곳에 있다. 파일 위치 기준으로 넣어 어느 폴더에서 실행해도 찾게 한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, calculate, days_between, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 이 주제는 임베딩을 쓰지 않는다(템플릿 통일용).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

AGENT_SYSTEM_PROMPT = "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."

TC_QUESTIONS = [
    "(1280+640)*3은 얼마야?",
    "2026-12-24부터 2027-01-02까지 며칠이야?",
    "한빛DB를 개발하는 팀의 팀장은 누구야?",
    "안녕, 너는 무엇을 할 수 있어?",
]

LOOP_NEEDED = "한 번의 왕복으로는 부족: 루프가 필요하다(02_react_agent)"


def build_tools() -> list[FunctionTool]:
    """원본 함수를 FunctionTool로 감싼다. 이름·설명은 LangChain 구현과 글자 그대로 같다(shared 상수)."""
    return [
        FunctionTool.from_defaults(fn=fn, name=fn.__name__, description=TOOL_DESCRIPTIONS[fn.__name__])
        for fn in (calculate, lookup_org, days_between)
    ]


def print_tool_calls(tool_calls: list[ToolSelection]) -> None:
    """모델이 낸 호출 요청(이름 + 인자)을 보여 준다. 이 시점에는 아직 아무 도구도 실행되지 않았다."""
    for tc in tool_calls:
        print(f"  요청: {tc.tool_name}({json.dumps(tc.tool_kwargs, ensure_ascii=False)})  id={tc.tool_id}")


def run_tool_calls(tool_calls: list[ToolSelection], tools_by_name: dict[str, FunctionTool]) -> list[ChatMessage]:
    """요청된 도구를 "코드가" 실행하고, 결과를 role="tool" 메시지로 만든다."""
    tool_messages = []
    for tc in tool_calls:
        tool = tools_by_name.get(tc.tool_name)
        if tool is None:
            # 모델이 없는 도구 이름을 지어낼 수 있다. 예외 대신 문자열로 알려 모델이 읽게 한다.
            result = f"도구 오류: 없는 도구 {tc.tool_name}"
        else:
            try:
                # FunctionTool은 인자 스키마 검증 없이 원본 함수를 kwargs로 부른다.
                # 인자 이름이 틀리면 TypeError가 난다(LangChain은 pydantic 검증 오류).
                # call_tool_with_selection을 쓰지 않는 이유: 예외를 "Encountered error: ..."로 바꿔
                # LangChain과 오류 문자열이 달라지기 때문.
                result = str(tool(**tc.tool_kwargs).content)
            except Exception as e:
                result = f"도구 오류: {e}"
        print(f"  실행: {tc.tool_name} → {result[:100]!r}")
        # Ollama는 tool call id를 주지 않아 LlamaIndex가 tool_id에 도구 이름을 넣는다.
        # 또 설치본(llama-index-llms-ollama 0.12.0) _convert_to_ollama_messages는 additional_kwargs 중
        # "tool_calls"만 읽고 tool_call_id·name은 Ollama로 보내지 않는다. 명세대로 붙여 두지만,
        # 실제로 결과와 요청을 잇는 것은 "메시지 순서"뿐이다(LangChain 노트와 비교 포인트).
        tool_messages.append(
            ChatMessage(role="tool", content=result, additional_kwargs={"tool_call_id": tc.tool_id, "name": tc.tool_name})
        )
    return tool_messages


def answer_once(llm: Ollama, tools: list[FunctionTool], question: str) -> str:
    """질문 하나를 '1차 호출 → 도구 실행 → 2차 호출' 한 번의 왕복으로 처리하고 최종 답(또는 중단 사유)을 돌려준다."""
    tools_by_name = {t.metadata.name: t for t in tools}
    history = [
        ChatMessage(role="system", content=AGENT_SYSTEM_PROMPT),
        ChatMessage(role="user", content=question),
    ]

    # 2) 1차 호출. allow_parallel_tool_calls=True: 기본값 False면 Ollama 구현이 첫 요청 하나만 남기고
    #    나머지를 지운다(force_single_tool_call). LangChain처럼 모델이 낸 요청을 모두 보려고 켠다.
    #    chat_history는 Ollama 구현이 그대로 append해 쓰므로 복사본을 넘긴다.
    first = llm.chat_with_tools(tools, chat_history=list(history), allow_parallel_tool_calls=True)
    first_calls = llm.get_tool_calls_from_response(first, error_on_no_tool_call=False)
    if not first_calls:
        answer = first.message.content or ""
        print("  도구 호출 없음")
        print(f"  답: {answer}")
        return answer
    print(f"  1차 호출 → 도구 호출 요청 {len(first_calls)}개")
    print_tool_calls(first_calls)

    # 3) 모델의 요청 메시지(ToolCallBlock 포함)와 도구 결과를 순서대로 붙인다. 요청 메시지가 없으면
    #    2차 호출에서 모델은 "내가 무엇을 요청했는지" 모른 채 도구 결과만 받게 된다.
    history.append(first.message)
    history += run_tool_calls(first_calls, tools_by_name)

    # 4) 2차 호출(도구 바인딩 유지). 모델이 결과를 읽고 답하거나, 또 다른 도구를 요청한다.
    second = llm.chat_with_tools(tools, chat_history=list(history), allow_parallel_tool_calls=True)
    second_calls = llm.get_tool_calls_from_response(second, error_on_no_tool_call=False)
    if second_calls:
        print(f"  2차 호출 → 또 도구 호출 요청 {len(second_calls)}개(실행하지 않음)")
        print_tool_calls(second_calls)
        print(f"  {LOOP_NEEDED}")
        return LOOP_NEEDED
    answer = second.message.content or ""
    print(f"  2차 호출 → 답: {answer}")
    return answer


def main() -> None:
    # thinking=False: qwen3의 <think> 추론을 꺼서 응답을 짧고 빠르게 한다(LangChain reasoning=False).
    llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, thinking=False, request_timeout=120.0)
    tools = build_tools()

    # 1) [처음 한 번] 모델이 받는 도구 스키마. 모델은 함수 본문을 못 보고 이 JSON만 보고 도구를 고른다.
    print("=== 1) 도구 스키마(OpenAI 함수 호출 형식) ===")
    for tool in tools:
        print(json.dumps(tool.metadata.to_openai_tool(), ensure_ascii=False, indent=2))

    final_answers = []
    for i, question in enumerate(TC_QUESTIONS, start=1):
        print(f"\n=== 질문 {i}: {question} ===")
        final_answers.append(answer_once(llm, tools, question))

    print("\n=== 질문별 최종 답 ===")
    for question, answer in zip(TC_QUESTIONS, final_answers):
        print(f"- {question}\n  → {answer}")


if __name__ == "__main__":
    main()
