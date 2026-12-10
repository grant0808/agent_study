"""
[06_agent/01] 도구 호출(Tool Calling) 한 번의 왕복 — LangChain

학습 목표
- 도구가 모델에게 어떤 JSON 스키마(이름, 설명, 인자)로 보이는지 본다.
- 모델은 도구를 "실행"하지 않는다. 호출 요청(이름 + 인자)만 내고, 실행과 결과 전달은 코드가 한다.
- 1차 호출 → 도구 실행 → 2차 호출, 한 번의 왕복으로는 여러 단계 질문을 못 끝낼 수 있음을 보고
  다음 주제(02_react_agent, 에이전트 루프)가 왜 필요한지 느낀다.

핵심 개념(LangChain)
- StructuredTool: 파이썬 함수 + 이름 + 설명 + 인자 스키마(pydantic)를 묶은 도구 객체.
  인자 스키마는 함수 시그니처(타입 힌트)에서 자동으로 만들어진다.
- convert_to_openai_tool(tool): 도구를 OpenAI 함수 호출 형식 JSON으로 바꾼다. 모델이 실제로 받는 모양이다.
- llm.bind_tools(tools): 매 호출 요청에 도구 스키마를 붙인 새 Runnable을 만든다(모델 자체는 그대로).
- AIMessage.tool_calls: 모델이 낸 호출 요청 목록. 각 항목은 {"name", "args", "id"} dict.
- ToolMessage(content, tool_call_id): 도구 결과를 "어느 요청에 대한 답인지" id로 이어 모델에게 돌려준다.

실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/01_tool_calling/langchain/main.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_ollama import ChatOllama

# 도구 원본 함수는 06_agent 공통 shared 한 곳에 있다. 여기서는 LangChain 도구로 "감싸기"만 한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, calculate, days_between, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 이 주제에서는 쓰지 않는다(공통 규칙대로 읽어만 둔다).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

AGENT_SYSTEM_PROMPT = "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."

TC_QUESTIONS = [
    "(1280+640)*3은 얼마야?",
    "2026-12-24부터 2027-01-02까지 며칠이야?",
    "한빛DB를 개발하는 팀의 팀장은 누구야?",
    "안녕, 너는 무엇을 할 수 있어?",
]

LOOP_NEEDED = "한 번의 왕복으로는 부족: 루프가 필요하다(02_react_agent)"


def build_tools() -> list[StructuredTool]:
    """shared 함수를 LangChain 도구로 감싼다. 이름·설명은 명시하고, 인자 스키마는 시그니처에서 추론된다."""
    return [
        StructuredTool.from_function(func=fn, name=fn.__name__, description=TOOL_DESCRIPTIONS[fn.__name__])
        for fn in (calculate, lookup_org, days_between)
    ]


def print_tool_calls(ai_msg: AIMessage) -> None:
    """모델이 낸 호출 요청(이름 + 인자)을 보여 준다. 이 시점에는 아직 아무 도구도 실행되지 않았다."""
    for call in ai_msg.tool_calls:
        print(f"  요청: {call['name']}({json.dumps(call['args'], ensure_ascii=False)})  id={call['id']}")


def run_tool_calls(ai_msg: AIMessage, tools_by_name: dict[str, StructuredTool]) -> list[ToolMessage]:
    """요청된 도구를 "코드가" 실행하고, 결과를 tool_call_id로 요청에 연결한 ToolMessage로 만든다."""
    tool_messages = []
    for call in ai_msg.tool_calls:
        tool = tools_by_name.get(call["name"])
        if tool is None:
            # 모델이 없는 도구 이름을 지어낼 수 있다. 예외 대신 문자열로 알려 모델이 읽게 한다.
            result = f"도구 오류: 없는 도구 {call['name']}"
        else:
            try:
                # invoke(dict)는 args를 인자 스키마로 검증한 뒤 원본 함수를 부른다.
                result = str(tool.invoke(call["args"]))
            except Exception as e:  # 인자 이름·타입이 틀린 경우(스키마 검증 실패)
                result = f"도구 오류: {e}"
        print(f"  실행: {call['name']} → {result[:100]!r}")
        tool_messages.append(ToolMessage(content=result, tool_call_id=call["id"], name=call["name"]))
    return tool_messages


def answer_once(llm_with_tools, tools_by_name: dict[str, StructuredTool], question: str) -> str:
    """질문 하나를 '1차 호출 → 도구 실행 → 2차 호출' 한 번의 왕복으로 처리하고 최종 답(또는 중단 사유)을 돌려준다."""
    messages: list[BaseMessage] = [SystemMessage(AGENT_SYSTEM_PROMPT), HumanMessage(question)]

    # 2) 1차 호출: 모델은 답을 쓰거나, 도구 호출 요청만 담은 AIMessage를 돌려준다.
    first = llm_with_tools.invoke(messages)
    if not first.tool_calls:
        print("  도구 호출 없음")
        print(f"  답: {first.content}")
        return first.content
    print(f"  1차 호출 → 도구 호출 요청 {len(first.tool_calls)}개")
    print_tool_calls(first)

    # 3) 코드가 도구를 실행한다. 모델에게는 "요청한 AIMessage + 그 결과 ToolMessage들"을 순서대로 붙여 보낸다.
    #    AIMessage를 빼면 모델은 tool_call_id가 가리키는 요청을 찾을 수 없다.
    messages.append(first)
    messages += run_tool_calls(first, tools_by_name)

    # 4) 2차 호출: 도구 바인딩을 유지하므로 모델은 답 대신 또 도구를 요청할 수도 있다.
    second = llm_with_tools.invoke(messages)
    if second.tool_calls:
        print(f"  2차 호출 → 또 도구 호출 요청 {len(second.tool_calls)}개(실행하지 않음)")
        print_tool_calls(second)
        print(f"  {LOOP_NEEDED}")
        return LOOP_NEEDED
    print(f"  2차 호출 → 답: {second.content}")
    return second.content


def main() -> None:
    # reasoning=False: qwen3의 thinking을 끈다. 켜 두면 답 앞에 긴 생각 텍스트가 붙어 흐름이 잘 안 보인다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    tools = build_tools()
    tools_by_name = {t.name: t for t in tools}

    # 1) [처음 한 번] 모델이 받는 도구 스키마. 모델은 함수 본문을 못 보고, 이 JSON만 보고 도구를 고른다.
    print("=== 1) 도구 스키마(OpenAI 함수 호출 형식) ===")
    for t in tools:
        print(json.dumps(convert_to_openai_tool(t), ensure_ascii=False, indent=2))

    # bind_tools: 이후 모든 호출에 위 스키마가 함께 전송된다.
    llm_with_tools = llm.bind_tools(tools)

    final_answers = []
    for i, question in enumerate(TC_QUESTIONS, start=1):
        print(f"\n=== 질문 {i}: {question} ===")
        final_answers.append(answer_once(llm_with_tools, tools_by_name, question))

    print("\n=== 질문별 최종 답 ===")
    for question, answer in zip(TC_QUESTIONS, final_answers):
        print(f"- {question}\n  → {answer}")


if __name__ == "__main__":
    main()
