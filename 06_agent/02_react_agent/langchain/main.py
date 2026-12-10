"""
[06_agent/02] ReAct 에이전트 루프 직접 만들기 vs create_agent — LangChain

학습 목표
- 에이전트 = "LLM 호출 → 도구 실행 → 결과를 다시 LLM에" 반복이라는 것을 for 루프로 직접 만들어 본다.
  (관찰-행동 반복, 멈춤 조건 = 도구 호출이 없는 응답, 안전장치 = 최대 단계)
- 같은 질문을 LangChain 기본 에이전트(create_agent)로 돌려, 직접 만든 루프와 같은 일을 한다는 것을 비교한다.

핵심 개념
- bind_tools: 도구의 이름·설명·인자 스키마를 모델 요청에 실어 보낸다. 모델은 도구를 실행하지 않고
  AIMessage.tool_calls에 {"name", "args", "id"}만 돌려준다. 실행은 우리 코드가 한다.
- ToolMessage: 도구 결과를 대화에 넣는 메시지. tool_call_id로 "어느 호출의 결과인지"를 모델에 알려 준다.
- 텍스트 ReAct(04_rag/06_react_rag)는 "Thought/Action/Observation" 글자를 프롬프트로 시키고 파싱했다.
  여기서는 모델의 네이티브 도구 호출을 쓰므로 파싱이 없다. 루프 구조(행동 → 관찰 → 다시 생각)는 같다.
- create_agent: 내부는 LangGraph 그래프로 "model" 노드 ↔ "tools" 노드를 tool_calls가 없을 때까지 오간다.
  recursion_limit는 노드 실행 횟수 한도다. 도구 한 라운드 = 노드 2개이므로 2*MAX_STEPS+1로 맞춘다.

실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/02_react_agent/langchain/main.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 실행하지 않음)
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.errors import GraphRecursionError

# 06_agent 공통 도구 원본(순수 파이썬)을 파일 위치 기준으로 import한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, calculate, days_between, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAX_STEPS = 6
MAX_STEPS_ANSWER = "(최대 단계 도달)"
AGENT_SYSTEM_PROMPT = (
    "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. "
    "계산은 반드시 calculate 도구로 한다."
)
AG_QUESTIONS = [
    "한빛DB를 개발하는 팀의 팀장은 누구야?",
    "GPU 인스턴스 프로젝트 책임자의 상사는 누구이고, 회사 창업 연도부터 2026년까지 몇 년이 지났어?",
]

# 원본 함수를 @tool로 감싼다. 이름·설명은 LlamaIndex 구현과 글자 그대로 같게 shared 상수에서 가져온다.
# 인자 이름(expression, keyword, start_date, end_date)은 함수 시그니처에서 그대로 스키마가 된다.
TOOLS = [tool(fn.__name__, description=TOOL_DESCRIPTIONS[fn.__name__])(fn) for fn in (calculate, lookup_org, days_between)]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def preview(text: str, n: int = 100) -> str:
    """결과 앞 n자를 한 줄로 보여 준다."""
    return str(text)[:n].replace("\n", "⏎")


def run_manual_agent(llm: ChatOllama, question: str) -> tuple[str, list[str]]:
    """A) 직접 만든 ReAct 루프. (최종 답, 도구 호출 순서)를 돌려준다.

    create_agent가 그래프로 하는 일을 for 문 하나로 풀어 쓴 것이다.
    """
    llm_with_tools = llm.bind_tools(TOOLS)
    messages = [SystemMessage(AGENT_SYSTEM_PROMPT), HumanMessage(question)]
    calls: list[str] = []
    for step in range(1, MAX_STEPS + 1):
        ai: AIMessage = llm_with_tools.invoke(messages)
        messages.append(ai)  # 모델의 도구 요청도 기록에 남겨야 다음 호출에서 ToolMessage와 짝이 맞는다.
        # 멈춤 조건: 모델이 더 부를 도구가 없다고 판단하면 그 응답이 최종 답이다.
        if not ai.tool_calls:
            return ai.content, calls
        for call in ai.tool_calls:
            print(f"  [step {step}] 도구 호출: {call['name']}({call['args']})")
            calls.append(f"{call['name']}({call['args']})")
            if call["name"] in TOOLS_BY_NAME:
                try:
                    result = TOOLS_BY_NAME[call["name"]].invoke(call["args"])
                except Exception as e:  # 인자 스키마 불일치 등. 오류도 관찰로 돌려줘야 모델이 고쳐 부를 수 있다.
                    result = f"도구 오류: {e}"
            else:
                result = f"도구 오류: 없는 도구 {call['name']}"
            print(f"  [step {step}] 관찰: {preview(result)}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"]))
    # 안전장치: 도구 호출만 반복하면 여기서 끊는다(무한 루프·비용 폭주 방지).
    return MAX_STEPS_ANSWER, calls


def run_builtin_agent(agent, question: str) -> tuple[str, list[str]]:
    """B) create_agent 실행 후 메시지 기록에서 도구 호출·결과를 꺼내 print한다."""
    state = {"messages": []}
    answer = ""
    try:
        # stream_mode="values"의 마지막 값 = invoke 결과(전체 상태). 한도 초과로 예외가 나도
        # 그 직전까지의 기록을 남기려고 invoke 대신 stream으로 받는다.
        for state in agent.stream(
            {"messages": [HumanMessage(question)]},
            config={"recursion_limit": 2 * MAX_STEPS + 1},
            stream_mode="values",
        ):
            pass
    except GraphRecursionError:
        answer = MAX_STEPS_ANSWER

    calls: list[str] = []
    step, final = 0, ""
    for msg in state["messages"]:
        # 한도에 닿으면 기록 끝에 7번째 model 응답이 남는다. 그 도구 호출은 실행되지 않았으므로 건너뛴다.
        if isinstance(msg, AIMessage) and step == MAX_STEPS:
            break
        if isinstance(msg, AIMessage) and msg.tool_calls:
            step += 1
            for call in msg.tool_calls:
                print(f"  [step {step}] 도구 호출: {call['name']}({call['args']})")
                calls.append(f"{call['name']}({call['args']})")
        elif isinstance(msg, ToolMessage):
            print(f"  [step {step}] 관찰: {preview(msg.content)}")
        elif isinstance(msg, AIMessage):
            final = msg.content  # tool_calls가 없는 AIMessage = 최종 답
    return answer or final, calls


def main() -> None:
    # reasoning=False: qwen3의 thinking 출력을 끈다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    # system_prompt는 그래프가 매 model 노드 호출 앞에 붙인다(직접 루프의 SystemMessage와 같은 역할).
    agent = create_agent(llm, TOOLS, system_prompt=AGENT_SYSTEM_PROMPT)
    print(f"[설정] LLM={LLM_MODEL}, MAX_STEPS={MAX_STEPS}, 도구={list(TOOLS_BY_NAME)}")

    results = []
    for i, question in enumerate(AG_QUESTIONS, 1):
        print(f"\n{'=' * 80}\n[질문 {i}] {question}\n{'=' * 80}")
        print("--- A) 직접 만든 루프 ---")
        manual = run_manual_agent(llm, question)
        print(f"  [최종 답] {manual[0]}")
        print("--- B) create_agent ---")
        builtin = run_builtin_agent(agent, question)
        print(f"  [최종 답] {builtin[0]}")
        results.append((question, manual, builtin))

    print(f"\n{'=' * 80}\nC) 질문별 비교: 도구 호출 순서와 최종 답\n{'=' * 80}")
    for question, (m_answer, m_calls), (b_answer, b_calls) in results:
        print(f"\nQ: {question}")
        print(f"  A 도구: {' → '.join(m_calls) or '(없음)'}")
        print(f"  B 도구: {' → '.join(b_calls) or '(없음)'}")
        print(f"  A 답: {m_answer}")
        print(f"  B 답: {b_answer}")


if __name__ == "__main__":
    main()
