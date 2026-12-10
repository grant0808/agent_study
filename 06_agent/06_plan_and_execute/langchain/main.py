"""
[06_agent/06] Plan-and-Execute(계획 → 실행 → 재계획) — LangChain(LangGraph)

학습 목표
- 먼저 전체 계획을 세우고(planner), 단계를 하나씩 실행한 뒤(executor),
  결과를 보고 끝낼지 계획을 고칠지 정하는(replanner) 구조를 본다.
- ReAct(02_react_agent)는 "한 번에 한 걸음"이라 계획이 머릿속(대화 기록)에만 있다.
  여기서는 계획이 state의 리스트로 눈에 보이고, LLM 호출이 역할별(planner/executor/replanner)로 나뉜다.

핵심 개념(LangChain)
- StateGraph: 노드(state를 받아 바뀐 부분 dict를 돌려주는 함수)와 엣지로 흐름을 그리는 LangGraph 그래프.
- add_conditional_edges: 노드가 끝난 뒤 state를 보고 다음 노드를 고르는 분기(여기서는 반복과 종료).
- llm.with_structured_output(Model): 응답을 Pydantic 모델로 받는다(Ollama는 JSON 스키마 형식 강제).
- create_agent: 도구 호출 루프를 가진 실행 에이전트. 계획의 "한 단계"만 맡긴다.

흐름: plan → execute_step(남은 단계가 있으면 반복) → replan → (END | 새 단계로 execute_step)

실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/06_plan_and_execute/langchain/main.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import json
import os
import sys
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# 도구 원본 함수는 06_agent/01_tool_calling/shared 한 곳에 있다. 여기서는 LangChain 도구로 감싸기만 한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, calculate, days_between, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 이 주제에서는 쓰지 않는다(공통 규칙대로 읽어만 둔다).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

AGENT_SYSTEM_PROMPT = "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."
PLANNER_PROMPT = "다음 과제를 해결할 단계별 계획을 세워라. 각 단계는 도구 하나로 끝낼 수 있는 작은 일로, 최대 4단계로 써라. 사용할 수 있는 도구: calculate(수식 계산), lookup_org(조직 정보 검색), days_between(날짜 차이).\n\n과제: {task}"
EXECUTOR_PROMPT = "전체 과제: {task}\n\n지금까지의 결과:\n{past}\n\n이번에 할 단계: {step}\n이 단계만 수행하고 결과를 한 문장으로 답하라."
REPLAN_PROMPT = "과제: {task}\n\n원래 계획:\n{plan}\n\n실행 결과:\n{past}\n\n결과로 과제에 답할 수 있으면 action을 finish로 하고 answer에 한국어 최종 답을 써라. 정보가 부족하면 action을 replan으로 하고 new_steps에 추가로 할 단계(최대 3개)를 써라."

MAX_PLAN_STEPS = 4
MAX_NEW_STEPS = 3
MAX_REPLANS = 1

PE_TASKS = [
    "GPU 인스턴스 프로젝트 책임자가 속한 본부의 본부장은 누구이고, 그 본부에 속한 팀은 몇 개야?",
    "한빛DB 출시 연도와 회사 창업 연도의 차이를 구하고, 한빛DB 백업 기능 담당자의 소속 팀을 알려 줘.",
]


# 구조화 출력 스키마. 필드 설명(description)도 JSON 스키마에 실려 모델에게 전달된다(LlamaIndex 구현과 같게).
class Plan(BaseModel):
    steps: list[str] = Field(description="과제를 풀기 위한 단계 목록(순서대로, 최대 4개)")


class Decision(BaseModel):
    action: Literal["finish", "replan"] = Field(description="finish: 지금 결과로 답할 수 있음, replan: 단계가 더 필요함")
    answer: str = Field(description="action이 finish일 때 한국어 최종 답")
    new_steps: list[str] = Field(description="action이 replan일 때 추가로 할 단계 목록(최대 3개)")


class PEState(TypedDict):
    """그래프가 노드 사이로 넘기는 state. 노드는 바뀐 키만 dict로 돌려주고, LangGraph가 덮어쓴다."""

    task: str
    plan: list[str]  # 처음 세운 계획(REPLAN_PROMPT의 "원래 계획")
    remaining: list[str]  # 아직 실행하지 않은 단계(앞에서부터 하나씩 꺼낸다)
    past_steps: list[tuple[str, str]]  # (단계, 결과)
    replans: int  # 지금까지 계획을 수정한 횟수
    answer: str  # 비어 있지 않으면 끝
    calls: dict[str, int]  # 역할별 LLM 호출 수


def build_tools() -> list[StructuredTool]:
    """shared 함수를 LangChain 도구로 감싼다. 이름·설명은 명시하고, 인자 스키마는 시그니처에서 추론된다."""
    return [
        StructuredTool.from_function(func=fn, name=fn.__name__, description=TOOL_DESCRIPTIONS[fn.__name__])
        for fn in (calculate, lookup_org, days_between)
    ]


def format_past(past_steps: list[tuple[str, str]]) -> str:
    return "\n".join(f"- {step}: {result}" for step, result in past_steps) or "(없음)"


def format_plan(plan: list[str]) -> str:
    return "\n".join(f"{i}. {step}" for i, step in enumerate(plan, start=1))


def build_graph(llm: ChatOllama):
    """planner·executor·replanner 세 역할을 노드로 두고 반복·종료를 조건부 엣지로 잇는다."""
    planner = llm.with_structured_output(Plan)
    replanner = llm.with_structured_output(Decision)
    # 실행 에이전트: 한 단계 안에서는 ReAct처럼 도구를 여러 번 부를 수 있다.
    executor = create_agent(llm, build_tools(), system_prompt=AGENT_SYSTEM_PROMPT)

    def plan(state: PEState) -> dict:
        result: Plan = planner.invoke(PLANNER_PROMPT.format(task=state["task"]))
        steps = result.steps[:MAX_PLAN_STEPS]  # 모델이 4개 넘게 써도 앞 4개만
        print("[plan] 계획:")
        print("  " + format_plan(steps).replace("\n", "\n  "))
        calls = {**state["calls"], "planner": state["calls"]["planner"] + 1}
        return {"plan": steps, "remaining": steps, "calls": calls}

    def execute_step(state: PEState) -> dict:
        step, rest = state["remaining"][0], state["remaining"][1:]
        print(f"[execute_step] 단계: {step}")
        prompt = EXECUTOR_PROMPT.format(task=state["task"], past=format_past(state["past_steps"]), step=step)
        llm_calls = 0
        try:
            # create_agent는 자체 recursion_limit 9,999를 걸어 도구 루프가 사실상 무제한이다.
            # 39: model 노드가 최대 20회 돌도록 잡은 값(LlamaIndex FunctionAgent 기본 max_iterations=20에 맞춤, 경계 1회 차이는 README 참고).
            # 넘으면 GraphRecursionError → 아래 except에서 실패 문자열로 남는다.
            out = executor.invoke({"messages": [{"role": "user", "content": prompt}]}, {"recursion_limit": 39})

            # 에이전트 내부 기록에서 도구 호출(AIMessage.tool_calls)과 결과(ToolMessage)를 꺼내 보여 준다.
            # AIMessage 하나 = 실행 에이전트의 LLM 호출 하나.
            for msg in out["messages"]:
                if isinstance(msg, AIMessage):
                    llm_calls += 1
                    for call in msg.tool_calls:
                        print(f"  도구 호출: {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
                elif isinstance(msg, ToolMessage):
                    print(f"  도구 결과: {str(msg.content)[:100]!r}")
            result = str(out["messages"][-1].content).strip()
        except Exception as err:
            # 한 단계가 실패해도 그래프 전체를 멈추지 않고, 실패를 결과로 남겨 replanner가 판단하게 한다.
            # 실패한 단계의 LLM 호출 수는 알 수 없어 더하지 않는다(llm_calls=0).
            llm_calls = 0
            result = f"(실행 실패: {type(err).__name__}: {err})"
        print(f"  단계 결과: {result}")
        calls = {**state["calls"], "executor": state["calls"]["executor"] + llm_calls}
        return {"remaining": rest, "past_steps": state["past_steps"] + [(step, result)], "calls": calls}

    def replan(state: PEState) -> dict:
        prompt = REPLAN_PROMPT.format(
            task=state["task"], plan=format_plan(state["plan"]), past=format_past(state["past_steps"])
        )
        decision: Decision = replanner.invoke(prompt)
        calls = {**state["calls"], "replanner": state["calls"]["replanner"] + 1}
        print(f"[replan] 판정: {decision.action}  (지금까지 수정 {state['replans']}회)")

        if state["replans"] >= MAX_REPLANS:
            # 한도 도달: 모델이 replan이라 해도 더 돌지 않고 지금의 answer로 끝낸다(무한 반복 방지).
            print("  계획 수정 한도 도달 → 종료")
            return {"answer": decision.answer or "(계획 수정 한도 도달)", "calls": calls}
        new_steps = decision.new_steps[:MAX_NEW_STEPS]
        if decision.action == "finish" or not new_steps:
            # 명세 해석: replan인데 new_steps가 비면 실행할 것이 없으므로 answer로 끝낸다.
            return {"answer": decision.answer or "(추가 단계 없음)", "calls": calls}
        print("  새 단계: " + " / ".join(new_steps))
        return {"remaining": new_steps, "replans": state["replans"] + 1, "calls": calls}

    def route(state: PEState) -> str:
        """plan·execute_step 뒤: 남은 단계가 있으면 실행을 반복, 다 끝났으면 replan."""
        return "execute_step" if state["remaining"] else "replan"

    def after_replan(state: PEState) -> str:
        return END if state["answer"] else "execute_step"

    graph = StateGraph(PEState)
    graph.add_node("plan", plan)
    graph.add_node("execute_step", execute_step)
    graph.add_node("replan", replan)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route, ["execute_step", "replan"])
    graph.add_conditional_edges("execute_step", route, ["execute_step", "replan"])
    graph.add_conditional_edges("replan", after_replan, ["execute_step", END])
    return graph.compile()


def main() -> None:
    # reasoning=False: qwen3의 thinking을 끈다. 켜 두면 답 앞에 긴 생각 텍스트가 붙는다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    app = build_graph(llm)

    final = []
    for i, task in enumerate(PE_TASKS, start=1):
        print(f"\n=== 과제 {i}: {task} ===")
        init: PEState = {
            "task": task, "plan": [], "remaining": [], "past_steps": [], "replans": 0, "answer": "",
            "calls": {"planner": 0, "executor": 0, "replanner": 0},
        }
        # recursion_limit: 노드 실행 횟수 상한(기본 25). 최대 plan 1 + 실행 7 + replan 2 = 10이라 기본값으로 충분.
        state = app.invoke(init)
        print(f"최종 답: {state['answer']}")
        print(f"LLM 호출 수: {state['calls']} (합계 {sum(state['calls'].values())})")
        final.append((task, state["answer"], state["calls"]))

    print("\n=== 과제별 최종 답 ===")
    for task, answer, calls in final:
        print(f"- {task}\n  → {answer}\n  LLM 호출: {calls}")


if __name__ == "__main__":
    main()
