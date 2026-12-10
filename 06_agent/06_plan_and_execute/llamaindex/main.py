"""
[06_agent/06_plan_and_execute] Plan-and-Execute 에이전트 — LlamaIndex

학습 목표
- 먼저 전체 계획을 세우고(planner), 단계별로 실행한 뒤(executor), 결과를 보고 끝낼지 계획을 고칠지
  정하는(replanner) 구조를 본다.
- ReAct(한 번에 한 걸음 생각하고 행동)와 달리 계획이 처음부터 눈에 보이고, LLM 호출이
  planner / executor / replanner 세 역할로 나뉜다는 것을 호출 수로 체감한다.

핵심 개념
- Workflow: 이벤트 기반 흐름. `@step` 메서드가 받는 이벤트 타입으로 연결된다. 반환 타입을 `A | B`로 적으면
  "어느 이벤트를 내보내느냐"가 곧 조건부 분기다(LangGraph의 조건부 엣지에 해당).
  같은 이벤트(ExecuteEvent)를 다시 내보내면 그 step이 반복된다 = 루프.
- Context.store: 한 번의 workflow 실행 동안 step끼리 공유하는 상태 저장소(LangGraph의 State에 해당).
  계획, 남은 단계, past_steps, replan 횟수, LLM 호출 수를 여기에 둔다.
- astructured_predict: Pydantic 모델을 주면 LLM 출력을 그 모델로 받는다. Ollama 통합은 JSON 스키마를
  Ollama `format`으로 넘겨 출력 형식을 강제한다(LangChain with_structured_output에 해당).
- FunctionAgent: 실행 단계 하나를 맡는 도구 호출 에이전트. 단계마다 새로 run()해 메모리가 단계끼리 섞이지 않고,
  앞 단계 결과는 EXECUTOR_PROMPT의 {past}로만 전달된다.
- LlamaIndex 0.14에는 Plan-and-Execute 전용 에이전트 클래스가 없다(옛 StructuredPlannerAgent는 제거됨).
  그래서 Workflow로 직접 짠다. LangChain도 전용 클래스 없이 LangGraph로 짜므로 두 구현의 골격이 같다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/06_plan_and_execute/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import os
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from llama_index.core.agent.workflow import AgentOutput, FunctionAgent, ToolCall, ToolCallResult
from llama_index.core.prompts import PromptTemplate
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step
from llama_index.llms.ollama import Ollama
from pydantic import BaseModel, Field

# 도구 원본 함수는 01_tool_calling/shared 한 곳에 있다(두 라이브러리가 같은 함수를 감싼다).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, calculate, days_between, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 이 주제는 임베딩을 쓰지 않는다(템플릿 통일용).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAX_PLAN_STEPS = 4  # planner가 4개 넘게 쓰면 앞 4개만
MAX_NEW_STEPS = 3  # replanner의 new_steps는 앞 3개만
MAX_REPLANS = 1  # 계획 수정은 최대 1회

AGENT_SYSTEM_PROMPT = "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."
PLANNER_PROMPT = "다음 과제를 해결할 단계별 계획을 세워라. 각 단계는 도구 하나로 끝낼 수 있는 작은 일로, 최대 4단계로 써라. 사용할 수 있는 도구: calculate(수식 계산), lookup_org(조직 정보 검색), days_between(날짜 차이).\n\n과제: {task}"
EXECUTOR_PROMPT = "전체 과제: {task}\n\n지금까지의 결과:\n{past}\n\n이번에 할 단계: {step}\n이 단계만 수행하고 결과를 한 문장으로 답하라."
REPLAN_PROMPT = "과제: {task}\n\n원래 계획:\n{plan}\n\n실행 결과:\n{past}\n\n결과로 과제에 답할 수 있으면 action을 finish로 하고 answer에 한국어 최종 답을 써라. 정보가 부족하면 action을 replan으로 하고 new_steps에 추가로 할 단계(최대 3개)를 써라."

PE_TASKS = [
    "GPU 인스턴스 프로젝트 책임자가 속한 본부의 본부장은 누구이고, 그 본부에 속한 팀은 몇 개야?",
    "한빛DB 출시 연도와 회사 창업 연도의 차이를 구하고, 한빛DB 백업 기능 담당자의 소속 팀을 알려 줘.",
]


# ---------------------------------------------------------------- 구조화 출력 모델
# 필드 이름·설명은 LangChain 구현과 글자 그대로 같아야 한다(설명이 JSON 스키마에 들어가 Ollama format으로 LLM에 간다).
# 클래스 docstring도 스키마 최상위 description에 실리므로 docstring 대신 주석을 쓴다.
# planner의 출력: 실행할 단계 목록.
class Plan(BaseModel):
    steps: list[str] = Field(description="과제를 풀기 위한 단계 목록(순서대로, 최대 4개)")


# replanner의 출력: 끝낼지(finish), 단계를 더할지(replan).
class Decision(BaseModel):
    action: Literal["finish", "replan"] = Field(description="finish: 지금 결과로 답할 수 있음, replan: 단계가 더 필요함")
    answer: str = Field(description="action이 finish일 때 한국어 최종 답")
    new_steps: list[str] = Field(description="action이 replan일 때 추가로 할 단계 목록(최대 3개)")


# ---------------------------------------------------------------- 프롬프트 채우기 도우미
def format_past(past_steps: list[tuple[str, str]]) -> str:
    """(단계, 결과) 목록 → "- {단계}: {결과}" 줄들. 없으면 "(없음)"."""
    return "\n".join(f"- {s}: {r}" for s, r in past_steps) if past_steps else "(없음)"


def format_plan(steps: list[str]) -> str:
    """단계 목록 → "{번호}. {단계}" 줄들(번호는 1부터)."""
    return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))


# ---------------------------------------------------------------- Workflow 이벤트
class ExecuteEvent(Event):
    """남은 단계를 하나 실행하라는 신호. 상태는 Context.store에 있으므로 필드가 없다."""


class ReplanEvent(Event):
    """남은 단계를 모두 실행했으니 결과를 보고 판정하라는 신호."""


class PlanAndExecuteWorkflow(Workflow):
    """plan → execute_step(반복) → replan → (StopEvent | execute_step) 흐름.

    step 이름은 LangGraph 노드 이름(plan, execute_step, replan)과 같게 했다.
    StopEvent.result: {"plan", "past_steps", "decisions", "answer", "calls"}.
    """

    def __init__(self, llm: Ollama, executor: FunctionAgent, **kwargs) -> None:
        super().__init__(**kwargs)
        self.llm = llm
        self.executor = executor

    @step
    async def plan(self, ctx: Context, ev: StartEvent) -> ExecuteEvent:
        task = ev.task
        plan = await self.llm.astructured_predict(Plan, PromptTemplate(PLANNER_PROMPT), task=task)
        steps = plan.steps[:MAX_PLAN_STEPS]
        print("[plan] 계획:")
        print("  " + format_plan(steps).replace("\n", "\n  "))

        # 공유 상태 초기화. 같은 Workflow 객체로 run()을 여러 번 해도 Context는 매번 새로 만들어진다.
        await ctx.store.set("task", task)
        await ctx.store.set("plan", steps)
        await ctx.store.set("remaining", list(steps))
        await ctx.store.set("past_steps", [])
        await ctx.store.set("replans", 0)
        await ctx.store.set("decisions", [])
        await ctx.store.set("calls", {"planner": 1, "executor": 0, "replanner": 0})
        return ExecuteEvent()

    @step
    async def execute_step(self, ctx: Context, ev: ExecuteEvent) -> ExecuteEvent | ReplanEvent:
        remaining: list[str] = await ctx.store.get("remaining")
        if not remaining:  # 계획이 비었거나 모두 실행했다 → 판정으로
            return ReplanEvent()

        task = await ctx.store.get("task")
        past_steps: list[tuple[str, str]] = await ctx.store.get("past_steps")
        calls: dict[str, int] = await ctx.store.get("calls")
        current = remaining[0]
        print(f"\n[execute_step] 단계: {current}")

        user_msg = EXECUTOR_PROMPT.format(task=task, past=format_past(past_steps), step=current)
        # 단계마다 run()을 새로 하면 에이전트 메모리가 비어 있다. 앞 단계 정보는 {past}로만 들어간다.
        handler = self.executor.run(user_msg=user_msg)
        try:
            async for e in handler.stream_events():
                if isinstance(e, AgentOutput):
                    calls["executor"] += 1  # AgentOutput 하나 = 실행 에이전트의 LLM 응답 하나
                elif isinstance(e, ToolCallResult):
                    print(f"  [도구 결과] {e.tool_name} → {str(e.tool_output.content)[:100]!r}")
                elif isinstance(e, ToolCall):
                    print(f"  [도구 호출] {e.tool_name}({e.tool_kwargs})")
            result = str((await handler).response.content).strip()
        except Exception as err:  # noqa: BLE001
            # 반복 한도 초과(WorkflowRuntimeError) 등. 실패도 결과로 남겨 replanner가 보게 한다.
            result = f"(실행 실패: {type(err).__name__}: {err})"
        print(f"  [단계 결과] {result}")

        await ctx.store.set("past_steps", past_steps + [(current, result)])
        await ctx.store.set("remaining", remaining[1:])
        await ctx.store.set("calls", calls)
        # 같은 이벤트를 다시 내보내면 이 step이 다시 실행된다(루프). 다 끝났으면 replan으로.
        return ExecuteEvent() if remaining[1:] else ReplanEvent()

    @step
    async def replan(self, ctx: Context, ev: ReplanEvent) -> ExecuteEvent | StopEvent:
        task = await ctx.store.get("task")
        plan: list[str] = await ctx.store.get("plan")
        past_steps: list[tuple[str, str]] = await ctx.store.get("past_steps")
        replans: int = await ctx.store.get("replans")
        calls: dict[str, int] = await ctx.store.get("calls")
        decisions: list[dict] = await ctx.store.get("decisions")

        decision = await self.llm.astructured_predict(
            Decision,
            PromptTemplate(REPLAN_PROMPT),
            task=task,
            plan=format_plan(plan),
            past=format_past(past_steps),
        )
        calls["replanner"] += 1
        new_steps = decision.new_steps[:MAX_NEW_STEPS]
        decisions.append({"action": decision.action, "answer": decision.answer, "new_steps": new_steps})
        await ctx.store.set("calls", calls)
        await ctx.store.set("decisions", decisions)
        print(f"\n[replan] action={decision.action} | answer={decision.answer!r} | new_steps={new_steps}")

        def stop(answer: str) -> StopEvent:
            return StopEvent(
                result={"plan": plan, "past_steps": past_steps, "decisions": decisions, "answer": answer, "calls": calls}
            )

        if replans >= MAX_REPLANS:
            # 한도 도달: action과 무관하게 지금 answer로 끝낸다.
            print(f"  계획 수정 한도({MAX_REPLANS}회) 도달 → 종료")
            return stop(decision.answer or "(계획 수정 한도 도달)")
        if decision.action == "finish" or not new_steps:
            # 명세 해석: replan인데 추가 단계가 없으면 실행할 것이 없으므로 끝낸다. answer가 비면 LangChain과 같은 문구로 채운다.
            return stop(decision.answer or "(추가 단계 없음)")

        # 계획 수정: new_steps를 남은 단계로 두고 다시 실행 루프로. "원래 계획"(plan)은 바꾸지 않는다.
        await ctx.store.set("replans", replans + 1)
        await ctx.store.set("remaining", new_steps)
        return ExecuteEvent()


async def run() -> None:
    assert format_past([]) == "(없음)"
    assert format_past([("a", "b"), ("c", "d")]) == "- a: b\n- c: d"
    assert format_plan(["x", "y"]) == "1. x\n2. y"

    # thinking=False: qwen3의 <think> 추론을 끄고 답변만 받는다(구조화 출력 JSON도 깨끗해진다).
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,
        request_timeout=120.0,
    )
    # 도구 이름·설명은 shared의 TOOL_DESCRIPTIONS를 글자 그대로 쓴다. 인자 스키마는 함수 시그니처에서 만든다.
    tools = [
        FunctionTool.from_defaults(fn=fn, name=fn.__name__, description=TOOL_DESCRIPTIONS[fn.__name__])
        for fn in (calculate, lookup_org, days_between)
    ]
    # max_iterations는 기본값(20)을 쓴다. 단계 하나는 보통 도구 1~2번이면 끝난다.
    executor = FunctionAgent(tools=tools, llm=llm, system_prompt=AGENT_SYSTEM_PROMPT)

    # timeout=None: LLM을 여러 번 부르므로 Workflow 기본 타임아웃(45초)을 넘길 수 있다.
    wf = PlanAndExecuteWorkflow(llm=llm, executor=executor, timeout=None)

    results = []
    for i, task in enumerate(PE_TASKS, 1):
        print(f"\n{'=' * 80}\n과제 {i}: {task}\n{'=' * 80}")
        r = await wf.run(task=task)
        print(f"\n[최종 답] {r['answer']}")
        print(f"[LLM 호출] {r['calls']}")
        results.append((task, r))

    print(f"\n{'=' * 80}\n요약\n{'=' * 80}")
    for i, (task, r) in enumerate(results, 1):
        c = r["calls"]
        print(f"\n[{i}] {task}")
        print("  계획:\n    " + format_plan(r["plan"]).replace("\n", "\n    "))
        print("  단계별 결과:")
        for s, res in r["past_steps"]:
            print(f"    - {s}: {res}")
        print(f"  replan 판정: {[d['action'] for d in r['decisions']]}")
        print(f"  최종 답: {r['answer']}")
        print(
            f"  LLM 호출: planner={c['planner']} executor={c['executor']} replanner={c['replanner']}"
            f" (합계 {sum(c.values())})"
        )


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
