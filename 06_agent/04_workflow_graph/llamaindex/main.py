"""
[주제] 워크플로 그래프 (정해진 흐름) — LlamaIndex Workflows

학습 목표
- 에이전트처럼 LLM이 다음 행동을 고르는 대신, 개발자가 정한 흐름(파이프라인)을 이벤트 기반 워크플로로 짠다.
- 상태 전달, 병렬 분기(fan-out)와 합류(fan-in), 조건 분기, 되돌아가는 루프, 실행 중 이벤트 스트리밍을 한 예제에서 본다.

핵심 개념
- Workflow: `@step` 메서드들의 모음. step은 특정 Event를 받아 다음 Event를 돌려준다.
  LangGraph가 "노드 + 엣지"를 따로 선언한다면, Workflows는 step의 입력/반환 타입 힌트가 곧 엣지다.
- Event: step 사이의 화살표에 실린 값. 어떤 Event를 돌려주느냐가 곧 조건 분기다.
- fan-out: `ctx.send_event(...)`를 여러 번 부르면 이벤트가 여러 개 생기고, 받는 step의 `num_workers`만큼 동시에 돈다.
- fan-in: `ctx.collect_events(ev, [타입, ...])`가 기대한 이벤트가 모두 올 때까지 None을 돌려주며 모은다.
- 루프: 이전 step이 받는 Event를 돌려주면 그 step으로 되돌아간다(여기서는 shorten → check).
- 상태(ctx.store): step 사이에 공유하는 dict 같은 저장소. LangGraph의 TypedDict 상태에 해당한다.
- 스트리밍: step 안에서 `ctx.write_event_to_stream(ev)`로 진행 이벤트를 내보내고,
  바깥에서 `handler.stream_events()`로 받아 print한다(LangGraph의 stream_mode="updates"에 해당).

흐름 (step 이름은 LangChain 구현의 노드 이름과 같게 했다)
  load ─send_event×6→ summarize(×3 문서), keywords(×3 문서)  [병렬]
       → merge(6개 모이면 문서별로 합침) → check ─200자 초과 문서 있음(문서당 1회)→ shorten → check
                                                └없음→ report → 끝

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/04_workflow_graph/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step
from llama_index.llms.ollama import Ollama
from workflows.utils import get_steps_from_instance  # llama_index.core.workflow가 감싸는 원래 패키지

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 이 주제는 임베딩을 쓰지 않는다(템플릿 규칙상 읽기만 함)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
MAX_SUMMARY_CHARS = 200
MAX_SHORTEN_PER_DOC = 1  # 문서마다 shorten 최대 1회(넘어도 1회 뒤엔 통과)

# 프롬프트. 두 구현이 글자 단위로 같다.
SUMMARY_PROMPT = "다음 문서를 한국어 두 문장으로 요약하라.\n\n{doc}"
KEYWORD_PROMPT = "다음 문서의 핵심 키워드 5개를 쉼표로 구분해 한 줄로만 써라.\n\n{doc}"
SHORTEN_PROMPT = "다음 요약을 120자 이내의 한 문장으로 줄여라.\n\n{summary}"


# ---------------------------------------------------------------- 1) 이벤트 = step 사이의 화살표
class SummarizeEvent(Event):
    """fan-out: 문서 하나를 summarize step으로 보낸다."""

    name: str
    text: str


class KeywordsEvent(Event):
    """fan-out: 문서 하나를 keywords step으로 보낸다."""

    name: str
    text: str


class SummaryDone(Event):
    """summarize 결과. merge가 모은다."""

    name: str
    summary: str


class KeywordsDone(Event):
    """keywords 결과. merge가 모은다."""

    name: str
    keywords: str


class CheckEvent(Event):
    """check로 간다(merge 뒤 처음, 또는 shorten 뒤 되돌아옴)."""


class ShortenEvent(Event):
    """shorten으로 간다. 다시 줄일 문서 이름만 싣는다."""

    names: list[str]


class ReportEvent(Event):
    """report로 간다."""


class ProgressEvent(Event):
    """스트리밍 전용 진행 메시지. 어떤 step도 받지 않고 handler.stream_events()로만 나간다."""

    msg: str


# ---------------------------------------------------------------- 2) 워크플로
class DocReviewWorkflow(Workflow):
    def __init__(self, llm, **kwargs):
        super().__init__(**kwargs)
        self.llm = llm

    async def ask(self, ctx: Context, prompt: str) -> str:
        """LLM 호출 한 번. 병렬 worker들이 동시에 세므로 edit_state(쓰기 잠금)로 llm_calls를 올린다."""
        text = (await self.llm.acomplete(prompt)).text.strip()
        async with ctx.store.edit_state() as state:
            state["llm_calls"] += 1
        return text

    @step
    async def load(self, ctx: Context, ev: StartEvent) -> SummarizeEvent | KeywordsEvent | None:
        """파일 3개를 읽고, 문서 3개 × 작업 2개 = 6개 이벤트를 보낸다(fan-out)."""
        docs = [{"name": p.name, "text": p.read_text(encoding="utf-8")} for p in MAIN_CORPUS]
        # 상태 초기화. results는 문서별 {name, summary, keywords}, shorten_counts는 문서별 shorten 횟수.
        await ctx.store.set("doc_count", len(docs))
        await ctx.store.set("results", [])
        await ctx.store.set("shorten_counts", {d["name"]: 0 for d in docs})
        await ctx.store.set("llm_calls", 0)
        for d in docs:
            ctx.send_event(SummarizeEvent(**d))
            ctx.send_event(KeywordsEvent(**d))
        ctx.write_event_to_stream(ProgressEvent(msg=f"[load] 문서 {len(docs)}개 → 작업 {len(docs) * 2}개 fan-out"))
        return None  # 다음 이벤트는 send_event로 이미 보냈다

    # num_workers: 이 step이 동시에 몇 개까지 돌 수 있는가. 문서 3개를 한꺼번에 처리하려고 3으로 둔다.
    @step(num_workers=3)
    async def summarize(self, ctx: Context, ev: SummarizeEvent) -> SummaryDone:
        summary = await self.ask(ctx, SUMMARY_PROMPT.format(doc=ev.text))
        ctx.write_event_to_stream(ProgressEvent(msg=f"[summarize] {ev.name} ({len(summary)}자)"))
        return SummaryDone(name=ev.name, summary=summary)

    @step(num_workers=3)
    async def keywords(self, ctx: Context, ev: KeywordsEvent) -> KeywordsDone:
        keywords = await self.ask(ctx, KEYWORD_PROMPT.format(doc=ev.text))
        ctx.write_event_to_stream(ProgressEvent(msg=f"[keywords] {ev.name}: {keywords}"))
        return KeywordsDone(name=ev.name, keywords=keywords)

    # 모으는 step은 1개만 돌려 합류 순서를 단순하게 둔다(2.26.1 런타임은 기본값에서도 스냅샷을 다시 돌려 합류를 처리한다).
    @step(num_workers=1)
    async def merge(self, ctx: Context, ev: SummaryDone | KeywordsDone) -> CheckEvent | None:
        """fan-in: 6개 결과가 다 올 때까지 기다렸다가 문서별로 합친다."""
        n = await ctx.store.get("doc_count")
        events = ctx.collect_events(ev, [SummaryDone, KeywordsDone] * n)
        if events is None:
            return None  # 아직 덜 모였다. 이 호출은 아무 데로도 가지 않는다.
        # 완료 순서는 매번 다를 수 있으므로 이름으로 짝짓고, 순서는 MAIN_CORPUS 순서로 맞춘다.
        summaries = {e.name: e.summary for e in events if isinstance(e, SummaryDone)}
        keywords = {e.name: e.keywords for e in events if isinstance(e, KeywordsDone)}
        results = [{"name": p.name, "summary": summaries[p.name], "keywords": keywords[p.name]} for p in MAIN_CORPUS]
        await ctx.store.set("results", results)
        ctx.write_event_to_stream(ProgressEvent(msg=f"[merge] {len(events)}개 결과 → 문서 {len(results)}개로 합침"))
        return CheckEvent()

    @step
    async def check(self, ctx: Context, ev: CheckEvent) -> ShortenEvent | ReportEvent:
        """조건 분기: 너무 긴 요약이 있고 아직 shorten 기회가 남은 문서가 있으면 shorten으로 간다."""
        results = await ctx.store.get("results")
        counts = await ctx.store.get("shorten_counts")
        targets = [
            r["name"] for r in results
            if len(r["summary"]) > MAX_SUMMARY_CHARS and counts[r["name"]] < MAX_SHORTEN_PER_DOC
        ]
        lengths = ", ".join(f"{r['name']}={len(r['summary'])}자" for r in results)
        ctx.write_event_to_stream(ProgressEvent(msg=f"[check] {lengths} → shorten 대상: {targets or '없음'}"))
        if targets:
            return ShortenEvent(names=targets)
        return ReportEvent()

    @step
    async def shorten(self, ctx: Context, ev: ShortenEvent) -> CheckEvent:
        """대상 문서의 요약만 다시 줄이고 check로 되돌아간다(루프)."""
        results = await ctx.store.get("results")
        counts = await ctx.store.get("shorten_counts")
        for r in results:
            if r["name"] in ev.names:
                r["summary"] = await self.ask(ctx, SHORTEN_PROMPT.format(summary=r["summary"]))
                counts[r["name"]] += 1
                ctx.write_event_to_stream(ProgressEvent(msg=f"[shorten] {r['name']} → {len(r['summary'])}자"))
        # get이 돌려준 값을 고쳤으므로 다시 set해야 상태에 반영된다.
        await ctx.store.set("results", results)
        await ctx.store.set("shorten_counts", counts)
        return CheckEvent()

    @step
    async def report(self, ctx: Context, ev: ReportEvent) -> StopEvent:
        """문서별 요약·키워드·shorten 횟수를 마크다운 표로 만든다."""
        results = await ctx.store.get("results")
        counts = await ctx.store.get("shorten_counts")

        def cell(s: str) -> str:
            # 표가 깨지지 않게 줄바꿈과 | 를 바꾼다.
            return s.replace("\n", " ").replace("|", "\\|")

        lines = ["| 문서 | 요약 | 키워드 | shorten 횟수 |", "| --- | --- | --- | --- |"]
        lines += [f"| {r['name']} | {cell(r['summary'])} | {cell(r['keywords'])} | {counts[r['name']]} |" for r in results]
        table = "\n".join(lines)
        ctx.write_event_to_stream(ProgressEvent(msg="[report] 표 생성 완료"))
        return StopEvent(result={"table": table, "llm_calls": await ctx.store.get("llm_calls"), "shorten_total": sum(counts.values())})


def print_steps(wf: Workflow) -> None:
    """시각화 패키지 없이 step 목록과 입력/출력 이벤트 타입을 print한다(LangGraph의 draw_mermaid에 해당).

    `_step_config`는 @step이 붙이는 내부 속성이다. 엣지만 보려면 공개 함수 `workflows.representation.get_workflow_representation`도 있지만 num_workers는 거기에 없다.
    """
    def names(types) -> str:
        return " | ".join(t.__name__ for t in types)  # 반환 타입의 None은 @step이 이미 빼 둔다

    for name, fn in get_steps_from_instance(wf).items():
        cfg = fn._step_config
        print(f"  {name:<10} 입력: {names(cfg.accepted_events):<28} 출력: {names(cfg.return_types):<32} num_workers={cfg.num_workers}")


async def run_all() -> None:
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,  # qwen3의 <think> 추론 출력 끔
        request_timeout=120.0,
    )
    Settings.llm = llm  # 기본값 OpenAI를 쓰지 않도록 전역에도 지정

    wf = DocReviewWorkflow(llm=llm, timeout=900, verbose=False)
    print("=== 1) 워크플로 구조 ===")
    print_steps(wf)

    print("\n=== 2) 실행 (진행 이벤트 스트리밍) ===")
    handler = wf.run()  # await 전에 handler를 받아 두면 실행 중 이벤트를 읽을 수 있다.
    async for ev in handler.stream_events():
        if isinstance(ev, ProgressEvent):
            print(ev.msg)
    result = await handler

    print("\n=== 3) 보고서 ===")
    print(result["table"])
    print(f"\nLLM 호출 수: {result['llm_calls']} (기대: 6 + shorten {result['shorten_total']} = {6 + result['shorten_total']})")


def main() -> None:
    # Workflow는 비동기(async)로만 실행된다.
    asyncio.run(run_all())


if __name__ == "__main__":
    main()
