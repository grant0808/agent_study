"""
[주제] 워크플로 그래프(문서 검토 파이프라인) — LangChain (LangGraph StateGraph)

학습 목표
- 에이전트처럼 LLM이 다음 행동을 고르는 것이 아니라, 개발자가 정한 흐름을 그래프로 짠다.
- 상태 전달, 병렬 분기(fan-out)와 합류(fan-in), 조건 분기, 되돌아가는 루프, 실행 중 스트리밍을 본다.

핵심 개념
- StateGraph: 노드(함수)와 엣지로 된 LangGraph 그래프. 노드는 상태(TypedDict)를 읽고 바꿀 필드만 dict로 돌려준다.
- reducer: `Annotated[list, operator.add]` 필드는 덮어쓰지 않고 이어 붙인다. 병렬 노드 6개가
  같은 필드(results)에 동시에 써도 결과가 사라지지 않는 이유다.
- Send: 조건부 엣지 함수가 `Send(노드, 입력)` 목록을 돌려주면 그 수만큼 노드가 병렬로 실행된다(fan-out).
  Send로 실행된 노드는 전체 상태가 아니라 Send에 담은 입력만 받는다.
- fan-in: 병렬 노드들이 같은 다음 노드(merge)로 엣지를 가지면, 그 슈퍼스텝(super-step: 동시에 도는 노드 묶음)이
  모두 끝난 뒤 merge가 한 번만 실행된다.
- stream_mode="updates": 노드 하나가 끝날 때마다 {노드 이름: 돌려준 dict}를 내보낸다.

그래프
  START → load ─Send×6→ summarize(문서 3) / keywords(문서 3) → merge → check
  check ─200자 초과 & shorten 0회 문서 있음→ shorten → check (루프)
        └그 외→ report → END

실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/04_workflow_graph/langchain/main.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 실행하지 않음)
"""
import operator
import os
import threading
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 이 주제는 임베딩을 쓰지 않는다(템플릿 통일용).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
MAX_SUMMARY_CHARS = 200
MAX_SHORTEN_PER_DOC = 1  # 문서마다 shorten 최대 횟수. 넘어도 1회 뒤엔 통과시켜 무한 루프를 막는다.

# 두 구현이 글자 단위로 같아야 하는 프롬프트들.
SUMMARY_PROMPT = "다음 문서를 한국어 두 문장으로 요약하라.\n\n{doc}"
KEYWORD_PROMPT = "다음 문서의 핵심 키워드 5개를 쉼표로 구분해 한 줄로만 써라.\n\n{doc}"
SHORTEN_PROMPT = "다음 요약을 120자 이내의 한 문장으로 줄여라.\n\n{summary}"


class DocTask(TypedDict):
    """Send로 병렬 노드 하나에 넘기는 입력. 전체 상태가 아니라 문서 하나만 담는다."""

    name: str
    text: str


class ReviewState(TypedDict):
    """그래프 전체가 공유하는 상태.

    - docs: load가 채우는 [{name, text}]
    - results: 병렬 노드 6개가 {name, kind, text}를 하나씩 보탠다(reducer로 이어 붙임).
    - reports: merge가 만드는 문서별 {name, summary, keywords, shorten_count}. shorten이 통째로 덮어쓴다.
    - to_shorten: check가 고른 "이번에 줄일 문서 이름" 목록. 조건부 엣지가 이 값을 보고 분기한다.
    - table: report가 만든 마크다운 표
    """

    docs: list[dict]
    results: Annotated[list[dict], operator.add]
    reports: list[dict]
    to_shorten: list[str]
    table: str


def preview(text: str, n: int = 60) -> str:
    """앞 n자를 한 줄로 보여 준다."""
    return str(text)[:n].replace("\n", "⏎")


def md_cell(text: str) -> str:
    """마크다운 표 칸 안에서 표를 깨뜨리는 줄바꿈과 `|`를 바꾼다."""
    return text.replace("\n", " ").replace("|", "\\|")


def build_graph(llm: ChatOllama):
    """문서 검토 그래프를 만들어 compile한다. 노드는 llm과 호출 카운터를 클로저로 쓴다."""
    # Send로 띄운 노드들은 스레드에서 동시에 돌므로 카운터를 lock으로 보호한다.
    calls = {"n": 0}
    lock = threading.Lock()

    def ask(prompt: str) -> str:
        with lock:
            calls["n"] += 1
        return llm.invoke(prompt).content.strip()

    # ---- 노드 ----
    def load(state: ReviewState) -> dict:
        docs = [{"name": p.name, "text": p.read_text(encoding="utf-8")} for p in MAIN_CORPUS]
        return {"docs": docs}

    def fan_out(state: ReviewState) -> list[Send]:
        """조건부 엣지 함수. 노드 이름 대신 Send 목록을 돌려주면 문서 3개 × 작업 2개 = 6개가 병렬로 돈다."""
        return [Send(node, DocTask(name=d["name"], text=d["text"])) for d in state["docs"] for node in ("summarize", "keywords")]

    def summarize(task: DocTask) -> dict:
        return {"results": [{"name": task["name"], "kind": "summary", "text": ask(SUMMARY_PROMPT.format(doc=task["text"]))}]}

    def keywords(task: DocTask) -> dict:
        return {"results": [{"name": task["name"], "kind": "keywords", "text": ask(KEYWORD_PROMPT.format(doc=task["text"]))}]}

    def merge(state: ReviewState) -> dict:
        # 병렬 결과는 끝난 순서대로 쌓이므로, 문서 순서(load 순서)에 맞춰 이름으로 다시 묶는다.
        by_key = {(r["name"], r["kind"]): r["text"] for r in state["results"]}
        reports = [
            {
                "name": d["name"],
                "summary": by_key[(d["name"], "summary")],
                "keywords": by_key[(d["name"], "keywords")],
                "shorten_count": 0,
            }
            for d in state["docs"]
        ]
        return {"reports": reports}

    def check(state: ReviewState) -> dict:
        to_shorten = [
            r["name"]
            for r in state["reports"]
            if len(r["summary"]) > MAX_SUMMARY_CHARS and r["shorten_count"] < MAX_SHORTEN_PER_DOC
        ]
        for r in state["reports"]:
            print(f"  [check] {r['name']}: 요약 {len(r['summary'])}자, shorten {r['shorten_count']}회")
        return {"to_shorten": to_shorten}

    def shorten(state: ReviewState) -> dict:
        # 상태의 dict를 직접 고치지 않고 새 목록을 만들어 돌려준다(노드는 "바뀐 값"만 반환하는 것이 규칙).
        reports = []
        for r in state["reports"]:
            if r["name"] in state["to_shorten"]:
                r = {**r, "summary": ask(SHORTEN_PROMPT.format(summary=r["summary"])), "shorten_count": r["shorten_count"] + 1}
            reports.append(r)
        return {"reports": reports}

    def report(state: ReviewState) -> dict:
        lines = ["| 문서 | 요약 | 키워드 | shorten 횟수 |", "| --- | --- | --- | --- |"]
        for r in state["reports"]:
            lines.append(f"| {r['name']} | {md_cell(r['summary'])} | {md_cell(r['keywords'])} | {r['shorten_count']} |")
        table = "\n".join(lines)
        print(table)
        return {"table": table}

    def route_after_check(state: ReviewState) -> str:
        """조건 분기: 줄일 문서가 있으면 shorten(→ check로 되돌아옴), 없으면 report."""
        return "shorten" if state["to_shorten"] else "report"

    # ---- 그래프 조립 ----
    graph = StateGraph(ReviewState)
    for fn in (load, summarize, keywords, merge, check, shorten, report):
        graph.add_node(fn.__name__, fn)  # 노드 이름 = 함수 이름(LlamaIndex step 이름과 맞춤)

    graph.add_edge(START, "load")
    # path_map(세 번째 인자)은 Send가 갈 수 있는 노드 목록. 그래프 그림에 엣지로 나타난다.
    graph.add_conditional_edges("load", fan_out, ["summarize", "keywords"])
    # fan-in: 두 종류 병렬 노드 모두 merge로 간다. 같은 슈퍼스텝이 다 끝난 뒤 merge는 한 번만 실행된다.
    graph.add_edge("summarize", "merge")
    graph.add_edge("keywords", "merge")
    graph.add_edge("merge", "check")
    graph.add_conditional_edges("check", route_after_check, ["shorten", "report"])
    graph.add_edge("shorten", "check")  # 루프: 줄인 뒤 다시 검사
    graph.add_edge("report", END)
    return graph.compile(), calls


def main() -> None:
    # reasoning=False: qwen3의 thinking 출력을 끈다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    app, calls = build_graph(llm)

    print("=== 1) 그래프 구조 (Mermaid) ===")
    # draw_mermaid()는 문자열만 만든다(draw_mermaid_png와 달리 네트워크를 쓰지 않음).
    print(app.get_graph().draw_mermaid())

    print("=== 2) 실행: 노드가 끝날 때마다 updates 출력 ===")
    init: ReviewState = {"docs": [], "results": [], "reports": [], "to_shorten": [], "table": ""}
    final_reports: list[dict] = []
    for update in app.stream(init, stream_mode="updates"):
        # update = {노드 이름: 그 노드가 돌려준 dict}. Send 노드는 병렬 작업마다 따로 나온다.
        for node, out in update.items():
            if node == "load":
                print(f"[load] 문서 {len(out['docs'])}개: {', '.join(d['name'] for d in out['docs'])}")
            elif node in ("summarize", "keywords"):
                r = out["results"][0]
                print(f"[{node}] {r['name']} | {preview(r['text'])}")
            elif node in ("merge", "shorten"):
                final_reports = out["reports"]
                for r in out["reports"]:
                    print(f"[{node}] {r['name']} | 요약 {len(r['summary'])}자 | shorten {r['shorten_count']}회")
            elif node == "check":
                print(f"[check] 줄일 문서: {out['to_shorten'] or '없음'}")
            elif node == "report":
                print("[report] 표 출력 완료")

    shorten_total = sum(r["shorten_count"] for r in final_reports)
    print(f"\nLLM 호출 수: {calls['n']} (기대: 6 + shorten {shorten_total} = {6 + shorten_total})")


if __name__ == "__main__":
    main()
