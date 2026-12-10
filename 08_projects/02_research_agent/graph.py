"""
[08_projects/02] 리서치 에이전트 — 상태·노드·그래프 (LangGraph)

학습 목표
- 앞 주제의 패턴 세 가지를 한 그래프로 합친다.
  1) 계획(06_agent/06_plan_and_execute): 주제를 하위 질문 2~4개로 나눈다.
  2) 검색·요약(04_rag): 하위 질문마다 웹 + 사내 문서를 찾아 출처 번호를 달아 요약한다.
  3) 자기 점검(04_rag/07_self_rag): 쓴 보고서를 LLM이 다시 읽고 빠진 점이 있으면 1회 고쳐 쓴다.
- 출처를 전역 번호 [n]으로 모아, 하위 질문 요약 → 보고서 본문까지 같은 번호로 인용이 이어지게 한다.
- 보고서 끝 "## 출처" 목록은 LLM이 아니라 코드가 붙인다. 모델이 쓴 출처·참고 절은 잘라 내고, 본문의 [n]을 모아 유효한 번호만 정렬해 적는다.

핵심 개념
- StateGraph: 노드(state를 받아 바뀐 키만 dict로 돌려주는 함수)와 엣지로 흐름을 그리는 LangGraph 그래프.
- add_conditional_edges: review 결과(ok, revised)를 보고 revise로 갈지 END로 갈지 고른다.
- llm.with_structured_output(Model): 계획·요약·검토 결과를 Pydantic 모델로 받는다.

흐름: START → plan → research → write → review ─(ok 아님 & 아직 안 고침)→ revise → review
                                                 └(그 외)→ END

실행: 단독 실행 파일이 아니다. main.py가 import한다.
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import re
from typing import TypedDict

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from tools import internal_search, web_search

MAX_SUB_QUESTIONS = 4

PLAN_PROMPT = (
    "너는 리서치 계획을 세우는 조사원이다. 다음 주제를 조사하기 위한 하위 질문을 2~4개 한국어로 써라. "
    "각 하위 질문은 검색 한 번으로 답을 찾을 수 있게 구체적으로 쓰고, 서로 겹치지 않게 하라.\n\n주제: {topic}"
)
SUMMARIZE_PROMPT = (
    "다음 검색 결과만 근거로 질문에 대한 답을 한국어 3~5문장으로 요약하라. "
    "각 문장 끝에 근거가 된 출처 번호를 [n] 형식으로 달아라. 출처에 없는 주장은 쓰지 마라. "
    "검색 결과로 답할 수 없는 부분은 \"자료에서 확인할 수 없음\"이라고 써라. "
    "used_sources에는 실제로 인용한 출처 번호만 넣어라.\n\n질문: {question}\n\n검색 결과:\n{results}"
)
WRITE_PROMPT = (
    "다음 조사 결과만 근거로 주제에 대한 한국어 마크다운 보고서를 써라.\n"
    "형식: 1) `# 제목` 2) `## 요약` 3줄 3) 하위 질문마다 `## 절` 하나 4) `## 결론`\n"
    "규칙: 본문의 모든 사실 주장에 [n] 형식으로 출처 번호를 달아라. 출처 없는 주장은 쓰지 마라. "
    "조사 결과로 알 수 없는 내용은 \"확인되지 않음\"이라고 써라. "
    "출처 목록은 쓰지 마라(프로그램이 붙인다).\n\n"
    "주제: {topic}\n\n조사 결과:\n{findings}\n\n출처:\n{sources}"
)
REVIEW_PROMPT = (
    "너는 보고서 검토자다. 다음 보고서가 주제와 하위 질문에 모두 답하는지, 모든 사실 주장에 [n] 출처가 달렸는지, "
    "형식(제목, 요약 3줄, 하위 질문별 절, 결론, 출처 목록)을 지켰는지 확인하라. "
    "문제가 없으면 ok를 true로, 있으면 false로 하고 missing에 고칠 점을 한국어로 짧게 적어라.\n\n"
    "주제: {topic}\n\n하위 질문:\n{sub_questions}\n\n보고서:\n{report}"
)


# 구조화 출력 스키마. 필드 설명도 JSON 스키마에 실려 모델에게 전달된다.
class ResearchPlan(BaseModel):
    sub_questions: list[str] = Field(description="주제를 조사하기 위한 하위 질문 2~4개")


class Summary(BaseModel):
    summary: str = Field(description="질문에 대한 3~5문장 요약, 문장마다 [n] 출처 표기")
    used_sources: list[int] = Field(description="요약에서 인용한 출처 번호 목록")


class Review(BaseModel):
    ok: bool = Field(description="보고서가 요구 사항을 모두 지켰으면 true")
    missing: list[str] = Field(description="ok가 false일 때 고칠 점 목록")


class ResearchState(TypedDict):
    """그래프 state. 노드는 바뀐 키만 dict로 돌려주고 LangGraph가 덮어쓴다."""

    topic: str
    sub_questions: list[str]
    # 전역 출처 목록. 번호 n = 목록 위치 + 1. {"kind": "웹"|"사내", "ref": URL 또는 청크 id, "title", "text"}
    sources: list[dict]
    # 하위 질문별 결과. {"question", "summary", "used": [n...], "web_error": str | None}
    findings: list[dict]
    report: str
    missing: list[str]
    revised: bool


def format_sources(sources: list[dict], numbers: list[int] | None = None) -> str:
    """출처를 "[n] (kind) ref — title" 줄로 만든다. numbers를 주면 그 번호만."""
    numbers = range(1, len(sources) + 1) if numbers is None else numbers
    return "\n".join(f"[{n}] ({sources[n - 1]['kind']}) {sources[n - 1]['ref']} — {sources[n - 1]['title']}" for n in numbers)


def format_findings(findings: list[dict]) -> str:
    blocks = []
    for f in findings:
        block = f"### {f['question']}\n{f['summary']}\n사용 출처: {', '.join(f'[{n}]' for n in f['used']) or '없음'}"
        if f["web_error"]:
            block += f"\n({f['web_error']} — 사내 문서만 사용)"
        blocks.append(block)
    return "\n\n".join(blocks)


def build_graph(llm: ChatOllama, store: InMemoryVectorStore):
    """plan·research·write·review·revise 노드를 잇고 compile한다. llm·store는 클로저로 쓴다."""
    planner = llm.with_structured_output(ResearchPlan)
    summarizer = llm.with_structured_output(Summary)
    reviewer = llm.with_structured_output(Review)

    def plan(state: ResearchState) -> dict:
        subs = planner.invoke(PLAN_PROMPT.format(topic=state["topic"])).sub_questions[:MAX_SUB_QUESTIONS]
        # 명세 해석: 모델이 하위 질문을 하나도 못 만들면 주제 자체를 하위 질문 하나로 쓴다.
        return {"sub_questions": subs or [state["topic"]]}

    def research(state: ResearchState) -> dict:
        # 하위 질문을 순서대로 처리한다(Send로 병렬화하지 않음). 전역 출처 번호가 실행마다 같게 매겨지도록.
        sources: list[dict] = []
        index: dict[str, int] = {}  # ref → 번호. 같은 URL·청크가 여러 하위 질문에서 나오면 번호를 재사용한다.
        findings = []

        def add_source(kind: str, ref: str, title: str, text: str) -> int:
            if ref not in index:
                sources.append({"kind": kind, "ref": ref, "title": title, "text": text})
                index[ref] = len(sources)
            return index[ref]

        for q in state["sub_questions"]:
            print(f"  [research] 하위 질문: {q}")
            hits, web_error = web_search(q)
            if web_error:
                print(f"    {web_error}")
            local = []  # 이번 하위 질문에 쓸 (번호, 출처) 목록
            for h in hits:
                if not h.get("href"):  # 빈 href는 ref ""로 서로 합쳐지므로 건너뛴다
                    continue
                n = add_source("웹", h.get("href", ""), h.get("title", ""), h.get("body", ""))
                local.append(n)
                print(f"    [{n}] 웹  {h.get('href', '')}")
            for doc, score in internal_search(store, q):
                meta = doc.metadata
                n = add_source("사내", meta["id"], f"{meta['source']} / {meta['section']}", doc.page_content)
                local.append(n)
                print(f"    [{n}] 사내 {meta['id']} score={score:.4f}")

            results = "\n\n".join(
                f"[{n}] ({sources[n - 1]['kind']}) {sources[n - 1]['title']}\n{sources[n - 1]['text']}" for n in local
            )
            s: Summary = summarizer.invoke(SUMMARIZE_PROMPT.format(question=q, results=results))
            used = [n for n in s.used_sources if n in local]  # 이번에 보여 준 번호가 아닌 것은 버린다
            print(f"    요약: {s.summary}\n    사용 출처: {used}")
            findings.append({"question": q, "summary": s.summary, "used": used, "web_error": web_error})
        return {"sources": sources, "findings": findings}

    def write_report(state: ResearchState, missing: list[str]) -> str:
        prompt = WRITE_PROMPT.format(
            topic=state["topic"], findings=format_findings(state["findings"]), sources=format_sources(state["sources"])
        )
        if missing:
            prompt += "\n\n이전 보고서에서 검토자가 지적한 보완할 점(반드시 반영하라):\n" + "\n".join(f"- {m}" for m in missing)
        # 출처 목록은 코드가 붙인다. 8B 모델은 URL을 베끼다 자르거나 번호와 섞을 수 있기 때문이다.
        body = re.split(r"\n(?:#{1,6}\s*|\*\*)(?:출처|참고)", llm.invoke(prompt).content.strip())[0].rstrip()
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", body) if 1 <= int(n) <= len(state["sources"])})
        listing = format_sources(state["sources"], cited) or "(인용된 출처 없음)"
        return f"{body}\n\n## 출처\n{listing}"

    def write(state: ResearchState) -> dict:
        return {"report": write_report(state, [])}

    def review(state: ResearchState) -> dict:
        sub_qs = "\n".join(f"- {q}" for q in state["sub_questions"])
        r: Review = reviewer.invoke(REVIEW_PROMPT.format(topic=state["topic"], sub_questions=sub_qs, report=state["report"]))
        # ok인데 missing을 채우는 경우가 있어, ok면 missing을 비워 라우팅이 ok 하나만 보게 한다.
        return {"missing": [] if r.ok else (r.missing or ["(검토자가 이유 없이 불합격 판정)"])}

    def revise(state: ResearchState) -> dict:
        return {"report": write_report(state, state["missing"]), "revised": True}

    def after_review(state: ResearchState) -> str:
        return "revise" if state["missing"] and not state["revised"] else END

    graph = StateGraph(ResearchState)
    for fn in (plan, research, write, review, revise):
        graph.add_node(fn.__name__, fn)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "write")
    graph.add_edge("write", "review")
    graph.add_conditional_edges("review", after_review, ["revise", END])
    graph.add_edge("revise", "review")  # 고친 보고서도 다시 검토해 결과를 보여 준다(revised=True라 다음은 END).
    return graph.compile()
