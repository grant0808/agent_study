"""
[주제] Adaptive RAG(질문 분류 → 전략 선택) — LlamaIndex

학습 목표
- 질문을 먼저 분류해 전략을 고른다: 검색 없음 / 한 번 검색 / 여러 단계 검색.
- 단순한 질문에는 가벼운 경로를, 복잡한 질문에는 분해·종합을 써서 비용(LLM 호출 수·시간)과 품질의 균형을 본다.

핵심 개념
- TextNode: LlamaIndex의 검색 단위(청크). 본문 text + metadata + id.
- Workflow: 이벤트 기반 흐름. `@step` 메서드가 받는 이벤트 타입으로 연결된다.
  StartEvent로 시작해 StopEvent를 돌려주면 끝난다. 반환 타입을 `A | B | C`로 적으면
  "어느 이벤트를 내보내느냐"가 곧 조건부 분기다(LangGraph의 조건부 엣지에 해당).
- structured_predict: Pydantic 모델을 주면 LLM 출력을 그 모델로 받는다.
  Ollama 통합은 JSON 스키마를 Ollama `format`으로 넘겨 출력 형식을 강제한다.
- RouterQueryEngine(쓰지 않은 대안): 여러 QueryEngineTool의 "설명(description)"을 선택기(LLMSingleSelector 등)에
  보여 주고 하나를 고르게 한다. 선택 프롬프트가 "선택지 목록 + 질문" 형식으로 고정돼 명세의 ROUTER_PROMPT를
  글자 그대로 쓸 수 없고, 분류 이유(reason)·검색 없음 경로도 도구로 감싸야 한다. 그래서 Workflow로 직접 짠다.

실행: uv run python 04_rag/09_adaptive_rag/llamaindex/main.py   (실행 미검증)
대응 구현: ../langchain/main.py
"""
import asyncio
import os
import re
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.prompts import PromptTemplate
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow, step
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from pydantic import BaseModel

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]

SINGLE_K = 3  # single 전략 검색 개수
SUB_K = 2  # multi_step 하위 질문별 검색 개수
DECOMP_MAX = 3  # 하위 질문 최대 수

QUESTIONS = [
    "파이썬에서 리스트 길이는 어떻게 구하나요?",
    "MDM 앱은 휴대폰의 어떤 영역을 관리하나요?",
    "재택근무를 하는 신입 개발자가 첫 주에 챙겨야 할 계정 발급과 보안 수칙을 정리해 주세요.",
]

ROUTER_PROMPT = "다음 질문을 분류하라. 회사 문서와 무관한 일반 지식·인사말이면 no_retrieval, 회사 문서의 한 곳만 찾으면 되는 사실 질문이면 single, 여러 문서·조건을 모아 정리해야 하면 multi_step.\n\n질문: {question}"
DIRECT_PROMPT = "다음 질문에 한국어로 간단히 답하라.\n\n질문: {question}"
DECOMP_PROMPT = "다음 질문에 답하려면 무엇을 따로 찾아야 하는지 하위 질문 2~3개로 나눠라. 한 줄에 하나씩, 번호 없이 질문만 써라.\n\n질문: {question}"
SYNTH_PROMPT = "다음 하위 질문과 답변을 바탕으로 원래 질문에 한국어로 정리해 답하라.\n\n{sub_answers}\n\n원래 질문: {question}"
ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"


class Route(BaseModel):
    """라우터의 구조화 출력. Literal이 JSON 스키마의 enum이 돼 세 값 밖의 답을 막는다."""

    route: Literal["no_retrieval", "single", "multi_step"]
    reason: str


def title(text: str) -> None:
    print(f"\n{'=' * 60}\n{text}\n{'=' * 60}")


def load_chunks() -> list[TextNode]:
    """공통 청크 규칙으로 문단 단위 청크를 만든다(LangChain 구현과 글자 단위로 같아야 한다)."""
    nodes = []
    for path in MAIN_CORPUS:
        section, n = "", 0
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            para = para.strip()
            if not para:
                continue
            lines = para.split("\n")
            if lines[0].startswith("#"):
                section = lines[0].lstrip("# ")
                lines = lines[1:]
                if not lines:
                    continue
            text = "\n".join(lines).strip()
            if len(text) < 20:
                continue
            chunk_id = f"{path.stem}-{n:02d}"
            n += 1
            meta = {"id": chunk_id, "source": path.name, "section": section}
            # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다 → 모든 키를 빼서 본문만 임베딩한다.
            nodes.append(
                TextNode(
                    id_=chunk_id,
                    text=text,
                    metadata=meta,
                    excluded_embed_metadata_keys=list(meta),
                    excluded_llm_metadata_keys=list(meta),
                )
            )
    return nodes


def clean_lines(text: str, max_n: int) -> list[str]:
    """LLM 출력 줄 정리(두 구현 공통 규칙): strip → 빈 줄 제거 → 앞의 번호·기호 제거 → 최대 개수로 자르기."""
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^(\d+[.)]|[-*•])\s*", "", line.strip()).strip()
        if line:
            out.append(line)
    return out[:max_n]


def show(nodes: list[NodeWithScore], indent: str = "  ") -> None:
    for r in nodes:
        preview = r.node.get_content().replace("\n", " ")[:60]
        print(f"{indent}[{r.node.node_id}] cosine={r.score:.4f} | {preview}")


def build_context(nodes: list[NodeWithScore]) -> str:
    return "\n\n".join(f"[{r.node.node_id}] {r.node.get_content()}" for r in nodes)


# ---- Workflow 이벤트: 라우터가 셋 중 하나를 내보내면 그 이벤트를 받는 전략 step만 실행된다 ----
class NoRetrievalEvent(Event):
    question: str
    llm_calls: int  # 지금까지 쓴 LLM 호출 수(라우터 1회 포함)


class SingleEvent(Event):
    question: str
    llm_calls: int


class MultiStepEvent(Event):
    question: str
    llm_calls: int


class AdaptiveRAGWorkflow(Workflow):
    """route step → (NoRetrievalEvent | SingleEvent | MultiStepEvent) → 전략 step → StopEvent.

    LLM 호출 수는 공유 상태 대신 이벤트 필드로 넘겨 센다. 경로가 하나뿐이라 이벤트만 따라가면 된다.
    StopEvent.result에는 {"route", "reason", "strategy", "llm_calls", "answer", "sources"}를 담는다.
    """

    def __init__(self, llm: Ollama, index: VectorStoreIndex, **kwargs) -> None:
        super().__init__(**kwargs)
        self.llm = llm
        self.single_retriever: BaseRetriever = index.as_retriever(similarity_top_k=SINGLE_K)
        self.sub_retriever: BaseRetriever = index.as_retriever(similarity_top_k=SUB_K)
        self.last_reason = ""  # 라우터 이유(요약 출력용). 질문을 차례로 돌리므로 인스턴스 필드로 충분하다.
        self.last_route = ""

    @step
    async def route(self, ev: StartEvent) -> NoRetrievalEvent | SingleEvent | MultiStepEvent:
        question = ev.question
        decision = await self.llm.astructured_predict(Route, PromptTemplate(ROUTER_PROMPT), question=question)
        print(f"  [라우터] route={decision.route} | reason={decision.reason}")
        self.last_route, self.last_reason = decision.route, decision.reason
        event_cls = {"no_retrieval": NoRetrievalEvent, "single": SingleEvent, "multi_step": MultiStepEvent}[decision.route]
        return event_cls(question=question, llm_calls=1)

    def _stop(self, strategy: str, llm_calls: int, answer: str, sources: list[str]) -> StopEvent:
        return StopEvent(
            result={
                "route": self.last_route,
                "reason": self.last_reason,
                "strategy": strategy,
                "llm_calls": llm_calls,
                "answer": answer,
                "sources": sources,
            }
        )

    @step
    async def no_retrieval(self, ev: NoRetrievalEvent) -> StopEvent:
        # 검색 없이 LLM이 바로 답한다: 가장 싼 경로(LLM 1회 + 라우터 1회).
        print("  [no_retrieval] 검색 없이 바로 답변")
        resp = await self.llm.acomplete(DIRECT_PROMPT.format(question=ev.question))
        return self._stop("no_retrieval", ev.llm_calls + 1, resp.text.strip(), [])

    @step
    async def single(self, ev: SingleEvent) -> StopEvent:
        # 한 번 검색 → 문맥으로 한 번 답변.
        print(f"  [single] top {SINGLE_K} 검색")
        hits = await self.single_retriever.aretrieve(ev.question)
        show(hits, "    ")
        resp = await self.llm.acomplete(ANSWER_PROMPT.format(context=build_context(hits), question=ev.question))
        return self._stop("single", ev.llm_calls + 1, resp.text.strip(), [h.node.node_id for h in hits])

    @step
    async def multi_step(self, ev: MultiStepEvent) -> StopEvent:
        # 분해(1회) → 하위 질문마다 검색·하위 답변(N회) → 종합(1회): 가장 비싼 경로.
        calls = ev.llm_calls
        raw = (await self.llm.acomplete(DECOMP_PROMPT.format(question=ev.question))).text
        calls += 1
        subs = clean_lines(raw, DECOMP_MAX)
        print("  [multi_step] LLM이 만든 하위 질문:")
        for sq in subs:
            print(f"    - {sq}")

        sources: list[str] = []
        parts: list[str] = []
        for sq in subs:
            print(f"  하위 질문 '{sq}' top {SUB_K}:")
            hits = await self.sub_retriever.aretrieve(sq)
            show(hits, "    ")
            sub_ans = (await self.llm.acomplete(ANSWER_PROMPT.format(context=build_context(hits), question=sq))).text.strip()
            calls += 1
            print(f"    하위 답변: {sub_ans}")
            parts.append(f"하위 질문: {sq}\n답변: {sub_ans}")
            sources += [h.node.node_id for h in hits if h.node.node_id not in sources]

        resp = await self.llm.acomplete(SYNTH_PROMPT.format(sub_answers="\n\n".join(parts), question=ev.question))
        calls += 1
        return self._stop("multi_step", calls, resp.text.strip(), sources)


async def run() -> None:
    assert clean_lines("1. 가\n\n- 나\n 2) 다 \n라", 3) == ["가", "나", "다"]

    # thinking=False: qwen3의 <think> 추론을 끄고 답변만 받는다(구조화 출력 JSON도 깨끗해진다).
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        request_timeout=120.0,
        thinking=False,
    )
    Settings.llm = llm
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    nodes = load_chunks()
    print(f"청크 {len(nodes)}개")
    # VectorStoreIndex 기본 저장소(SimpleVectorStore, 인메모리) — 점수는 코사인 유사도.
    index = VectorStoreIndex(nodes)

    # timeout=None: multi_step은 LLM을 5회 안팎 부르므로 Workflow 기본 타임아웃(45초)을 넘길 수 있다.
    wf = AdaptiveRAGWorkflow(llm=llm, index=index, timeout=None)

    rows = []
    for i, q in enumerate(QUESTIONS, 1):
        title(f"질문 {i}: {q}")
        start = time.perf_counter()
        r = await wf.run(question=q)
        r["seconds"] = time.perf_counter() - start
        print(f"  전략={r['strategy']} | LLM 호출={r['llm_calls']}회 | 시간={r['seconds']:.1f}초")
        print(f"  근거 청크: {r['sources']}")
        print(f"  답변: {r['answer']}")
        rows.append((q, r))

    title("요약")
    print(f"{'#':<3}{'route':<14}{'LLM 호출':>8}{'시간(초)':>10}  근거 청크")
    for i, (_, r) in enumerate(rows, 1):
        print(f"{i:<3}{r['route']:<14}{r['llm_calls']:>8}{r['seconds']:>10.1f}  {r['sources']}")
    for i, (q, r) in enumerate(rows, 1):
        print(f"\n[{i}] {q}\n  route={r['route']} (이유: {r['reason']})\n  근거: {r['sources']}\n  답변: {r['answer']}")


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
