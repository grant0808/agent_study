"""
[주제] Corrective RAG(CRAG) — LlamaIndex

학습 목표
- 검색 결과를 LLM이 청크마다 평가(correct / ambiguous / incorrect)하고, 판정에 따라 흐름을 바꾼다.
  - CORRECT  : correct 청크만으로 답한다.
  - AMBIGUOUS: correct·ambiguous 청크 + 재작성 질문으로 외부 출처를 보강해 답한다.
  - INCORRECT: 내부 결과를 버리고, 재작성 질문으로 외부 출처만 검색해 답한다.
- 웹 검색 대신 로컬 HTML FAQ(benefits_faq.html)를 "외부 출처"로 쓴다(오프라인·무료).

핵심 개념
- Workflow: LlamaIndex의 이벤트 기반 흐름. `@step` 메서드가 특정 Event를 받아 다른 Event를 돌려주면
  그 Event를 받는 다음 스텝이 실행된다. 조건 분기는 "어떤 Event를 돌려주느냐"로 표현한다.
  LangGraph는 노드·엣지를 그래프에 명시적으로 등록하고(add_conditional_edges),
  Workflow는 스텝의 타입 힌트(입력 Event → 출력 Event)가 곧 엣지다.
- structured_predict: 프롬프트 + Pydantic 모델 → LLM 출력을 그 모델로 파싱해 돌려준다.
- CRAG의 판정·재작성·외부 검색은 LlamaIndex가 완성품으로 제공하지 않는다
  (llama-index-packs-corrective-rag 팩이 있지만 Tavily 웹 검색 전제이고 설치되어 있지 않다).
  그래서 스텝을 직접 구성했다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/08_crag/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import os
from pathlib import Path
from typing import Literal

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from llama_index.core import PromptTemplate, Settings, VectorStoreIndex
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
EXTERNAL_HTML = Path("data/parsing/benefits_faq.html")
TOP_K = 3  # 내부 검색
EXTERNAL_TOP_K = 2  # 외부 검색

QUESTIONS = [
    "MFA에 쓸 수 있는 인증 수단은 무엇인가요?",  # CORRECT 기대
    "자기계발비는 1년에 얼마까지 지원되나요?",  # INCORRECT → 외부 기대
    "개인 휴대폰으로 회사 메일을 보려면 회사가 내 사진도 볼 수 있나요?",  # CORRECT 또는 AMBIGUOUS
]

GRADE_PROMPT = (
    "질문에 대해 다음 문서를 평가하라. 질문의 답이 들어 있으면 correct, 관련은 있지만 답이 불충분하면 ambiguous, "
    "관련이 없으면 incorrect.\n\n질문: {question}\n\n문서: {document}"
)
REWRITE_PROMPT = "다음 질문을 회사 복리후생·인사 FAQ 검색에 맞는 한 문장으로 다시 써라. 질문만 출력하라.\n\n질문: {question}"
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context}\n\n질문: {question}"
)

ALL_META_KEYS = ["id", "source", "section"]


class Grade(BaseModel):
    """청크 하나에 대한 평가. 구조화 출력의 스키마."""

    score: Literal["correct", "ambiguous", "incorrect"]


# ---------------------------------------------------------------- 1) 내부 출처: 청크
def split_paragraphs(path: Path) -> list[tuple[str, str]]:
    """명세의 청크 규칙으로 (section, 본문) 목록을 만든다. LangChain 구현과 글자 단위로 같다."""
    chunks = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        first, _, rest = para.partition("\n")
        if first.startswith("#"):
            section = first.lstrip("#").strip()
            para = rest.strip()
            if not para:
                continue
        if len(para) < 20:
            continue
        chunks.append((section, para))
    return chunks


def make_node(node_id: str, text: str, metadata: dict) -> TextNode:
    # context는 "[id] text"로 직접 만들므로, 임베딩·LLM 입력 모두 본문만 쓰게 metadata를 전부 뺀다.
    return TextNode(
        id_=node_id,
        text=text,
        metadata=metadata,
        excluded_embed_metadata_keys=list(metadata),
        excluded_llm_metadata_keys=list(metadata),
    )


def build_internal_nodes() -> list[TextNode]:
    nodes = []
    for path in MAIN_CORPUS:
        for i, (section, text) in enumerate(split_paragraphs(path)):
            chunk_id = f"{path.stem}-{i:02d}"
            nodes.append(make_node(chunk_id, text, {"id": chunk_id, "source": path.name, "section": section}))
    return nodes


# ---------------------------------------------------------------- 2) 외부 출처: HTML FAQ
def build_external_nodes() -> list[TextNode]:
    """`<main>` 안의 `<h2>Q. ...</h2>`와 바로 다음 형제 요소(답: <p> 또는 <ul>)를 묶어 Q&A 노드로 만든다.

    nav·footer·script는 `<main>` 밖이라 자연히 빠진다. 텍스트는 "질문\\n답"이고,
    <ul>의 항목은 공백 하나로 이어 붙인다(get_text(" ", strip=True)).
    """
    soup = BeautifulSoup(EXTERNAL_HTML.read_text(encoding="utf-8"), "html.parser")
    nodes = []
    for h2 in soup.select("main > h2"):
        q = h2.get_text(strip=True)
        if not q.startswith("Q."):
            continue
        answer = h2.find_next_sibling()  # 바로 다음 요소가 답
        faq_id = f"faq-{len(nodes):02d}"
        text = f"{q}\n{answer.get_text(' ', strip=True)}"
        nodes.append(make_node(faq_id, text, {"id": faq_id, "source": EXTERNAL_HTML.name, "section": ""}))
    return nodes


def show(results: list[NodeWithScore]) -> None:
    for r in results:
        print(f"  - [{r.node.id_}] score={r.score:.4f} (코사인 유사도) | {r.node.get_content()[:60]!r}")


# ---------------------------------------------------------------- 3) Workflow 이벤트
# Event는 스텝 사이에 오가는 데이터 묶음이다. 필드를 선언하면 Pydantic 모델처럼 검증된다.
class RetrieveEvent(Event):
    question: str
    results: list[NodeWithScore]


class RewriteEvent(Event):
    question: str
    verdict: str  # "AMBIGUOUS" | "INCORRECT"
    kept: list[NodeWithScore]  # 답변에 남길 내부 청크(INCORRECT면 빈 목록)


class ExternalSearchEvent(Event):
    question: str
    rewritten: str
    verdict: str
    kept: list[NodeWithScore]


class GenerateEvent(Event):
    question: str
    verdict: str
    context_nodes: list[NodeWithScore]


class CragWorkflow(Workflow):
    """retrieve → grade → (CORRECT: generate | 그 외: rewrite → external_search → generate)."""

    def __init__(self, internal: VectorStoreIndex, external: VectorStoreIndex, llm: Ollama, **kwargs):
        super().__init__(**kwargs)
        self.internal = internal
        self.external = external
        self.llm = llm

    @step
    async def retrieve(self, ev: StartEvent) -> RetrieveEvent:
        print("[retrieve] 내부 벡터 검색 top", TOP_K)
        results = await self.internal.as_retriever(similarity_top_k=TOP_K).aretrieve(ev.question)
        show(results)
        return RetrieveEvent(question=ev.question, results=results)

    @step
    async def grade(self, ev: RetrieveEvent) -> GenerateEvent | RewriteEvent:
        # 반환 타입이 둘이므로 이 스텝이 곧 "조건부 엣지"다. LangGraph의 add_conditional_edges에 해당.
        print("[grade] 청크별 평가")
        scores = []
        for r in ev.results:
            g = await self.llm.astructured_predict(
                Grade, PromptTemplate(GRADE_PROMPT), question=ev.question, document=r.node.get_content()
            )
            scores.append(g.score)
            print(f"  - [{r.node.id_}] {g.score}")

        if "correct" in scores:
            kept = [r for r, s in zip(ev.results, scores) if s == "correct"]
            print(f"[grade] 판정: CORRECT → correct 청크 {[r.node.id_ for r in kept]}만 사용")
            return GenerateEvent(question=ev.question, verdict="CORRECT", context_nodes=kept)
        if all(s == "incorrect" for s in scores):
            print("[grade] 판정: INCORRECT → 내부 결과 버리고 외부 검색")
            return RewriteEvent(question=ev.question, verdict="INCORRECT", kept=[])
        kept = [r for r, s in zip(ev.results, scores) if s != "incorrect"]  # correct·ambiguous (여기선 correct가 없음)
        print(f"[grade] 판정: AMBIGUOUS → 내부 {[r.node.id_ for r in kept]} + 외부 보강")
        return RewriteEvent(question=ev.question, verdict="AMBIGUOUS", kept=kept)

    @step
    async def rewrite(self, ev: RewriteEvent) -> ExternalSearchEvent:
        rewritten = (await self.llm.apredict(PromptTemplate(REWRITE_PROMPT), question=ev.question)).strip()
        print(f"[rewrite] 재작성 질문: {rewritten}")
        return ExternalSearchEvent(question=ev.question, rewritten=rewritten, verdict=ev.verdict, kept=ev.kept)

    @step
    async def external_search(self, ev: ExternalSearchEvent) -> GenerateEvent:
        print(f"[external_search] 외부 출처(FAQ) 벡터 검색 top {EXTERNAL_TOP_K}")
        results = await self.external.as_retriever(similarity_top_k=EXTERNAL_TOP_K).aretrieve(ev.rewritten)
        show(results)
        # 답변 질문은 원래 질문을 쓴다. 재작성 질문은 외부 검색용이다.
        return GenerateEvent(question=ev.question, verdict=ev.verdict, context_nodes=ev.kept + results)

    @step
    async def generate(self, ev: GenerateEvent) -> StopEvent:
        context = "\n\n".join(f"[{r.node.id_}] {r.node.get_content()}" for r in ev.context_nodes)
        answer = (await self.llm.apredict(PromptTemplate(ANSWER_PROMPT), context=context, question=ev.question)).strip()
        ids = [r.node.id_ for r in ev.context_nodes]
        print(f"[generate] 근거 {ids}\n  답변: {answer}")
        return StopEvent(result={"verdict": ev.verdict, "answer": answer, "ids": ids})


async def main() -> None:
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,  # qwen3의 <think> 추론 출력 끔
        request_timeout=120.0,
    )
    Settings.llm = llm  # 지정하지 않으면 OpenAI 기본값을 찾다가 키 오류가 난다
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    print("=== 1) 내부 출처 청크 ===")
    internal_nodes = build_internal_nodes()
    print(f"청크 수: {len(internal_nodes)}")
    print("=== 2) 외부 출처 Q&A ===")
    external_nodes = build_external_nodes()
    for n in external_nodes:
        print(f"- [{n.id_}] {n.get_content()[:60]!r}")

    # 내부·외부를 별도 인덱스로 둔다. 같은 저장소에 섞으면 "외부 보강"이라는 단계가 보이지 않는다.
    internal = VectorStoreIndex(internal_nodes)
    external = VectorStoreIndex(external_nodes)
    # 기본 timeout(45초)은 청크 3개 평가 + 생성에 부족할 수 있어 넉넉히 준다.
    workflow = CragWorkflow(internal, external, llm, timeout=600)

    results = []
    for q in QUESTIONS:
        print(f"\n=== 질문: {q} ===")
        # StartEvent에 키워드 인자로 넣은 값은 ev.question처럼 속성으로 꺼낸다.
        out = await workflow.run(question=q)
        results.append((q, out))

    print("\n=== 질문별 판정·답변·근거 id ===")
    for q, out in results:
        print(f"Q: {q}\n판정: {out['verdict']}\nA: {out['answer']}\n근거: {out['ids']}\n")


if __name__ == "__main__":
    asyncio.run(main())
