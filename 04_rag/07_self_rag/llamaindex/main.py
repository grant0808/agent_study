"""
[주제] Self-RAG (자기 판정 RAG) — LlamaIndex

학습 목표
- LLM이 스스로 ① 검색이 필요한지 ② 검색된 문서가 관련 있는지 ③ 답변이 문서에 근거하는지
  ④ 질문에 답했는지 판정하고, 판정 결과에 따라 흐름이 갈라지게 만든다.
- 판정·분기 경로를 trace로 쌓아 마지막에 print해 "LLM이 어디서 어떻게 갈랐는지"를 본다.

핵심 개념
- Workflow(llama_index.core.workflow): 이벤트 기반 상태 기계. `@step` 메서드가 특정 Event를 받아
  다음 Event를 돌려준다. 어떤 Event를 돌려주느냐가 곧 분기다(LangGraph의 조건부 엣지에 해당).
  반환 타입 힌트(`-> A | B`)로 가능한 경로를 선언하고, Workflow는 실행 전에 이를 검사한다.
- Context(ctx.store): 스텝 사이에 공유하는 상태 저장소. LangGraph의 TypedDict 상태 대신
  question, documents, answer, rewrites, retries, trace를 키로 넣고 꺼낸다.
- 구조화 출력: `llm.astructured_predict(Grade, prompt, ...)`가 Pydantic 객체를 돌려준다.

흐름 (스텝 이름은 LangChain 구현의 노드 이름과 같다)
  decide_retrieval ─no→ generate(문서 없이) → 끝
        └yes→ retrieve → grade_documents ─0개→ rewrite → retrieve (재작성 최대 1회)
                                └1개 이상→ generate → check_grounded ─no→ generate (재시도 최대 1회)
                                                           └yes→ check_useful ─no→ rewrite (재작성 한도 공유)
                                                                      └yes→ 끝
  재작성 한도를 쓴 뒤 관련 문서가 0개면 빈 문맥으로 generate한다.
  check_grounded·check_useful에서 한도를 넘으면 현재 답변 뒤에 " (검증 실패)"를 붙여 끝낸다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/07_self_rag/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from llama_index.core import PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from pydantic import BaseModel, Field

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
TOP_K = 4
MAX_REWRITES = 1  # 질문 재작성 총 한도 (grade_documents·check_useful이 함께 쓴다)
MAX_RETRIES = 1  # check_grounded 실패 시 generate 재시도 한도

QUESTIONS = [
    "안녕하세요, 당신은 누구인가요?",  # 검색 불필요
    "보안 사고는 발견하고 몇 시간 안에 신고해야 하나요?",
    "VPN은 몇 분 동안 안 쓰면 자동으로 끊기나요?",  # 문서는 "업무 시간이 끝나고 2시간" → 근거 판정이 중요
]

# 판정·재작성·답변 프롬프트. 두 구현이 글자 단위로 같다.
RETRIEVE_PROMPT = "다음 질문에 답하려면 회사 내부 문서(보안 규정, 인사 규정)를 찾아봐야 하는가? 인사말이나 일반 상식이면 no.\n\n질문: {question}"
RELEVANCE_PROMPT = "다음 문서가 질문에 답하는 데 도움이 되는 정보를 담고 있는가?\n\n질문: {question}\n\n문서: {document}"
GROUNDED_PROMPT = "다음 답변의 모든 사실이 문서에 나와 있는가? 문서에 없는 내용이 하나라도 있으면 no.\n\n문서:\n{context}\n\n답변: {answer}"
USEFUL_PROMPT = "다음 답변이 질문에 실제로 답하고 있는가?\n\n질문: {question}\n\n답변: {answer}"
REWRITE_PROMPT = "다음 질문을 사내 문서 검색에 더 잘 맞게 한 문장으로 다시 써라. 질문만 출력하라.\n\n질문: {question}"
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context}\n\n질문: {question}"
)


class Grade(BaseModel):
    """네 가지 판정이 모두 쓰는 구조화 출력. 자유 텍스트 대신 yes/no로 받아야 분기 조건이 된다."""

    decision: Literal["yes", "no"] = Field(description="판정 결과: yes 또는 no")
    reason: str = Field(description="판정 이유 한 문장")


# ---------------------------------------------------------------- 1) 적재·청크 (01_vector_rag와 같음)
def split_paragraphs(path: Path) -> list[tuple[str, str]]:
    """명세의 청크 규칙으로 (section, 본문) 목록을 만든다. LangChain 구현과 같은 청크를 만들기 위한 순수 파이썬."""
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
            if not para:  # 제목만 있는 문단은 청크가 아니다
                continue
        if len(para) < 20:
            continue
        chunks.append((section, para))
    return chunks


def build_nodes() -> list[TextNode]:
    """파일별 청크 → TextNode. id는 f"{stem}-{순번:02d}"."""
    nodes = []
    for path in MAIN_CORPUS:
        for i, (section, text) in enumerate(split_paragraphs(path)):
            chunk_id = f"{path.stem}-{i:02d}"
            nodes.append(
                TextNode(
                    id_=chunk_id,
                    text=text,
                    metadata={"id": chunk_id, "source": path.name, "section": section},
                    # 임베딩·LLM 입력에 metadata를 붙이지 않는다(본문만). 문맥 문자열은 아래 format_context가 직접 만든다.
                    excluded_embed_metadata_keys=["id", "source", "section"],
                    excluded_llm_metadata_keys=["id", "source", "section"],
                )
            )
    return nodes


def format_context(docs: list[NodeWithScore]) -> str:
    """명세 형식: 청크마다 "[{id}] {text}"를 빈 줄로 잇는다. QueryEngine을 쓰지 않으므로 직접 조립한다."""
    return "\n\n".join(f"[{d.node.id_}] {d.node.text}" for d in docs)


# ---------------------------------------------------------------- 2) 이벤트 = 스텝 사이의 화살표
# 사용자 정의 Event는 "다음에 어느 스텝으로 갈지"를 나타낸다. 필드는 그 화살표에 실어 보낼 값이다.
class RetrieveEvent(Event):
    """retrieve로 간다(처음 검색 또는 재작성 후 재검색)."""


class GradeEvent(Event):
    """grade_documents로 간다. 검색된 후보를 실어 보낸다."""

    candidates: list[NodeWithScore]


class RewriteEvent(Event):
    """rewrite로 간다. 왜 재작성하는지(어느 판정에서 왔는지)를 남긴다."""

    cause: str


class GenerateEvent(Event):
    """generate로 간다. use_docs=False면 decide_retrieval이 검색 불필요로 판정한 경우다."""

    use_docs: bool = True


class GroundedEvent(Event):
    """check_grounded로 간다."""


class UsefulEvent(Event):
    """check_useful로 간다."""


# ---------------------------------------------------------------- 3) 워크플로 (상태 기계)
class SelfRAGWorkflow(Workflow):
    def __init__(self, retriever, llm, **kwargs):
        super().__init__(**kwargs)
        self.retriever = retriever
        self.llm = llm

    async def judge(self, ctx: Context, node: str, template: str, **kwargs) -> str:
        """구조화 출력으로 yes/no 판정을 받고, print와 trace에 남긴다."""
        grade = await self.llm.astructured_predict(Grade, PromptTemplate(template), **kwargs)
        print(f"  [{node}] 판정={grade.decision} | 이유: {grade.reason}")
        await self.add_trace(ctx, f"{node}:{grade.decision}")
        return grade.decision

    async def add_trace(self, ctx: Context, item: str) -> None:
        trace = await ctx.store.get("trace")
        await ctx.store.set("trace", trace + [item])

    async def fail(self, ctx: Context, why: str) -> StopEvent:
        """한도 초과: 현재 답변 뒤에 " (검증 실패)"를 붙여 끝낸다. 항상 generate 뒤에만 불리므로 답변이 있다."""
        print(f"  [한도 초과] {why} → 종료")
        await self.add_trace(ctx, "fail")
        await ctx.store.set("answer", await ctx.store.get("answer") + " (검증 실패)")
        return await self.finish(ctx)

    async def finish(self, ctx: Context) -> StopEvent:
        docs = await ctx.store.get("documents")
        return StopEvent(
            result={
                "answer": await ctx.store.get("answer"),
                # None = 검색 안 함(직접 답변), [] = 검색했지만 관련 문서 0개
                "ids": None if docs is None else [d.node.id_ for d in docs],
                "trace": await ctx.store.get("trace"),
            }
        )

    @step
    async def decide_retrieval(self, ctx: Context, ev: StartEvent) -> RetrieveEvent | GenerateEvent:
        """① 검색이 필요한가? StartEvent는 run(question=...)의 인자를 속성으로 가진다."""
        # LangGraph 상태(TypedDict)와 같은 키로 초기화한다.
        for key, value in {"question": ev.question, "documents": None, "answer": "", "rewrites": 0, "retries": 0, "trace": []}.items():
            await ctx.store.set(key, value)
        print("[decide_retrieval]")
        if await self.judge(ctx, "decide_retrieval", RETRIEVE_PROMPT, question=ev.question) == "yes":
            return RetrieveEvent()
        return GenerateEvent(use_docs=False)

    @step
    async def retrieve(self, ctx: Context, ev: RetrieveEvent) -> GradeEvent:
        question = await ctx.store.get("question")
        print(f"[retrieve] 질의: {question}")
        await self.add_trace(ctx, "retrieve")
        candidates = await self.retriever.aretrieve(question)
        for d in candidates:
            print(f"  - [{d.node.id_}] score={d.score:.4f} (코사인 유사도) | {d.node.text[:60]!r}")
        return GradeEvent(candidates=candidates)

    @step
    async def grade_documents(self, ctx: Context, ev: GradeEvent) -> GenerateEvent | RewriteEvent:
        """② 문서마다 관련성을 판정해 yes인 것만 남긴다. LlamaIndex에 이런 판정 후처리기가 없어 직접 만든다."""
        question = await ctx.store.get("question")
        print("[grade_documents]")
        kept = []
        for d in ev.candidates:
            print(f"  문서 [{d.node.id_}]")
            if await self.judge(ctx, f"grade_documents[{d.node.id_}]", RELEVANCE_PROMPT, question=question, document=d.node.text) == "yes":
                kept.append(d)
        await ctx.store.set("documents", kept)
        print(f"  남은 문서: {[d.node.id_ for d in kept]}")
        if not kept and await ctx.store.get("rewrites") < MAX_REWRITES:
            return RewriteEvent(cause="관련 문서 0개")
        # 재작성 한도를 이미 썼으면 관련 문서 0개여도 빈 문맥으로 generate한다("문서에서 찾을 수 없습니다" 기대).
        return GenerateEvent()

    @step
    async def rewrite(self, ctx: Context, ev: RewriteEvent) -> RetrieveEvent:
        question = await ctx.store.get("question")
        new_q = (await self.llm.apredict(PromptTemplate(REWRITE_PROMPT), question=question)).strip()
        await ctx.store.set("rewrites", await ctx.store.get("rewrites") + 1)
        # 재작성한 질문이 이후 검색·판정·생성의 question이 된다(원래 질문은 main이 따로 갖고 있다).
        await ctx.store.set("question", new_q)
        print(f"[rewrite] 이유: {ev.cause} | 새 질문: {new_q}")
        await self.add_trace(ctx, "rewrite")
        return RetrieveEvent()

    @step
    async def generate(self, ctx: Context, ev: GenerateEvent) -> GroundedEvent | StopEvent:
        question = await ctx.store.get("question")
        await self.add_trace(ctx, "generate")
        if not ev.use_docs:
            # 검색 불필요: 프롬프트 없이 질문 그대로 LLM에 묻고 끝낸다(명세에 직접 답변 프롬프트가 없음).
            answer = (await self.llm.acomplete(question)).text.strip()
            print(f"[generate] (문서 없이) 답변: {answer}")
            await ctx.store.set("answer", answer)
            return await self.finish(ctx)
        context = format_context(await ctx.store.get("documents"))
        answer = (await self.llm.apredict(PromptTemplate(ANSWER_PROMPT), context=context, question=question)).strip()
        print(f"[generate] 답변: {answer}")
        await ctx.store.set("answer", answer)
        return GroundedEvent()

    @step
    async def check_grounded(self, ctx: Context, ev: GroundedEvent) -> UsefulEvent | GenerateEvent | StopEvent:
        """③ 답변의 모든 사실이 문서에 있는가? (환각 검사)"""
        print("[check_grounded]")
        context = format_context(await ctx.store.get("documents"))
        if await self.judge(ctx, "check_grounded", GROUNDED_PROMPT, context=context, answer=await ctx.store.get("answer")) == "yes":
            return UsefulEvent()
        retries = await ctx.store.get("retries")
        if retries < MAX_RETRIES:
            # temperature=0이라 같은 입력이면 같은 답이 나오기 쉽다. 재시도가 효과 없는 경우도 trace로 확인한다.
            await ctx.store.set("retries", retries + 1)
            return GenerateEvent()
        return await self.fail(ctx, "근거 없는 답변, 재시도 한도 초과")

    @step
    async def check_useful(self, ctx: Context, ev: UsefulEvent) -> RewriteEvent | StopEvent:
        """④ 답변이 질문에 실제로 답하는가?"""
        print("[check_useful]")
        question = await ctx.store.get("question")
        if await self.judge(ctx, "check_useful", USEFUL_PROMPT, question=question, answer=await ctx.store.get("answer")) == "yes":
            return await self.finish(ctx)
        if await ctx.store.get("rewrites") < MAX_REWRITES:
            return RewriteEvent(cause="답변이 질문에 답하지 못함")
        return await self.fail(ctx, "질문에 답하지 못함, 재작성 한도 초과")


async def run_all() -> None:
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,  # qwen3의 <think> 추론 출력 끔
        request_timeout=120.0,
    )
    Settings.llm = llm  # 기본값 OpenAI를 쓰지 않도록 전역에도 지정
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    print("=== 1) 청크·인덱스 ===")
    nodes = build_nodes()
    index = VectorStoreIndex(nodes)  # 기본 SimpleVectorStore(메모리, 코사인 유사도)
    print(f"청크 수: {len(nodes)}")
    retriever = index.as_retriever(similarity_top_k=TOP_K)

    # timeout: 판정 LLM 호출이 질문당 10번 안팎이라 넉넉히 둔다. verbose=True면 스텝 진입이 추가로 출력된다.
    workflow = SelfRAGWorkflow(retriever=retriever, llm=llm, timeout=900, verbose=False)

    results = []
    for q in QUESTIONS:
        print(f"\n=== 2) Self-RAG: {q} ===")
        result = await workflow.run(question=q)
        print(f"경로: {' → '.join(result['trace'])}")
        results.append((q, result))

    print("\n=== 3) 질문별 답변과 근거 id ===")
    for q, r in results:
        print(f"Q: {q}\nA: {r['answer']}\n근거: {r['ids']}\n경로: {' → '.join(r['trace'])}\n")


def main() -> None:
    # Workflow는 비동기(async)로만 실행된다.
    asyncio.run(run_all())


if __name__ == "__main__":
    main()
