"""
[주제] 질의 변환(Multi-query, HyDE, 질의 분해) — LlamaIndex

학습 목표
- 사용자 질문을 그대로 검색하지 않고 LLM으로 바꿔 검색하는 세 방법을 비교한다.
- 각 방법이 만든 질의와 검색된 청크가 원래 질문 검색(기준선)과 어떻게 다른지 본다.

핵심 개념
- TextNode: LlamaIndex의 검색 단위(청크). 본문 text + metadata + id.
- QueryBundle: 검색 요청 한 건. query_str(질문)과 별도로 custom_embedding_strs(실제로 임베딩할 문자열)를
  가질 수 있다. HyDE는 이 두 값을 다르게 쓰는 것이 핵심이다.
- QueryFusionRetriever: LLM으로 질의를 여러 개 만들고, 각 질의 검색 결과를 하나로 합치는 retriever.
- HyDEQueryTransform: 질문 → LLM이 지은 가상 답변 문단 → 그 문단을 임베딩 대상으로 바꾼 QueryBundle.
- 질의 분해: LlamaIndex의 SubQuestionQueryEngine은 하위 질문마다 "도구(쿼리 엔진)"를 고르고 하위 답변을
  합성하는 구조라 명세의 "하위 질문마다 top 2 → 청크 합쳐 한 번 답변"과 다르다. 그래서 LLM 호출 + 줄 나누기로
  직접 구현한다(LangChain 구현과 같은 동작).

실행: uv run python 04_rag/04_query_transformation/llamaindex/main.py   (실행 미검증)
대응 구현: ../langchain/main.py
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.prompts import PromptTemplate
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]

TOP_K = 3  # 기준선·Multi-query 질의별·HyDE
MQ_FINAL_K = 5  # Multi-query 합친 뒤 답변에 쓰는 개수
DECOMP_K = 2  # 질의 분해 하위 질문별
MQ_NUM = 3  # Multi-query가 만드는 질의 수(원래 질문 제외)
DECOMP_MAX = 3  # 하위 질문 최대 수

MQ_Q = "노트북을 잃어버렸는데 뭘 해야 하나요?"
HYDE_Q = "계정이 잠겼을 때 바로 풀려면?"
DECOMP_Q = "재택근무 중에 화상회의로 기밀 자료를 보여 주려면 어떤 조건을 지켜야 하나요?"

MQ_PROMPT = "다음 질문을 사내 문서 검색에 쓸 수 있게 서로 다른 표현의 한국어 질문 3개로 바꿔라. 한 줄에 하나씩, 번호 없이 질문만 써라.\n\n질문: {question}"
HYDE_PROMPT = "다음 질문에 답하는 사내 규정 문단을 3문장으로 지어 써라. 사실 여부는 신경 쓰지 말고 문서처럼 써라.\n\n질문: {question}"
DECOMP_PROMPT = "다음 질문에 답하려면 무엇을 따로 찾아야 하는지 하위 질문 2~3개로 나눠라. 한 줄에 하나씩, 번호 없이 질문만 써라.\n\n질문: {question}"
ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"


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


def show(nodes: list[NodeWithScore], score_kind: str = "cosine") -> None:
    for r in nodes:
        preview = r.node.get_content().replace("\n", " ")[:60]
        print(f"  [{r.node.node_id}] {score_kind}={r.score:.4f} | {preview}")


def answer(llm: Ollama, question: str, nodes: list[NodeWithScore]) -> str:
    context = "\n\n".join(f"[{r.node.node_id}] {r.node.get_content()}" for r in nodes)
    return llm.complete(ANSWER_PROMPT.format(context=context, question=question)).text.strip()


class CleanQueryFusionRetriever(QueryFusionRetriever):
    """QueryFusionRetriever에서 '질의 생성' 단계만 바꾼 하위 클래스.

    기본 _get_queries는 프롬프트 변수가 {query}·{num_queries}로 고정이고, 줄 정리에서 번호를 떼지 않는다.
    명세의 MQ_PROMPT({question})를 글자 그대로 쓰고 두 구현 공통 줄 정리 규칙을 맞추려고 이 메서드만 덮어쓴다.
    검색·결합(_simple_fusion)은 라이브러리 기본 동작을 그대로 쓴다.
    """

    def _get_queries(self, original_query: str) -> list[QueryBundle]:
        raw = self._llm.complete(self.query_gen_prompt.format(question=original_query)).text
        queries = clean_lines(raw, self.num_queries - 1)
        print("  LLM이 만든 질의:")
        for q in queries:
            print(f"   - {q}")
        return [QueryBundle(q) for q in queries]

    def _run_sync_queries(self, queries):
        # 학습용 로그: 질의마다 무엇을 찾았는지 보여 준 뒤 라이브러리 결합 단계로 넘긴다.
        results = super()._run_sync_queries(queries)
        for (query_str, _), nodes in results.items():
            print(f"  질의 '{query_str}' top {TOP_K}:")
            show(nodes)
        return results


def main() -> None:
    assert clean_lines("1. 가\n\n- 나\n 2) 다 \n라", 3) == ["가", "나", "다"]

    # thinking=False: qwen3의 <think> 추론을 끄고 답변만 받는다.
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
    retriever = index.as_retriever(similarity_top_k=TOP_K)

    summary = []  # (단계, 질문, 근거 id, 답변)

    # 0. 기준선: 원래 질문 그대로 top 3. 각 방법과 같은 질문으로 비교한다.
    title("0. [기준선] 원래 질문 그대로 검색")
    for q in (MQ_Q, HYDE_Q, DECOMP_Q):
        print(f"\n질문: {q}")
        hits = retriever.retrieve(q)
        show(hits)
        ans = answer(llm, q, hits)
        print(f"  답변: {ans}")
        summary.append(("기준선", q, [h.node.node_id for h in hits], ans))

    # A. Multi-query: 표현을 바꾼 질의 3개 + 원래 질문 → 각각 top 3 → 합쳐 상위 5개.
    # mode="simple": 같은 청크는 최고 점수만 남기고 점수 내림차순 정렬(명세의 "첫 등장 순서"와 다름, 노트 참고).
    # use_async=False: 질의 순서대로 차례로 검색해 로그를 읽기 쉽게 한다.
    title("A. [Multi-query] QueryFusionRetriever")
    print(f"질문: {MQ_Q}")
    fusion = CleanQueryFusionRetriever(
        [retriever],
        query_gen_prompt=MQ_PROMPT,
        num_queries=MQ_NUM + 1,  # 원래 질문 포함 개수
        mode="simple",
        similarity_top_k=MQ_FINAL_K,
        use_async=False,
    )
    hits = fusion.retrieve(MQ_Q)
    print(f"  합친 결과 상위 {MQ_FINAL_K}개(점수=질의 중 최고 코사인):")
    show(hits, "max_cosine")
    ans = answer(llm, MQ_Q, hits)
    print(f"  답변: {ans}")
    summary.append(("Multi-query", MQ_Q, [h.node.node_id for h in hits], ans))

    # B. HyDE: 질문 대신 "질문에 답하는 가상 문단"을 임베딩한다.
    # 질문(짧은 구어체)보다 가상 문단(문서 문체)이 실제 청크와 임베딩 공간에서 더 가까울 것이라는 가정.
    title("B. [HyDE] HyDEQueryTransform")
    print(f"질문: {HYDE_Q}")
    # HyDEQueryTransform은 프롬프트에 {context_str}로 질문을 넣는다 → 문구는 그대로 두고 변수 이름만 연결한다.
    hyde = HyDEQueryTransform(
        hyde_prompt=PromptTemplate(HYDE_PROMPT, template_var_mappings={"context_str": "question"}),
        include_original=False,  # 원래 질문은 임베딩에 섞지 않는다
    )
    bundle = hyde.run(HYDE_Q)
    print(f"  LLM이 지은 가상 문단:\n    {bundle.custom_embedding_strs[0]}")
    hits = retriever.retrieve(bundle)  # query_str은 원래 질문, 임베딩은 가상 문단
    show(hits)
    ans = answer(llm, HYDE_Q, hits)
    print(f"  답변: {ans}")
    summary.append(("HyDE", HYDE_Q, [h.node.node_id for h in hits], ans))

    # C. 질의 분해: 하위 질문마다 top 2 → 모든 청크(중복 제거, 첫 등장 순서)로 원래 질문에 답한다.
    title("C. [질의 분해] LLM 호출 + 줄 나누기 (직접 구현)")
    print(f"질문: {DECOMP_Q}")
    subs = clean_lines(llm.complete(DECOMP_PROMPT.format(question=DECOMP_Q)).text, DECOMP_MAX)
    sub_retriever = index.as_retriever(similarity_top_k=DECOMP_K)
    merged: dict[str, NodeWithScore] = {}
    for sq in subs:
        print(f"  하위 질문 '{sq}' top {DECOMP_K}:")
        sub_hits = sub_retriever.retrieve(sq)
        show(sub_hits)
        for h in sub_hits:
            merged.setdefault(h.node.node_id, h)
    hits = list(merged.values())
    print(f"  합친 청크: {list(merged)}")
    ans = answer(llm, DECOMP_Q, hits)
    print(f"  답변: {ans}")
    summary.append(("질의 분해", DECOMP_Q, list(merged), ans))

    title("요약: 질문별 답변과 근거 청크 id")
    for stage, q, ids, ans in summary:
        print(f"\n[{stage}] {q}\n  근거: {ids}\n  답변: {ans}")


if __name__ == "__main__":
    main()
