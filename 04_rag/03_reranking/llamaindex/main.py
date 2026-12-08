"""
[주제] 재순위화(Reranking) RAG — LlamaIndex

학습 목표
- Bi-encoder(bge-m3 벡터 검색)로 후보를 넓게(top 10) 뽑고, Cross-encoder로 다시 순위를 매겨
  상위 3개만 LLM 문맥으로 쓰는 2단계 검색을 RAG에 붙인다.
- 재순위화 전후 순위 변화(이전 순위 → 새 순위)와 재순위화에 드는 추가 시간(ms)을 본다.

핵심 개념
- Node / NodeWithScore: LlamaIndex의 청크 단위와 "청크 + 점수" 묶음.
- Node Postprocessor: 검색 결과(NodeWithScore 목록)를 받아 거르거나 다시 정렬하는 후처리기.
  보통 `index.as_query_engine(node_postprocessors=[...])`에 끼워 쓴다.
- SentenceTransformerRerank: sentence-transformers의 CrossEncoder로 (질문, 청크) 쌍마다 점수를 내
  top_n개만 남기는 postprocessor. LangChain의 CrossEncoderReranker에 해당한다.

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/03_reranking/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
TOP_K = 10  # 1단계 Bi-encoder 후보 수
TOP_N = 3  # 2단계 Cross-encoder 재순위화 후 남길 수

ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"

QUESTIONS = [
    "계정이 잠기면 기다리지 않고 바로 풀 수 있나요?",
    "관리자 비밀번호는 얼마나 자주 바꿔야 하나요?",
    "보안 사고를 숨기면 어떻게 되나요?",
]
EXPECT = ["내선 2040", "60일", "징계"]


def load_chunks() -> list[TextNode]:
    """공통 청크 규칙으로 직접 분할한다(LangChain 구현과 글자 단위로 같은 청크)."""
    nodes = []
    for path in MAIN_CORPUS:
        section, seq = "", 0
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            para = para.strip()
            if not para:
                continue
            lines = para.split("\n")
            if lines[0].startswith("#"):
                section = lines[0].lstrip("#").strip()
                para = "\n".join(lines[1:]).strip()
                if not para:
                    continue
            if len(para) < 20:
                continue
            meta = {"id": f"{path.stem}-{seq:02d}", "source": path.name, "section": section}
            seq += 1
            # LlamaIndex는 metadata를 본문 앞에 붙여 임베딩·재순위화·LLM 입력을 만든다.
            # 본문만 쓰도록 모든 키를 뺀다. 재순위화도 MetadataMode.EMBED로 본문을 읽으므로 여기서 함께 해결된다.
            nodes.append(TextNode(
                text=para, id_=meta["id"], metadata=meta,
                excluded_embed_metadata_keys=list(meta), excluded_llm_metadata_keys=list(meta),
            ))
    return nodes


def print_nodes(nodes: list[NodeWithScore], score_kind: str) -> None:
    for rank, n in enumerate(nodes, start=1):
        preview = n.node.get_content()[:60].replace("\n", " ")
        print(f"  {rank:>2}위  {score_kind}={n.score:.4f}  [{n.node.metadata['id']}] {preview}")


def main() -> None:
    Settings.llm = Ollama(
        model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, thinking=False, request_timeout=120.0
    )
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 1) 청크·벡터 저장: 기본 인메모리 저장소(SimpleVectorStore), 점수는 코사인 유사도
    nodes = load_chunks()
    print(f"[1] 청크 {len(nodes)}개 → VectorStoreIndex(인메모리)에 임베딩 저장 ({EMBED_MODEL})")
    index = VectorStoreIndex(nodes)
    retriever = index.as_retriever(similarity_top_k=TOP_K)

    # Cross-encoder는 생성할 때 모델을 내려받아 올린다. 로딩 시간은 재순위화 시간에서 뺀다.
    reranker = SentenceTransformerRerank(model=CROSS_ENCODER_MODEL, top_n=TOP_N)
    print(f"    Cross-encoder: {CROSS_ENCODER_MODEL} (top_n={TOP_N})")

    results = []
    for question in QUESTIONS:
        print("\n" + "=" * 80)
        print(f"Q. {question}")

        # 2) 벡터 top 10: 재순위화 전 순위를 보려고 retriever로 한 번만 검색한다.
        candidates = retriever.retrieve(question)
        print(f"\n[2] 벡터 검색 top {TOP_K} (Bi-encoder)")
        print_nodes(candidates, "cosine")
        before_rank = {n.node.node_id: r for r, n in enumerate(candidates, start=1)}

        # 3) 같은 후보에 재순위화. SentenceTransformerRerank는 NodeWithScore.score를 제자리에서
        #    cross-encoder 점수로 덮어쓰므로, 위의 코사인 점수가 지워지지 않게 새 NodeWithScore로 감싸 넘긴다.
        #    query engine의 node_postprocessors=[reranker]도 내부에서 똑같이 postprocess_nodes를 부른다.
        copies = [NodeWithScore(node=n.node, score=n.score) for n in candidates]
        t0 = time.perf_counter()
        reranked = reranker.postprocess_nodes(copies, query_bundle=QueryBundle(question))
        rerank_ms = (time.perf_counter() - t0) * 1000

        print(f"\n[3] Cross-encoder 재순위화 top {TOP_N}")
        for new_rank, n in enumerate(reranked, start=1):
            preview = n.node.get_content()[:60].replace("\n", " ")
            print(
                f"  {before_rank[n.node.node_id]:>2}위 → {new_rank}위  cross_encoder={float(n.score):.4f}"
                f"  [{n.node.metadata['id']}] {preview}"
            )

        # 4) 재순위화 시간: 후보 10쌍을 모델에 넣는 비용. 벡터 검색 시간에 이만큼이 더해진다.
        print(f"\n[4] 재순위화 시간: {rerank_ms:.1f} ms (후보 {len(candidates)}개)")

        # 5) 재순위화된 3개로 답변. context 형식을 공통 규칙("[id] text", 빈 줄 구분)에 맞추려고
        #    response synthesizer 대신 프롬프트를 직접 채워 LLM을 부른다.
        context = "\n\n".join(f"[{n.node.metadata['id']}] {n.node.get_content()}" for n in reranked)
        answer = Settings.llm.complete(ANSWER_PROMPT.format(context=context, question=question)).text.strip()
        print(f"\n[5] 답변: {answer}")
        results.append((question, answer, [n.node.metadata["id"] for n in reranked]))

    print("\n" + "=" * 80)
    print("질문별 답변과 근거 청크")
    for (question, answer, ids), expect in zip(results, EXPECT):
        hit = "O" if expect in answer else "X"
        print(f"\nQ. {question}\nA. {answer}\n   근거: {ids}  기대어 '{expect}' 포함: {hit}")


if __name__ == "__main__":
    main()
