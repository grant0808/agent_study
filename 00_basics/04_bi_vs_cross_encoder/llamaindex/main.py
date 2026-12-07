"""
[주제] Bi-encoder vs Cross-encoder — LlamaIndex

학습 목표
- Bi-encoder는 질문과 문서를 "따로" 임베딩한다. 문서 벡터를 미리 계산해 두므로 검색이 빠르다.
- Cross-encoder는 (질문, 문서) 쌍을 "함께" 모델에 넣어 점수를 낸다. 더 정밀하지만
  질문이 올 때마다 문서 수만큼 모델을 돌려야 하고, 미리 계산해 둘 수 없다.
- 실무에서는 "Bi-encoder로 후보 검색 → Cross-encoder로 재순위화" 2단계를 쓴다.

핵심 개념
- Document / Node: LlamaIndex의 문서 단위. Document를 인덱스에 넣으면 Node로 쪼개진다(여기선 1:1).
- VectorStoreIndex: Node를 임베딩해 보관하는 인덱스. `.as_retriever()`로 검색기를 만든다.
- NodeWithScore: 검색 결과 = Node + 점수.
- Node Postprocessor: 검색 결과(Node 목록)를 받아 다시 거르거나 정렬하는 후처리기.
  SentenceTransformerRerank가 Cross-encoder로 재순위화하는 postprocessor다.

실행: uv run python 00_basics/04_bi_vs_cross_encoder/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()
BI_ENCODER_MODEL = os.getenv(
    "BI_ENCODER_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)
DATA_PATH = Path("data/bi_cross_encoder/passages.txt")
TOP_K = 5  # Bi-encoder 후보 수
TOP_N = 3  # 재순위화 후 남길 수

# (질문, 정답 문단의 줄 번호)
QUESTIONS = [
    ("보조배터리를 비행기 짐으로 부쳐도 되나요?", 1),
    ("감기에 걸렸을 때 항생제를 먹으면 빨리 낫나요?", 4),
    ("파이썬에서 리스트와 튜플은 무엇이 다른가요?", 7),
]


def load_documents() -> list[Document]:
    """한 줄 = 한 Document. 원본 줄 번호를 metadata에 보관한다."""
    lines = DATA_PATH.read_text(encoding="utf-8").splitlines()
    return [
        Document(
            text=line,
            metadata={"line_no": i},
            # LlamaIndex는 기본적으로 metadata를 본문 앞에 붙여 임베딩/재순위화한다.
            # "line_no: 1" 같은 문자열이 점수에 섞이지 않도록 두 경우 모두 제외한다.
            excluded_embed_metadata_keys=["line_no"],
            excluded_llm_metadata_keys=["line_no"],
        )
        for i, line in enumerate(lines, start=1)
        if line.strip()
    ]


def print_results(results: list[NodeWithScore]) -> None:
    for rank, r in enumerate(results, start=1):
        print(f"  {rank}위  score={r.score:7.4f}  [줄 {r.node.metadata['line_no']:>2}] {r.node.get_content()[:40]}")


def rank_of(results: list[NodeWithScore], answer_line: int) -> str:
    """정답 줄이 결과 목록에서 몇 위인지. 목록에 없으면 '-'."""
    for rank, r in enumerate(results, start=1):
        if r.node.metadata["line_no"] == answer_line:
            return f"{rank}위"
    return "-"


def main() -> None:
    # LLM은 쓰지 않는다. 기본값(OpenAI)이 잡히지 않도록 명시적으로 끈다(MockLLM으로 대체됨).
    Settings.llm = None

    # 1) 문서 로드 — 청킹 없음
    docs = load_documents()
    print(f"문단 {len(docs)}개 로드\n")

    # 2) [Bi-encoder] 모든 문단을 미리 임베딩해 인덱스 구성
    #    문서 벡터는 질문과 무관하게 한 번만 계산하면 된다 → 이것이 Bi-encoder가 빠른 이유.
    #    normalize=True(기본값)라 벡터 길이가 1이고, 내적 = 코사인 유사도.
    embed_model = HuggingFaceEmbedding(model_name=BI_ENCODER_MODEL)
    t0 = time.perf_counter()
    index = VectorStoreIndex.from_documents(docs, embed_model=embed_model)
    index_time = time.perf_counter() - t0
    print(f"[Bi-encoder] 인덱싱 {index_time:.3f}s (문단 {len(docs)}개 임베딩)\n")
    retriever = index.as_retriever(similarity_top_k=TOP_K)

    # Cross-encoder 재순위화기. top_n만큼 남긴다.
    # 3단계(전체 점수화)용은 top_n=전체 문단 수로 따로 만든다. 모델 로딩은 측정에서 제외.
    reranker = SentenceTransformerRerank(model=CROSS_ENCODER_MODEL, top_n=TOP_N)
    full_scorer = SentenceTransformerRerank(model=CROSS_ENCODER_MODEL, top_n=len(docs))
    # 전체 문단을 점수 없는 NodeWithScore로 감싸 postprocessor에 그대로 넣는다.
    all_nodes = list(index.docstore.docs.values())

    times = {"bi": 0.0, "cross": 0.0, "two_stage": 0.0}
    ranks: list[tuple[str, str, str, str]] = []

    for question, answer in QUESTIONS:
        print("=" * 80)
        print(f"Q. {question}  (정답: 줄 {answer})")

        # 2) Bi-encoder 검색: 질문 하나만 임베딩하고 저장된 벡터들과 코사인 비교
        t0 = time.perf_counter()
        bi_results = retriever.retrieve(question)
        dt = time.perf_counter() - t0
        times["bi"] += dt
        print(f"\n[Bi-encoder top_k={TOP_K}] {dt:.3f}s")
        print_results(bi_results)

        # 3) Cross-encoder 단독: (질문, 문단) 12쌍을 모두 모델에 넣는다.
        #    점수는 질문과 문단을 함께 봐야 나오므로 미리 계산해 둘 수 없다.
        #    문단이 N개면 질문마다 모델을 N번 돌려야 한다 → 수백만 문서에는 쓸 수 없다.
        t0 = time.perf_counter()
        cross_results = full_scorer.postprocess_nodes(
            [NodeWithScore(node=n) for n in all_nodes], query_bundle=QueryBundle(question)
        )
        dt = time.perf_counter() - t0
        times["cross"] += dt
        print(f"\n[Cross-encoder 단독, 문단 {len(all_nodes)}개 전체] {dt:.3f}s")
        print_results(cross_results)

        # 4) 2단계: Bi-encoder로 후보 5개 → Cross-encoder로 5쌍만 점수화 → 상위 3개
        #    시간에는 검색 + 재순위화를 모두 포함한다.
        t0 = time.perf_counter()
        candidates = retriever.retrieve(question)
        two_stage = reranker.postprocess_nodes(candidates, query_str=question)
        dt = time.perf_counter() - t0
        times["two_stage"] += dt
        print(f"\n[2단계: Bi top_k={TOP_K} → Cross top_n={TOP_N}] {dt:.3f}s")
        print_results(two_stage)
        print()

        ranks.append((question, rank_of(bi_results, answer), rank_of(cross_results, answer), rank_of(two_stage, answer)))

    # 5) 요약 표
    print("=" * 80)
    print("요약: 정답 문단의 순위 ('-' = 결과 목록에 없음)\n")
    print(f"{'질문':<34} | {'Bi(top5)':^8} | {'Cross(전체)':^10} | {'2단계(top3)':^10}")
    print("-" * 80)
    for q, bi, cross, two in ranks:
        print(f"{q:<34} | {bi:^8} | {cross:^10} | {two:^10}")
    print("-" * 80)
    n = len(QUESTIONS)
    print(f"인덱싱(Bi, 1회)        : {index_time:.3f}s")
    print(f"Bi-encoder 검색        : 합계 {times['bi']:.3f}s / 질문당 {times['bi'] / n:.3f}s")
    print(f"Cross-encoder 단독     : 합계 {times['cross']:.3f}s / 질문당 {times['cross'] / n:.3f}s")
    print(f"2단계(검색+재순위화)   : 합계 {times['two_stage']:.3f}s / 질문당 {times['two_stage'] / n:.3f}s")


if __name__ == "__main__":
    main()
