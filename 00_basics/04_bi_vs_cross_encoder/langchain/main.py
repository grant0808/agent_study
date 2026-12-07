"""
[주제] Bi-encoder vs Cross-encoder — LangChain

학습 목표
- Bi-encoder는 질문·문서를 따로 임베딩하므로 문서 임베딩을 미리 계산해 두고 빠르게 검색한다.
- Cross-encoder는 (질문, 문서) 쌍을 한 번에 모델에 넣어 점수를 매긴다. 더 정밀하지만
  문서 수만큼 모델을 돌려야 하고, 질문이 와야 계산할 수 있어 미리 계산해 둘 수 없다.
- 실무에서는 "Bi-encoder로 후보 검색 → Cross-encoder로 재순위화" 2단계를 쓴다.

핵심 개념
- Document: LangChain의 문서 객체. 본문(page_content) + 메타데이터(metadata)
- VectorStore: 임베딩 벡터를 저장하고 유사도로 검색하는 저장소 (여기선 메모리 저장소)
- Retriever: 질문 → 관련 문서 목록을 돌려주는 인터페이스
- ContextualCompressionRetriever: 기본 retriever 결과를 compressor(여기선 재순위화기)로 한 번 더 거르는 retriever

실행: uv run python 00_basics/04_bi_vs_cross_encoder/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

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
    """한 줄 = 한 문서. 청킹 없이 줄 번호(1부터)를 메타데이터에 보관해 정답 식별에 쓴다."""
    lines = DATA_PATH.read_text(encoding="utf-8").splitlines()
    return [
        Document(page_content=text, metadata={"line": i})
        for i, text in enumerate(lines, start=1)
        if text.strip()
    ]


def rank_of(answer_line: int, docs: list[Document]) -> str:
    """정답 문단이 결과 목록에서 몇 위인지. 목록에 없으면 '-'."""
    for rank, doc in enumerate(docs, start=1):
        if doc.metadata["line"] == answer_line:
            return str(rank)
    return "-"


def print_row(rank: int, score: float, doc: Document, answer_line: int) -> None:
    mark = " <- 정답" if doc.metadata["line"] == answer_line else ""
    print(f"  {rank:>2}. [줄 {doc.metadata['line']:>2}] {score:+.4f}  {doc.page_content[:40]}{mark}")


def main() -> None:
    # 1. 문서 로드
    docs = load_documents()
    print(f"문단 {len(docs)}개 로드\n")

    # 모델 로드 시간은 비교 대상이 아니므로 측정 구간 밖에서 미리 로드한다.
    embeddings = HuggingFaceEmbeddings(model_name=BI_ENCODER_MODEL)
    cross_encoder = HuggingFaceCrossEncoder(model_name=CROSS_ENCODER_MODEL)

    # 2. [Bi-encoder] 문서 임베딩을 "질문이 오기 전에" 한 번만 계산해 저장한다.
    #    질문 시점에는 질문 하나만 임베딩하고 벡터 간 코사인 유사도만 계산하면 되므로 빠르다.
    t0 = time.perf_counter()
    vector_store = InMemoryVectorStore.from_documents(docs, embeddings)  # 코사인 유사도로 검색
    index_time = time.perf_counter() - t0
    print(f"=== [2] Bi-encoder 인덱싱: {index_time:.3f}s (문단 {len(docs)}개 임베딩, 1회만)\n")

    ranks: dict[str, list[str]] = {"bi": [], "cross": [], "two_stage": []}
    times = {"bi": 0.0, "cross": 0.0, "two_stage": 0.0}

    print(f"=== [2] Bi-encoder 검색 (top_k={TOP_K}, 점수=코사인 유사도)")
    for question, answer in QUESTIONS:
        t0 = time.perf_counter()
        results = vector_store.similarity_search_with_score(question, k=TOP_K)
        times["bi"] += time.perf_counter() - t0
        print(f"Q: {question}")
        for rank, (doc, score) in enumerate(results, start=1):
            print_row(rank, score, doc, answer)
        ranks["bi"].append(rank_of(answer, [d for d, _ in results]))
    print()

    # 3. [Cross-encoder 단독] 질문과 문단을 한 입력으로 붙여 모델에 넣어야 점수가 나온다.
    #    → 질문을 모르면 계산할 수 없어 미리 계산(인덱싱)이 불가능하고,
    #      질문마다 문서 수(N)만큼 모델을 돌려야 한다. 문서가 100만 개면 질문 하나에 100만 번.
    #    CrossEncoderReranker는 점수를 숨기고 순서만 돌려주므로, 점수를 보려고 래퍼의 score()를 직접 쓴다.
    print(f"=== [3] Cross-encoder 단독 (질문마다 전체 {len(docs)}개 쌍 점수화)")
    cross_scores: dict[tuple[str, int], float] = {}  # 4단계에서 점수 표시에 재사용
    for question, answer in QUESTIONS:
        t0 = time.perf_counter()
        scores = cross_encoder.score([(question, d.page_content) for d in docs])
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        times["cross"] += time.perf_counter() - t0
        print(f"Q: {question}")
        for rank, (doc, score) in enumerate(ranked, start=1):
            cross_scores[(question, doc.metadata["line"])] = float(score)
            print_row(rank, score, doc, answer)
        ranks["cross"].append(rank_of(answer, [d for d, _ in ranked]))
    print()

    # 4. [2단계] Bi-encoder로 후보 5개를 싸게 고른 뒤, 그 5개만 Cross-encoder로 정밀 재순위화.
    #    Cross-encoder 호출이 전체 N번 → top_k(5)번으로 줄어든다.
    retriever = ContextualCompressionRetriever(
        base_retriever=vector_store.as_retriever(search_kwargs={"k": TOP_K}),
        base_compressor=CrossEncoderReranker(model=cross_encoder, top_n=TOP_N),
    )
    print(f"=== [4] 2단계: Bi-encoder top_k={TOP_K} → Cross-encoder 재순위화 top_n={TOP_N}")
    print("    (점수는 3단계에서 같은 질문·문단 쌍으로 계산한 Cross-encoder 점수)")
    for question, answer in QUESTIONS:
        t0 = time.perf_counter()
        results = retriever.invoke(question)
        times["two_stage"] += time.perf_counter() - t0
        print(f"Q: {question}")
        for rank, doc in enumerate(results, start=1):
            print_row(rank, cross_scores[(question, doc.metadata["line"])], doc, answer)
        ranks["two_stage"].append(rank_of(answer, results))
    print()

    # 5. 요약 표
    print("=== [5] 요약: 정답 문단의 순위 ('-' = 결과 목록에 없음)")
    print(f"{'질문':<30} | {'정답 줄':>5} | {'Bi top5':>7} | {'Cross 전체':>9} | {'2단계 top3':>9}")
    for i, (question, answer) in enumerate(QUESTIONS):
        print(
            f"{question[:20]:<30} | {answer:>5} | {ranks['bi'][i]:>7} | "
            f"{ranks['cross'][i]:>9} | {ranks['two_stage'][i]:>9}"
        )
    n = len(QUESTIONS)
    print(f"\n소요 시간 (질문 {n}개 합계, 모델 로드 제외)")
    print(f"  Bi-encoder 인덱싱(1회)   : {index_time:.3f}s")
    print(f"  Bi-encoder 검색          : {times['bi']:.3f}s")
    print(f"  Cross-encoder 단독       : {times['cross']:.3f}s  (모델 호출 {n}x{len(docs)}쌍)")
    print(f"  2단계 (검색 + 재순위화)  : {times['two_stage']:.3f}s  (모델 호출 {n}x{TOP_K}쌍)")


if __name__ == "__main__":
    main()
