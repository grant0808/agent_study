"""
[주제] 임베딩과 벡터 저장소 — LlamaIndex

학습 목표
- 임베딩은 문장을 고정 길이 벡터로 바꾼다. 의미가 비슷하면 코사인 유사도가 높다.
- 벡터 저장소는 "문서 임베딩 저장 + 질문과 가까운 top_k 검색"을 대신해 준다.
  직접 numpy로 계산한 결과와 저장소 검색 결과가 같은지 비교해 확인한다.
- 인덱스를 디스크에 저장했다가 다시 불러와 재임베딩 없이 검색한다.

핵심 개념
- OllamaEmbedding: Ollama 임베딩 모델 래퍼. 문서용 get_text_embedding(_batch),
  질문용 get_query_embedding을 따로 제공한다(bge-m3는 둘이 같은 벡터를 낸다).
- Document / Node: LlamaIndex의 문서 단위. 인덱스에 넣으면 Node로 쪼개진다(여기선 짧아서 1:1).
- VectorStoreIndex: Node를 임베딩해 벡터 저장소(기본 SimpleVectorStore, 메모리)에 보관하는 인덱스.
- Retriever: 질문 → NodeWithScore(Node + 점수) 목록. `index.as_retriever(similarity_top_k=3)`.
- MetadataFilters: 검색 전에 metadata 조건으로 후보를 거르는 필터.
- StorageContext: 인덱스를 구성하는 저장소(docstore·index_store·vector_store) 묶음. persist로 디스크에 쓴다.

실행: uv run python 00_basics/03_embeddings_vectorstore/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/embeddings/sentences.txt")
STORAGE_DIR = Path("00_basics/03_embeddings_vectorstore/llamaindex/storage")
TOP_K = 3

BASE = "고양이는 귀엽다"
PAIRS = [
    ("의미 유사, 단어 다름", "반려묘는 사랑스럽다"),
    ("단어 겹침, 의미 다름", "고양이 사료 가격이 올랐다"),
    ("무관", "기준금리가 인상되었다"),
]
QUESTIONS = [
    "밤에 고양이가 뛰어다니는 이유는?",  # 기대 1위: 3번 줄
    "금리 인상이 주식에 미치는 영향",  # 기대 상위: 5·6번 줄
    "운동하고 뭘 먹어야 해?",  # 기대 1위: 10번 줄
]
FILTER_QUESTION = "돈을 불리는 방법"


def category_of(line_no: int) -> str:
    """줄 번호로 카테고리를 정한다: 1~3 pet, 4~6 finance, 7~8 food, 9~10 fitness."""
    if line_no <= 3:
        return "pet"
    if line_no <= 6:
        return "finance"
    if line_no <= 8:
        return "food"
    return "fitness"


def cosine(a, b) -> float:
    """코사인 유사도 = 두 벡터 내적 / (길이 곱). 방향이 같을수록 1에 가깝다."""
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def print_results(results: list[NodeWithScore]) -> None:
    for rank, r in enumerate(results, start=1):
        m = r.node.metadata
        print(f"  {rank}위  score={r.score:.4f}  [line {m['line']:>2} | {m['category']:<7}] {r.node.get_content()}")


def main() -> None:
    # LLM은 쓰지 않는다. 기본값(OpenAI)이 잡히지 않도록 끈다(MockLLM으로 대체됨).
    Settings.llm = None
    embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    # 인덱스·검색기가 내부에서 쓰는 임베딩 모델. 직접 계산과 같은 모델이어야 비교가 공정하다.
    Settings.embed_model = embed_model

    sentences = [s for s in DATA_PATH.read_text(encoding="utf-8").splitlines() if s.strip()]

    # ── 1. 임베딩 1개 ──────────────────────────────────────────────
    print("=== 1. 임베딩 1개 ===")
    vec = embed_model.get_text_embedding(BASE)
    print(f"'{BASE}' → 차원 {len(vec)}, 앞 5개 {np.round(vec[:5], 4).tolist()}")

    # ── 2. 유사도 직접 계산 ────────────────────────────────────────
    # 단어가 겹쳐도 의미가 다르면 점수가 낮고, 단어가 달라도 의미가 같으면 높은지 본다.
    print("\n=== 2. 코사인 유사도 직접 계산 ===")
    for label, other in PAIRS:
        score = cosine(vec, embed_model.get_text_embedding(other))
        print(f"  {score:.4f}  '{BASE}' vs '{other}'  ({label})")

    # ── 3. 수동 검색: 저장소 없이 numpy만으로 top_k ─────────────────
    # 벡터 저장소가 내부에서 하는 일을 그대로 손으로 해 본다.
    print("\n=== 3. 수동 검색 (numpy) ===")
    doc_vecs = np.array(embed_model.get_text_embedding_batch(sentences))
    q_vec = np.array(embed_model.get_query_embedding(QUESTIONS[0]))
    scores = doc_vecs @ q_vec / (np.linalg.norm(doc_vecs, axis=1) * np.linalg.norm(q_vec))
    manual_top = np.argsort(-scores)[:TOP_K]  # 점수 내림차순 상위 k개 인덱스(0부터)
    print(f"질문: {QUESTIONS[0]}")
    for rank, i in enumerate(manual_top, start=1):
        print(f"  {rank}위  score={scores[i]:.4f}  [line {i + 1:>2}] {sentences[i]}")
    manual_lines = [int(i) + 1 for i in manual_top]

    # ── 4. 벡터 저장소: VectorStoreIndex(SimpleVectorStore) ──────────
    print("\n=== 4. 벡터 저장소 (VectorStoreIndex + SimpleVectorStore) ===")
    documents = [
        Document(
            text=s,
            metadata={"line": i, "category": category_of(i)},
            # LlamaIndex는 기본적으로 metadata를 "line: 3\ncategory: pet\n\n본문"처럼 본문 앞에 붙여 임베딩한다.
            # 그러면 3단계(본문만 임베딩)와 점수가 달라지므로 임베딩·LLM 입력에서 metadata를 뺀다.
            excluded_embed_metadata_keys=["line", "category"],
            excluded_llm_metadata_keys=["line", "category"],
        )
        for i, s in enumerate(sentences, start=1)
    ]
    # from_documents: Document → Node 분할 → 임베딩 → SimpleVectorStore(메모리)에 저장까지 한 번에.
    index = VectorStoreIndex.from_documents(documents)
    retriever = index.as_retriever(similarity_top_k=TOP_K)  # SimpleVectorStore 기본 점수 = 코사인 유사도

    store_lines = []
    for q_i, q in enumerate(QUESTIONS):
        print(f"질문{q_i + 1}: {q}")
        results = retriever.retrieve(q)
        print_results(results)
        if q_i == 0:
            store_lines = [r.node.metadata["line"] for r in results]
    print(f"질문1 순위 비교: 수동 {manual_lines} vs 저장소 {store_lines} → 같음: {manual_lines == store_lines}")

    # ── 5. 메타데이터 필터 ────────────────────────────────────────
    # 필터는 "검색 후 거르기"가 아니라 "조건에 맞는 후보 안에서 top_k"다. 결과가 모두 finance여야 한다.
    print("\n=== 5. 메타데이터 필터 (category=finance) ===")
    filters = MetadataFilters(filters=[MetadataFilter(key="category", value="finance")])
    filtered = index.as_retriever(similarity_top_k=TOP_K, filters=filters)
    print(f"질문: {FILTER_QUESTION}")
    print_results(filtered.retrieve(FILTER_QUESTION))

    # ── 6. 저장·로드 ──────────────────────────────────────────────
    # persist: docstore.json(원문), index_store.json(인덱스 구조), default__vector_store.json(벡터) 등을 쓴다.
    # 다시 불러올 때 벡터가 파일에 있으므로 문서를 재임베딩하지 않는다(질문만 임베딩).
    print("\n=== 6. 저장·로드 ===")
    index.storage_context.persist(persist_dir=str(STORAGE_DIR))
    print(f"저장: {STORAGE_DIR} → {sorted(p.name for p in STORAGE_DIR.iterdir())}")
    loaded = load_index_from_storage(StorageContext.from_defaults(persist_dir=str(STORAGE_DIR)))
    loaded_results = loaded.as_retriever(similarity_top_k=TOP_K).retrieve(QUESTIONS[0])
    print(f"질문1(로드한 인덱스): {QUESTIONS[0]}")
    print_results(loaded_results)
    loaded_lines = [r.node.metadata["line"] for r in loaded_results]
    print(f"저장 전 {store_lines} vs 로드 후 {loaded_lines} → 같음: {store_lines == loaded_lines}")


if __name__ == "__main__":
    main()
