"""
[주제] 필터 시점과 하이브리드 검색 — LangChain (langchain-qdrant)

학습 목표
- 사전 필터(DB가 조건을 먼저 적용)와 사후 필터(top_k를 받은 뒤 파이썬에서 거름)의 결과 개수 차이를 본다.
- sparse(BM25) + dense(임베딩) 하이브리드가 고유명사·숫자 질문에서 dense 단독보다 나은 경우를 본다.

핵심 개념
- 사전 필터: Qdrant가 조건에 맞는 point 안에서만 top_k를 찾는다 → 맞는 point가 있으면 항상 k개를 채운다.
- 사후 필터: 전체에서 top_k를 먼저 뽑고 거른다 → 조건에 맞는 point가 top_k 밖에 있으면 0개가 될 수 있다.
- sparse 벡터: 단어(토큰) id → 가중치 형태의 희소 벡터. BM25는 "같은 단어가 있는가"를 본다.
- RetrievalMode: QdrantVectorStore의 검색 방식 스위치(DENSE / SPARSE / HYBRID)
- FastEmbedSparse: fastembed 라이브러리의 sparse 모델(Qdrant/bm25)을 LangChain 인터페이스로 감싼 클래스
- RRF(Reciprocal Rank Fusion): 두 검색 결과의 '순위'만으로 합치는 방식. 점수 단위가 달라도 합칠 수 있다.

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/07_filter_and_hybrid/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient, models

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
STORAGE_DIR = Path("storage/03_database__07_filter_and_hybrid__langchain")
COLLECTION = "handbook_hybrid"
DIM = 1024  # bge-m3 임베딩 차원
DENSE_NAME = "dense"  # 한 point에 벡터 두 종류를 담으므로 이름을 붙여 구분한다
SPARSE_NAME = "sparse"
SPARSE_MODEL = "Qdrant/bm25"
TOP_K = 3

Q1 = "계정이 잠기면 어떻게 풀어?"
Q2 = "SMS 인증을 못 쓰는 이유"
FILTER_SECTION = "보안 사고 신고"  # Q1의 답이 없는 절을 일부러 고른다

# 하이브리드 비교 질문 → 기대 문장 판정 키워드(1위 문장에 이 문자열이 들어 있으면 정답)
HYBRID_QUESTIONS = {
    "내선 9119": "내선 9119",  # 숫자 키워드
    "MDM": "(MDM) 앱을 설치",  # 약어. 원문은 "모바일 기기 관리(MDM) 앱을 설치해야 한다."
    Q2: "심 스와핑",
    "계정 공유해도 돼?": "다른 사람과 함께 쓰는 것",  # 의미 질문(단어가 거의 겹치지 않음)
}


def load_documents() -> tuple[list[Document], list[str]]:
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs = [
        Document(
            page_content=r["text"],
            metadata={"id": r["id"], "section": r["section"], "section_no": r["section_no"]},
        )
        for r in rows
    ]
    # Qdrant point id는 정수나 UUID만 허용하므로 결정적 UUID로 바꾸고 원래 id는 metadata에 남긴다.
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, r["id"])) for r in rows]
    return docs, ids


def print_hits(title: str, hits: list[tuple[Document, float]], score_label: str) -> None:
    print(f"\n{title}  → {len(hits)}개")
    if not hits:
        print("  (결과 없음)")
    for doc, score in hits:
        m = doc.metadata
        print(f"  {score_label}={score:.4f}  id={m['id']}  section={m['section']}  {doc.page_content[:50]}")


def main() -> None:
    # 로컬 모드는 폴더를 잠그므로 클라이언트 하나를 세 가지 모드의 store가 함께 쓴다.
    client = QdrantClient(path=str(STORAGE_DIR))
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    # 첫 실행 때 fastembed가 Qdrant/bm25 모델 파일을 내려받는다(작은 토크나이저·불용어 사전).
    sparse_emb = FastEmbedSparse(model_name=SPARSE_MODEL)

    # ── 0. 컬렉션: 한 point에 dense 벡터 + sparse 벡터를 함께 저장 ───────────────
    # QdrantVectorStore.from_documents(retrieval_mode=HYBRID)도 컬렉션을 만들어 주지만,
    # sparse 설정에 modifier=IDF를 넣지 않는다(langchain-qdrant 1.2.0 소스 확인).
    # fastembed의 Qdrant/bm25는 문서 쪽 TF 가중치만 계산하고 IDF는 Qdrant가 곱해 주는 구조라서,
    # IDF가 빠지면 "흔한 단어"와 "드문 단어(9119, MDM)"의 가중치가 구분되지 않는다. 그래서 직접 만든다.
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config={DENSE_NAME: models.VectorParams(size=DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )

    # 같은 컬렉션을 검색 방식만 다르게 세 번 감싼다. 저장은 HYBRID store로 한 번만 하면
    # dense·sparse 벡터가 모두 계산돼 들어간다.
    common = dict(client=client, collection_name=COLLECTION, vector_name=DENSE_NAME, sparse_vector_name=SPARSE_NAME)
    stores = {
        "dense": QdrantVectorStore(embedding=emb, retrieval_mode=RetrievalMode.DENSE, **common),
        "sparse": QdrantVectorStore(sparse_embedding=sparse_emb, retrieval_mode=RetrievalMode.SPARSE, **common),
        "hybrid": QdrantVectorStore(
            embedding=emb, sparse_embedding=sparse_emb, retrieval_mode=RetrievalMode.HYBRID, **common
        ),
    }
    docs, ids = load_documents()
    stores["hybrid"].add_documents(docs, ids=ids)
    print(f"[0. 컬렉션] {COLLECTION}에 {client.count(COLLECTION).count}개 point 저장 (dense {DIM}차원 + sparse BM25)")

    # ── 1. [사전 vs 사후 필터] ─────────────────────────────────────────────
    print(f"\n[1. 사전 vs 사후 필터] Q1 '{Q1}', 조건 section == '{FILTER_SECTION}', top_k={TOP_K}")
    print("  점수 = 코사인 유사도(클수록 가까움)")
    # LangChain은 payload를 {"page_content", "metadata": {...}}로 저장하므로 키가 "metadata.section"이다.
    section_filter = models.Filter(
        must=[models.FieldCondition(key="metadata.section", match=models.MatchValue(value=FILTER_SECTION))]
    )
    pre = stores["dense"].similarity_search_with_score(Q1, k=TOP_K, filter=section_filter)
    print_hits("(a) 사전 필터: DB가 조건에 맞는 point 안에서 top_k", pre, "유사도")

    unfiltered = stores["dense"].similarity_search_with_score(Q1, k=TOP_K)
    print_hits("(참고) 필터 없는 top_k", unfiltered, "유사도")
    # LangChain에는 사후 필터 기능이 따로 없으므로 파이썬 리스트 컴프리헨션으로 직접 거른다.
    post = [(d, s) for d, s in unfiltered if d.metadata["section"] == FILTER_SECTION]
    print_hits("(b) 사후 필터: 위 top_k에서 파이썬으로 거름", post, "유사도")
    print(f"\n  결과 개수: 사전 필터 {len(pre)}개 vs 사후 필터 {len(post)}개 (요청 k={TOP_K})")

    # ── 2. [하이브리드] dense / sparse / hybrid 1위 비교 ──────────────────────
    # 점수 단위가 모드마다 다르다(비교 불가):
    #   dense = 코사인 유사도, sparse = BM25 점수(IDF 적용, 상한 없음), hybrid = RRF 점수(순위 기반)
    # 주의: langchain-qdrant의 HYBRID는 dense·sparse 각각 prefetch limit=k(=3)로 후보를 받은 뒤 RRF로 합친다.
    #       즉 한쪽 top 3에 없던 문서는 합친 결과에도 들어오지 못한다.
    score_labels = {"dense": "코사인 유사도", "sparse": "BM25 점수", "hybrid": "RRF 점수"}
    print(f"\n[2. 하이브리드] top_k={TOP_K}, 모드별 1위 (점수: {score_labels})")
    top1: dict[tuple[str, str], Document | None] = {}
    for q in HYBRID_QUESTIONS:
        print(f"\n  질문: {q}")
        for mode, store in stores.items():
            hits = store.similarity_search_with_score(q, k=TOP_K)
            # sparse는 질문과 겹치는 토큰이 하나도 없으면 결과가 0개일 수 있다.
            top1[(q, mode)] = hits[0][0] if hits else None
            if hits:
                doc, score = hits[0]
                print(f"    {mode:<6} {score_labels[mode]}={score:.4f}  id={doc.metadata['id']}  {doc.page_content[:50]}")
            else:
                print(f"    {mode:<6} (결과 없음)")

    # ── 3. [요약] 질문 × 모드별 1위가 기대 문장을 포함하는가 ─────────────────
    print("\n[3. 요약] 1위가 기대 문장이면 O, 아니면 X (판정: 문장 안 키워드 포함 여부)")
    print(f"  {'질문':<24}{'기대 키워드':<16}" + "".join(f"{m:<8}" for m in stores))
    for q, keyword in HYBRID_QUESTIONS.items():
        marks = []
        for mode in stores:
            doc = top1[(q, mode)]
            marks.append("O" if doc is not None and keyword in doc.page_content else "X")
        print(f"  {q:<24}{keyword:<16}" + "".join(f"{m:<8}" for m in marks))

    client.close()


if __name__ == "__main__":
    main()
