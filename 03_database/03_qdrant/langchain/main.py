"""
[주제] Qdrant 기초 — LangChain (langchain-qdrant)

학습 목표
- Qdrant의 collection, point(id·vector·payload), 거리 함수, payload 인덱스를 이해한다.
- 로컬 모드(QdrantClient(path=...))와 서버 모드(QdrantClient(url=...))가 같은 API라는 것을 본다.
- payload 필터(must/should, match, range)를 qdrant_client.models.Filter로 직접 쓴다.

핵심 개념
- collection: 같은 차원·거리 함수를 쓰는 point의 모음(RDB의 테이블에 해당)
- point: id(정수 또는 UUID) + vector + payload(JSON 메타데이터)
- payload 인덱스: payload 필드로 거르는 속도를 높이는 보조 인덱스(서버 모드에서만 효과)
- QdrantVectorStore: LangChain이 Qdrant 컬렉션을 VectorStore 인터페이스로 감싼 래퍼

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/03_qdrant/langchain/main.py
서버 모드: docker compose -f 03_database/03_qdrant/shared/docker-compose.yml up -d 후
          QDRANT_URL=http://localhost:6333 을 붙여 같은 명령 실행 (종료: ... down)
대응 구현: ../llamaindex/main.py
"""
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
QDRANT_URL = os.getenv("QDRANT_URL")  # 있으면 서버 모드, 없으면 로컬 모드

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
STORAGE_DIR = Path("storage/03_database__03_qdrant__langchain")
COLLECTION = "handbook"
DIM = 1024  # bge-m3 임베딩 차원
TOP_K = 3
QUESTIONS = {
    "Q1": "계정이 잠기면 어떻게 풀어?",
    "Q2": "SMS 인증을 못 쓰는 이유",
    "Q3": "극비 자료는 외부로 보낼 수 있어?",
}


def make_client() -> QdrantClient:
    """로컬/서버 모드를 고르는 유일한 분기. 이후 코드는 두 모드에서 완전히 같다."""
    if QDRANT_URL:
        print(f"[모드] 서버 모드: {QDRANT_URL}")
        return QdrantClient(url=QDRANT_URL)
    print(f"[모드] 로컬 모드(설치 불필요): {STORAGE_DIR}")
    # 로컬 모드는 폴더를 잠그므로 한 프로세스에서 클라이언트를 하나만 만들어 함께 쓴다.
    return QdrantClient(path=str(STORAGE_DIR))


def load_documents() -> tuple[list[Document], list[str]]:
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs = [
        Document(
            page_content=r["text"],
            metadata={"id": r["id"], "section": r["section"], "section_no": r["section_no"]},
        )
        for r in rows
    ]
    # Qdrant point id는 정수나 UUID만 허용한다. "s001" 같은 문자열 id는 그대로 못 쓰므로
    # 결정적 UUID(uuid5)로 바꾸고, 원래 id는 payload(metadata.id)에 남긴다.
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, r["id"])) for r in rows]
    return docs, ids


def print_hits(title: str, hits: list[tuple[Document, float]]) -> None:
    print(f"\n{title}")
    for doc, score in hits:
        m = doc.metadata
        # 컬렉션 거리 함수가 COSINE이므로 Qdrant가 돌려주는 score는 코사인 '유사도'(클수록 가까움)다.
        print(f"  유사도={score:.4f}  id={m['id']}  section={m['section']}  {doc.page_content[:50]}")


def main() -> None:
    client = make_client()
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # ── 1. [컬렉션] handbook(코사인, 1024차원) 생성 후 37개 저장 ──────────────
    # 다시 실행해도 결과가 같도록 기존 컬렉션을 지우고 새로 만든다.
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
    )
    store = QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=emb)
    docs, ids = load_documents()
    store.add_documents(docs, ids=ids)
    print(f"[1. 컬렉션] {COLLECTION}에 {client.count(COLLECTION).count}개 point 저장")

    # LangChain은 payload를 {"page_content": 본문, "metadata": {...}} 구조로 저장한다.
    # 그래서 아래 필터·인덱스의 키가 "section"이 아니라 "metadata.section"이 된다(학습 포인트).
    sample = client.retrieve(COLLECTION, ids=[ids[0]], with_payload=True)[0]
    print(f"  point 예시: id={sample.id}  payload={sample.payload}")

    # ── 2. [검색] 공통 질문 3개 ────────────────────────────────────────────
    print("\n[2. 검색] top_k=3, 점수는 코사인 유사도(클수록 가까움)")
    wrapper_q1_ids: list[str] = []
    for qid, q in QUESTIONS.items():
        hits = store.similarity_search_with_score(q, k=TOP_K)
        print_hits(f"{qid}: {q}", hits)
        if qid == "Q1":
            wrapper_q1_ids = [d.metadata["id"] for d, _ in hits]

    # ── 3. [payload 필터] ─────────────────────────────────────────────────
    # LangChain은 필터를 추상화하지 않고 qdrant_client.models.Filter를 그대로 받는다.
    # (LlamaIndex는 MetadataFilters(FilterOperator...)라는 공통 표현을 Qdrant Filter로 번역한다.)
    # Filter 구조: must(AND) / should(OR) / must_not(NOT) 안에 FieldCondition을 넣는다.
    print("\n[3. payload 필터]")
    section_filter = models.Filter(
        must=[models.FieldCondition(key="metadata.section", match=models.MatchValue(value="비밀번호 정책"))]
    )
    print_hits(
        "Q1 + section == '비밀번호 정책' (must + match)",
        store.similarity_search_with_score(QUESTIONS["Q1"], k=TOP_K, filter=section_filter),
    )
    range_filter = models.Filter(
        must=[models.FieldCondition(key="metadata.section_no", range=models.Range(gte=4))]
    )
    print_hits(
        "Q3 + section_no >= 4 (must + range)",
        store.similarity_search_with_score(QUESTIONS["Q3"], k=TOP_K, filter=range_filter),
    )
    # should 예시는 명세 범위 밖이라 생략: models.Filter(should=[cond_a, cond_b]) 는 a OR b.

    # ── 4. [payload 인덱스] ───────────────────────────────────────────────
    # 인덱스가 없어도 필터는 동작한다(전수 검사). 인덱스는 점이 많을 때 필터를 빠르게 하고,
    # HNSW 탐색 중 필터 조건을 효율적으로 적용하게 해 준다.
    # 로컬 모드: qdrant_client/local/qdrant_local.py의 create_payload_index는 경고만 내고
    # 아무것도 하지 않는다(소스 확인). 그래서 로컬 모드에선 payload_schema가 비어 있을 것이다(실행 미확인).
    client.create_payload_index(COLLECTION, "metadata.section", field_schema=models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION, "metadata.section_no", field_schema=models.PayloadSchemaType.INTEGER)
    info = client.get_collection(COLLECTION)
    print(f"\n[4. payload 인덱스] payload_schema = {info.payload_schema}")

    # ── 5. [원시 클라이언트] 래퍼 없이 query_points로 Q1 검색 ─────────────────
    # 래퍼가 내부에서 하는 일: 질문 임베딩 → query_points → payload를 Document로 변환.
    q1_vector = emb.embed_query(QUESTIONS["Q1"])
    res = client.query_points(COLLECTION, query=q1_vector, limit=TOP_K, with_payload=True)
    print("\n[5. 원시 클라이언트] Q1 (score = 코사인 유사도)")
    raw_q1_ids = []
    for p in res.points:
        meta = p.payload["metadata"]
        raw_q1_ids.append(meta["id"])
        print(f"  유사도={p.score:.4f}  id={meta['id']}  section={meta['section']}  {p.payload['page_content'][:50]}")
    print(f"  래퍼 순서 {wrapper_q1_ids} vs 원시 순서 {raw_q1_ids} → 같은가? {wrapper_q1_ids == raw_q1_ids}")

    client.close()


if __name__ == "__main__":
    main()
