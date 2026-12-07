"""
[주제] pgvector — LangChain (langchain-postgres의 PGVector)

학습 목표
- PostgreSQL 확장 pgvector로 일반 테이블과 벡터 검색을 SQL 하나로 함께 쓴다.
- LangChain이 만든 테이블 구조를 information_schema로 들여다본다.
- 래퍼 검색 결과와 직접 쓴 SQL(ORDER BY embedding <=> :q)의 결과가 같은지 비교한다.

핵심 개념
- vector(n): pgvector가 추가하는 컬럼 타입. 차원을 고정해야 HNSW 인덱스를 만들 수 있다.
- <=>: 코사인 거리 연산자(0에 가까울수록 가깝다). <-> 는 L2, <#> 는 음의 내적.
- HNSW 인덱스: 근사 최근접 탐색 그래프. `USING hnsw (embedding vector_cosine_ops)`처럼
  연산자 클래스가 검색에 쓰는 연산자(<=>)와 맞아야 인덱스가 쓰인다.
- PGVector: LangChain이 두 테이블(langchain_pg_collection, langchain_pg_embedding)을
  VectorStore 인터페이스로 감싼 래퍼. 컬렉션은 테이블이 아니라 collection 테이블의 한 행이다.

실행 전: docker compose -f 03_database/06_pgvector/shared/docker-compose.yml up -d (종료: ... down)
실행: PYTHONIOENCODING=utf-8 uv run python 03_database/06_pgvector/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGVector
from sqlalchemy import create_engine, text

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PG_URL = os.getenv("PG_URL", "postgresql+psycopg://study:study-password@localhost:5432/study")

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
COLLECTION = "handbook"
DIM = 1024  # bge-m3 임베딩 차원
TOP_K = 3
HNSW_INDEX = "ix_langchain_pg_embedding_hnsw"
QUESTIONS = {
    "Q1": "계정이 잠기면 어떻게 풀어?",
    "Q2": "SMS 인증을 못 쓰는 이유",
    "Q3": "극비 자료는 외부로 보낼 수 있어?",
}

# 래퍼 없이 직접 쓰는 SQL. 컬렉션이 행으로 구분되므로 collection 테이블과 JOIN해 handbook만 고른다.
# CAST(:q AS vector): 파이썬 리스트 문자열 "[0.1, 0.2, ...]"을 pgvector 타입으로 바꾼다.
RAW_SQL = """
SELECT e.cmetadata->>'id' AS id, e.cmetadata->>'section' AS section, e.document,
       e.embedding <=> CAST(:q AS vector) AS distance
FROM langchain_pg_embedding e
JOIN langchain_pg_collection c ON e.collection_id = c.uuid
WHERE c.name = :collection {extra_where}
ORDER BY e.embedding <=> CAST(:q AS vector)
LIMIT :k
"""


def load_documents() -> tuple[list[Document], list[str]]:
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs = [
        Document(page_content=r["text"], metadata={"id": r["id"], "section": r["section"], "section_no": r["section_no"]})
        for r in rows
    ]
    return docs, [r["id"] for r in rows]


def print_hits(title: str, hits: list[tuple[Document, float]]) -> None:
    print(f"\n{title}")
    for doc, score in hits:
        m = doc.metadata
        # PGVector의 기본 거리 전략은 COSINE이고 score는 <=> 결과 그대로인 코사인 '거리'(작을수록 가까움)다.
        print(f"  거리={score:.4f}  id={m['id']}  section={m['section']}  {doc.page_content[:50]}")


def print_rows(title: str, rows) -> list[str]:
    print(f"\n{title}")
    for r in rows:
        print(f"  거리={r.distance:.4f}  id={r.id}  section={r.section}  {r.document[:50]}")
    return [r.id for r in rows]


def main() -> None:
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    # 엔진 하나를 래퍼와 직접 SQL이 함께 쓴다. PGVector는 문자열 대신 Engine도 받는다.
    engine = create_engine(PG_URL)

    # ---------------------------------------------------------------- 1. 저장
    docs, ids = load_documents()
    store = PGVector(
        embeddings=embeddings,
        connection=engine,
        collection_name=COLLECTION,
        # 차원을 주면 embedding 컬럼이 vector(1024)로 만들어진다. 차원 없는 vector 컬럼에는 HNSW를 못 만든다.
        embedding_length=DIM,
        use_jsonb=True,  # 메타데이터를 JSONB 컬럼(cmetadata)에 저장 → SQL의 ->>, @> 로 거를 수 있다.
        pre_delete_collection=True,  # 다시 실행해도 같은 결과가 나오도록 기존 컬렉션을 지우고 시작
    )
    store.add_documents(docs, ids=ids)
    print(f"[저장] {len(docs)}개 문장 → 컬렉션 '{COLLECTION}'")

    # PGVector는 HNSW 인덱스를 만들어 주지 않는다(메타데이터용 GIN 인덱스만 만든다).
    # 그래서 직접 만든다. 이것이 LlamaIndex(hnsw_kwargs로 생성)와의 차이점이다.
    # 37개뿐이라 플래너는 인덱스 없이 순차 탐색을 고를 수도 있다. 여기서는 만드는 방법을 보는 것이 목적이다.
    with engine.begin() as conn:
        conn.execute(text(
            f"CREATE INDEX IF NOT EXISTS {HNSW_INDEX} ON langchain_pg_embedding "
            "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
        ))
    print(f"[인덱스] {HNSW_INDEX} 생성 (hnsw, vector_cosine_ops, m=16, ef_construction=64)")

    # ---------------------------------------------------------------- 2. 테이블 구조
    with engine.connect() as conn:
        cols = conn.execute(text(
            "SELECT table_name, column_name, data_type, udt_name FROM information_schema.columns "
            "WHERE table_name LIKE 'langchain_pg_%' ORDER BY table_name, ordinal_position"
        )).all()
        print("\n[테이블 구조] information_schema.columns")
        for c in cols:
            # vector 같은 확장 타입은 data_type이 USER-DEFINED로 나오고 실제 이름은 udt_name에 있다.
            print(f"  {c.table_name}.{c.column_name}: {c.data_type} ({c.udt_name})")
        idx = conn.execute(text(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename LIKE 'langchain_pg_%' ORDER BY indexname"
        )).all()
        print("\n[인덱스 목록] pg_indexes")
        for i in idx:
            print(f"  {i.indexname}: {i.indexdef}")

    # ---------------------------------------------------------------- 3. 검색
    results = {qid: store.similarity_search_with_score(q, k=TOP_K) for qid, q in QUESTIONS.items()}
    for qid, q in QUESTIONS.items():
        print_hits(f"[검색] {qid} {q}", results[qid])

    # ---------------------------------------------------------------- 4. 필터
    # filter dict는 MongoDB 비슷한 문법이다. 내부적으로 cmetadata JSONB 조건(WHERE)으로 바뀐다.
    section_filter = {"section": {"$eq": "비밀번호 정책"}}
    print_hits(
        "[필터] Q1 + section == '비밀번호 정책'",
        store.similarity_search_with_score(QUESTIONS["Q1"], k=TOP_K, filter=section_filter),
    )

    # ---------------------------------------------------------------- 5. SQL 직접
    # 래퍼가 쓰는 것과 같은 임베딩 모델로 질문 벡터를 만든 뒤 SQL만으로 검색한다.
    q_vec = str(embeddings.embed_query(QUESTIONS["Q1"]))
    params = {"q": q_vec, "collection": COLLECTION, "k": TOP_K}
    with engine.connect() as conn:
        raw_ids = print_rows(
            "[SQL 직접] Q1 ORDER BY embedding <=> :q LIMIT 3",
            conn.execute(text(RAW_SQL.format(extra_where="")), params).all(),
        )
        # 메타데이터가 JSONB이므로 벡터 정렬과 일반 WHERE 조건을 SQL 한 문장에 섞을 수 있다.
        # ->> 는 JSON 값을 text로 꺼낸다. (@> 를 쓰면 GIN 인덱스 ix_cmetadata_gin을 탈 수 있다)
        print_rows(
            "[SQL 직접 + JSONB 조건] Q1 AND cmetadata->>'section' = '비밀번호 정책'",
            conn.execute(
                text(RAW_SQL.format(extra_where="AND e.cmetadata->>'section' = :section")),
                {**params, "section": "비밀번호 정책"},
            ).all(),
        )
    wrapper_ids = [d.metadata["id"] for d, _ in results["Q1"]]
    print(f"\n[비교] 래퍼 id 순서={wrapper_ids}  SQL id 순서={raw_ids}  일치={wrapper_ids == raw_ids}")

    # ---------------------------------------------------------------- 6. 정리
    # delete_collection은 collection 행만 지우고, embedding 행은 FK ON DELETE CASCADE로 함께 지워진다.
    # 두 테이블 자체는 다른 컬렉션도 쓰는 공용 테이블이라 남긴다. 직접 만든 HNSW 인덱스는 지운다.
    store.delete_collection()
    with engine.begin() as conn:
        conn.execute(text(f"DROP INDEX IF EXISTS {HNSW_INDEX}"))
    print(f"\n[정리] 컬렉션 '{COLLECTION}' 삭제, 인덱스 {HNSW_INDEX} 삭제")


if __name__ == "__main__":
    main()
