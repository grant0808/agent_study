"""
[주제] pgvector (PostgreSQL 벡터 검색) — LlamaIndex

학습 목표
- PostgreSQL 확장 pgvector로 "일반 테이블 + 벡터 검색"을 SQL 하나로 함께 쓰는 방법을 익힌다.
  (vector 타입, <=> 코사인 거리 연산자, HNSW 인덱스)
- LlamaIndex PGVectorStore가 만든 테이블 구조를 SQL(information_schema)로 들여다본다.
- 래퍼 검색 결과와 직접 쓴 SQL 결과가 같은지 비교한다.

핵심 개념
- vector(1024): pgvector가 추가한 컬럼 타입. 임베딩 하나를 한 칸에 담는다.
- <=>: 코사인 "거리" 연산자(0에 가까울수록 비슷하다). 유사도 = 1 - 거리.
- HNSW 인덱스: 근사 최근접 탐색용 그래프 인덱스. m(이웃 수)·ef_construction(구축 시 후보 수)으로 만들고,
  검색 때는 세션 변수 hnsw.ef_search(탐색 후보 수)로 정확도/속도를 조절한다.
- LlamaIndex PGVectorStore: Node(LlamaIndex의 텍스트 조각 단위)를 테이블 한 행으로 바꿔 저장·검색하는 래퍼.
  table_name="handbook"을 주면 실제 테이블 이름은 접두사가 붙은 "data_handbook"이 된다.

서버 준비(루트에서)
- 시작: docker compose -f 03_database/06_pgvector/shared/docker-compose.yml up -d
- 종료: docker compose -f 03_database/06_pgvector/shared/docker-compose.yml down
- 접속 문자열: 환경 변수 PG_URL (기본 postgresql+psycopg://study:study-password@localhost:5432/study)

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/06_pgvector/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import json
import os
from pathlib import Path

import sqlalchemy
from dotenv import load_dotenv
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PG_URL = os.getenv("PG_URL", "postgresql+psycopg://study:study-password@localhost:5432/study")

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
TABLE_NAME = "handbook"
REAL_TABLE = f"data_{TABLE_NAME}"  # PGVectorStore가 table_name 앞에 "data_"를 붙인다(설치 버전 0.10.0 소스 확인)
EMBED_DIM = 1024  # bge-m3
TOP_K = 3
QUESTIONS = {
    "Q1": "계정이 잠기면 어떻게 풀어?",
    "Q2": "SMS 인증을 못 쓰는 이유",
    "Q3": "극비 자료는 외부로 보낼 수 있어?",
}


def load_nodes() -> list[TextNode]:
    """jsonl 한 줄 = TextNode 하나 = 테이블 한 행."""
    nodes = []
    for line in DATA_PATH.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        nodes.append(
            TextNode(
                # Postgres의 node_id 컬럼은 VARCHAR라 "s001"을 그대로 쓸 수 있다(Qdrant처럼 UUID로 바꿀 필요 없음).
                id_=rec["id"],
                text=rec["text"],
                metadata={"section": rec["section"], "section_no": rec["section_no"]},
                # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다.
                # LangChain(본문만 임베딩)과 점수를 맞추려고 metadata를 임베딩에서 뺀다.
                excluded_embed_metadata_keys=["section", "section_no"],
                excluded_llm_metadata_keys=["section", "section_no"],
            )
        )
    return nodes


def show(title: str, results) -> list[str]:
    """래퍼 검색 결과 출력. LlamaIndex PGVectorStore의 score는 '유사도' = 1 - 코사인 거리(클수록 가깝다)."""
    print(f"\n{title}")
    ids = []
    for r in results:
        ids.append(r.node.node_id)
        print(f"  유사도={r.score:.4f}  id={r.node.node_id}  [{r.node.metadata['section']}]  {r.node.get_content()[:50]}")
    return ids


def main() -> None:
    # 1) 임베딩 모델. 검색만 하므로 LLM은 쓰지 않는다(None이 아니면 기본값 OpenAI를 찾는다).
    Settings.llm = None
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 래퍼 없이 SQL을 직접 쓸 때 사용할 SQLAlchemy 엔진(2·5·6단계).
    engine = sqlalchemy.create_engine(PG_URL)
    # 다시 실행해도 결과가 같도록 이전 실행의 테이블을 지운다.
    # PGVectorStore는 테이블이 있으면 그대로 두고 행을 추가하므로, 지우지 않으면 같은 문장이 두 번 들어간다.
    with engine.begin() as conn:
        conn.execute(sqlalchemy.text(f"DROP TABLE IF EXISTS {REAL_TABLE}"))

    # ---------------------------------------------------------------
    # [1단계] 저장
    # ---------------------------------------------------------------
    # from_params는 동기 접속 문자열과 비동기(asyncpg) 접속 문자열을 따로 받는다.
    # 같은 PG_URL에서 드라이버 부분만 바꿔 넘긴다. 비동기 엔진은 만들기만 하고 이 예제에서는 쓰지 않는다.
    url = sqlalchemy.engine.make_url(PG_URL)
    vector_store = PGVectorStore.from_params(
        connection_string=url.render_as_string(hide_password=False),
        async_connection_string=url.set(drivername="postgresql+asyncpg").render_as_string(hide_password=False),
        table_name=TABLE_NAME,
        embed_dim=EMBED_DIM,
        # metadata_ 컬럼을 JSON 대신 JSONB로. JSONB는 이진 형식이라 ->> 조회·인덱스가 빠르다(LangChain use_jsonb=True와 맞춤).
        use_jsonb=True,
        # 첫 add 때 CREATE INDEX ... USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64)를 실행한다.
        # hnsw_ef_search는 검색할 때마다 SET hnsw.ef_search로 쓰이므로 반드시 넣어야 한다(없으면 검색 시 KeyError).
        # 주의: 래퍼가 이 dict에서 m·ef_construction을 pop하므로 재사용하지 말고 매번 새 dict를 넘긴다.
        hnsw_kwargs={
            "hnsw_m": 16,
            "hnsw_ef_construction": 64,
            "hnsw_ef_search": 40,
            "hnsw_dist_method": "vector_cosine_ops",  # 코사인 거리(<=>)용 연산자 클래스
        },
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    # VectorStoreIndex가 각 Node를 임베딩한 뒤 vector_store.add()로 INSERT한다.
    # 첫 add에서 래퍼가 CREATE EXTENSION vector → CREATE TABLE → CREATE INDEX(HNSW)를 차례로 실행한다.
    index = VectorStoreIndex(load_nodes(), storage_context=storage_context)
    with engine.connect() as conn:
        count = conn.execute(sqlalchemy.text(f"SELECT count(*) FROM {REAL_TABLE}")).scalar()
    print(f"[1] 테이블 '{REAL_TABLE}' 저장 완료: {count}행")

    # ---------------------------------------------------------------
    # [2단계] 라이브러리가 만든 테이블 구조
    # ---------------------------------------------------------------
    with engine.connect() as conn:
        cols = conn.execute(
            sqlalchemy.text(
                "SELECT column_name, data_type, udt_name FROM information_schema.columns "
                "WHERE table_name = :t ORDER BY ordinal_position"
            ),
            {"t": REAL_TABLE},
        ).all()
        # HNSW 인덱스가 실제로 만들어졌는지 인덱스 정의(SQL)로 확인한다.
        idx = conn.execute(
            sqlalchemy.text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = :t"), {"t": REAL_TABLE}
        ).all()
    print(f"\n[2] information_schema.columns ({REAL_TABLE})")
    for name, dtype, udt in cols:
        # vector 같은 확장 타입은 data_type이 USER-DEFINED로 나오고 실제 이름은 udt_name에 있다.
        print(f"  {name:<12} {dtype:<20} ({udt})")
    print("    인덱스:")
    for name, ddl in idx:
        print(f"  {name}: {ddl}")
    # 예상 구조: id(BIGINT 자동 증가) / text / metadata_(JSONB) / node_id(VARCHAR) / embedding(vector)
    # metadata_ 안에는 section·section_no와 함께 LlamaIndex 내부용 _node_content·_node_type·doc_id 등이 들어간다.

    # ---------------------------------------------------------------
    # [3단계] 공통 질문 검색
    # ---------------------------------------------------------------
    # 내부적으로 SELECT ..., embedding <=> :q AS distance ... ORDER BY distance LIMIT 3 를 만든다.
    retriever = index.as_retriever(similarity_top_k=TOP_K)
    wrapper_q1_ids = []
    for qid, q in QUESTIONS.items():
        ids = show(f"[3] {qid} {q}", retriever.retrieve(q))
        if qid == "Q1":
            wrapper_q1_ids = ids

    # ---------------------------------------------------------------
    # [4단계] 메타데이터 필터
    # ---------------------------------------------------------------
    # DB 중립적인 MetadataFilters를 PGVectorStore가 WHERE metadata_->>'section' = '비밀번호 정책' 으로 번역한다.
    # 참고: 이 버전은 값을 바인드 변수가 아니라 문자열로 SQL에 끼워 넣는다. 사용자 입력을 필터 값으로 쓸 때는 주의.
    f_section = MetadataFilters(filters=[MetadataFilter(key="section", value="비밀번호 정책")])
    show(
        '[4] Q1 + 필터 section == "비밀번호 정책"',
        index.as_retriever(similarity_top_k=TOP_K, filters=f_section).retrieve(QUESTIONS["Q1"]),
    )

    # ---------------------------------------------------------------
    # [5단계] 래퍼 없이 SQL 직접
    # ---------------------------------------------------------------
    # 래퍼가 하던 일(질문 임베딩 → SQL 실행 → 행에서 결과 복원)을 손으로 한다.
    # 벡터는 '[0.1,0.2,...]' 문자열로 넘기고 CAST(... AS vector)로 바꾼다.
    # (':q::vector'라고 쓰면 SQLAlchemy가 '::'를 바인드 변수로 오해할 수 있어 CAST를 쓴다.)
    q_vec = str(Settings.embed_model.get_query_embedding(QUESTIONS["Q1"]))
    sql_plain = sqlalchemy.text(
        f"SELECT node_id, metadata_->>'section' AS section, text, embedding <=> CAST(:q AS vector) AS distance "
        f"FROM {REAL_TABLE} ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"
    )
    # metadata_가 JSONB 컬럼이므로 ->> 로 값을 꺼내 일반 WHERE 조건과 벡터 정렬을 한 SQL에 섞을 수 있다.
    # 이것이 pgvector의 장점: 관계형 조건 + 벡터 검색을 DB 하나, 쿼리 하나로.
    sql_filtered = sqlalchemy.text(
        f"SELECT node_id, metadata_->>'section' AS section, text, embedding <=> CAST(:q AS vector) AS distance "
        f"FROM {REAL_TABLE} WHERE metadata_->>'section' = :section "
        f"ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"
    )
    with engine.connect() as conn:
        plain = conn.execute(sql_plain, {"q": q_vec, "k": TOP_K}).all()
        filtered = conn.execute(sql_filtered, {"q": q_vec, "k": TOP_K, "section": "비밀번호 정책"}).all()

    print(f"\n[5] SQL 직접: Q1 {QUESTIONS['Q1']}  (점수는 '코사인 거리', 작을수록 가깝다)")
    for row in plain:
        print(f"  거리={row.distance:.4f}  id={row.node_id}  [{row.section}]  {row.text[:50]}")
    raw_ids = [row.node_id for row in plain]
    print(f"    래퍼 id 순서: {wrapper_q1_ids}")
    print(f"    SQL  id 순서: {raw_ids}")
    print(f"    같은가? {wrapper_q1_ids == raw_ids}  (래퍼 유사도 = 1 - SQL 거리)")
    # 행이 37개뿐이라 Postgres 플래너가 HNSW 대신 전체 스캔을 고를 수 있다. 어느 쪽이든 결과 순서는 같아야 한다.

    print(f"\n[5] SQL 직접 + JSONB 조건: Q1 + WHERE metadata_->>'section' = '비밀번호 정책'")
    for row in filtered:
        print(f"  거리={row.distance:.4f}  id={row.node_id}  [{row.section}]  {row.text[:50]}")

    # ---------------------------------------------------------------
    # [6단계] 정리
    # ---------------------------------------------------------------
    # vector_store.clear()는 행만 지우고 테이블은 남긴다. 학습용 테이블을 통째로 지우려고 DROP을 직접 쓴다.
    with engine.begin() as conn:
        conn.execute(sqlalchemy.text(f"DROP TABLE IF EXISTS {REAL_TABLE}"))
    print(f"\n[6] 테이블 '{REAL_TABLE}' 삭제 완료")
    engine.dispose()
    vector_store.client.dispose()  # 래퍼의 동기 엔진(접속 풀) 정리


if __name__ == "__main__":
    main()
