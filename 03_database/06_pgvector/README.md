# pgvector (PostgreSQL 벡터 검색)

> **실행 미검증**: 사용자 결정으로 main.py 실행, Ollama, Docker, DB 접속을 하지 않았다. 아래 내용은 py_compile·import, 설치된 라이브러리 소스 확인(inspect, langchain-postgres 0.0.19 / llama-index-vector-stores-postgres 0.10.0), 코드 읽기를 근거로 한다. 검색 점수와 결과 예시는 싣지 않는다.

## 개념
pgvector는 PostgreSQL 확장이다. 벡터 전용 DB를 따로 두지 않고, 이미 쓰는 관계형 DB 안에서 벡터 검색을 한다.
- **`vector(n)` 타입**: 임베딩 하나를 컬럼 한 칸에 담는다. HNSW 인덱스를 만들려면 차원이 고정돼야 한다(`vector(1024)`).
- **거리 연산자**: `<=>` 코사인 거리(0에 가까울수록 가깝다), `<->` L2, `<#>` 음의 내적. 코사인 유사도 = 1 - `<=>` 값.
- **HNSW 인덱스**: `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)`. 연산자 클래스(`vector_cosine_ops`)가 검색에 쓰는 연산자(`<=>`)와 맞아야 인덱스가 쓰인다. 검색 때는 세션 변수 `hnsw.ef_search`(기본 40)로 정확도와 속도를 조절한다.
- **장점**: 메타데이터를 JSONB 컬럼에 두면 `WHERE metadata->>'section' = ...` 같은 일반 조건과 `ORDER BY embedding <=> :q` 벡터 정렬을 SQL 한 문장에 섞을 수 있다. 트랜잭션, 백업, 권한 관리도 Postgres 것을 그대로 쓴다.
- 이 예제는 37행뿐이라 플래너가 HNSW 대신 순차 탐색을 고를 수 있고, 인덱스를 타더라도 ef_search(40)가 행 수보다 커서 사실상 정확 검색이 된다. 인덱스를 **만드는 방법**을 보는 것이 목적이다.

```mermaid
flowchart LR
    J[handbook_sentences.jsonl 37줄] --> W{래퍼}
    W -->|LangChain| T1[(langchain_pg_collection<br/>+ langchain_pg_embedding)]
    W -->|LlamaIndex| T2[(data_handbook)]
    Q[질문 임베딩] -->|"ORDER BY embedding <=> :q LIMIT 3"| T1
    Q -->|"ORDER BY embedding <=> :q LIMIT 3"| T2
    T1 --> R[top 3]
    T2 --> R
```

## 실행
루트에서 실행한다. Ollama에 `bge-m3`가 있어야 한다.
```
docker compose -f 03_database/06_pgvector/shared/docker-compose.yml up -d
PYTHONIOENCODING=utf-8 uv run python 03_database/06_pgvector/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/06_pgvector/llamaindex/main.py
docker compose -f 03_database/06_pgvector/shared/docker-compose.yml down
```
- 이미지 `pgvector/pgvector:0.8.0-pg17`, 포트 5432, 계정 `study` / `study-password`, DB `study`. 데이터는 `storage/03_database__06_pgvector__server/`에 남는다. 이미지 태그가 받아지는지는 확인하지 않았다.
- 접속 문자열은 환경 변수 `PG_URL`(두 구현 같음, 기본 `postgresql+psycopg://study:study-password@localhost:5432/study`). `.env.example`에는 아직 이 줄이 없다.
- 두 구현은 서로 다른 테이블을 쓰므로 같은 DB에서 차례로 실행해도 서로 영향이 없다. 둘 다 시작할 때 이전 데이터를 지우고 끝에 정리한다.
- 주의: 같은 DB에 차원 없이 만든 `langchain_pg_embedding` 테이블이 이미 있으면(다른 예제에서 `embedding_length` 없이 만든 경우) LangChain 쪽 HNSW 생성이 실패한다. 그때는 그 테이블을 지우고 다시 실행한다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 래퍼 | `langchain_postgres.PGVector(embeddings, connection=engine, collection_name="handbook", embedding_length=1024, use_jsonb=True, pre_delete_collection=True)` | `PGVectorStore.from_params(connection_string, async_connection_string, table_name="handbook", embed_dim=1024, use_jsonb=True, hnsw_kwargs=...)` + `StorageContext` + `VectorStoreIndex` |
| 입력 단위 | `Document(page_content, metadata)` + `add_documents(docs, ids=...)` | `TextNode(id_, text, metadata, excluded_embed_metadata_keys)` |
| 만들어지는 테이블 | 공용 테이블 2개: `langchain_pg_collection`, `langchain_pg_embedding` | 전용 테이블 1개: `data_handbook` (`data_` 접두사 자동) |
| 원래 id("s001") 위치 | `langchain_pg_embedding.id`, `cmetadata->>'id'` | `node_id` 컬럼 |
| 메타데이터 컬럼 | `cmetadata` (JSONB, GIN 인덱스 `ix_cmetadata_gin` 자동) | `metadata_` (JSONB, LlamaIndex 내부 키 `_node_content` 등도 함께) |
| HNSW 인덱스 | 래퍼에 옵션 없음 → `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)` 직접 실행 | `hnsw_kwargs={"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": 40, "hnsw_dist_method": "vector_cosine_ops"}` → 첫 add 때 래퍼가 생성 |
| ef_search | 설정하지 않음(pgvector 기본 40) | 검색마다 `SET hnsw.ef_search = 40` |
| 검색 | `store.similarity_search_with_score(q, k=3)` | `index.as_retriever(similarity_top_k=3).retrieve(q)` |
| 점수 | 코사인 **거리**(`<=>` 값 그대로, 작을수록 가까움) | 코사인 **유사도** = 1 - 거리(클수록 가까움) |
| 필터 | `filter={"section": {"$eq": "비밀번호 정책"}}` | `MetadataFilters(filters=[MetadataFilter(key="section", value="비밀번호 정책")])` |
| SQL 직접 | `sqlalchemy.text` + collection 테이블 JOIN + `ORDER BY e.embedding <=> CAST(:q AS vector) LIMIT :k` | `sqlalchemy.text` + `ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k` |
| 정리 | `store.delete_collection()`(embedding 행은 FK CASCADE로 삭제) + `DROP INDEX` | `DROP TABLE IF EXISTS data_handbook` |

### 설계 차이
- **컬렉션을 무엇으로 표현하나.** LangChain은 모든 컬렉션이 테이블 2개를 함께 쓰고, 컬렉션은 `langchain_pg_collection`의 **한 행**이다. 그래서 SQL을 직접 쓸 때 collection 테이블과 JOIN해 `c.name = 'handbook'`으로 범위를 좁혀야 하고, 정리할 때도 테이블을 DROP하지 않고 컬렉션 행만 지운다. LlamaIndex는 `table_name`마다 **테이블 하나**(`data_{table_name}`)를 만든다. SQL이 단순하고 정리도 DROP TABLE 한 줄이지만, 컬렉션이 늘면 테이블도 는다.
- **인덱스를 누가 책임지나.** LangChain `PGVector`는 테이블과 메타데이터 GIN 인덱스까지만 만들고 벡터 인덱스는 사용자 몫으로 남긴다. 대신 `embedding_length`로 차원을 고정해야 HNSW를 만들 수 있다. LlamaIndex는 `hnsw_kwargs`로 인덱스 생성과 검색 시 `ef_search` 설정까지 래퍼가 맡는다. `hnsw_kwargs`에 `hnsw_ef_search`가 빠지면 검색 때 KeyError가 나고, 래퍼가 dict에서 m·ef_construction을 꺼내(pop) 쓰므로 dict를 재사용하면 안 된다.
- **점수 관례가 반대다.** 같은 `<=>` 값을 LangChain은 거리로, LlamaIndex는 `1 - 거리`인 유사도로 돌려준다. 두 출력의 숫자를 나란히 볼 때 크고 작음의 의미가 반대라는 점을 기억한다. SQL 직접 단계는 두 구현 모두 거리로 출력한다.
- **필터 추상화.** LangChain은 MongoDB 비슷한 dict(`$eq`, `$in` 등)를 받아 `cmetadata` JSONB 조건으로 바꾼다. LlamaIndex는 DB 중립적인 `MetadataFilters`를 `metadata_->>'section' = '...'`로 번역한다. 이 버전(0.10.0)은 필터 값을 바인드 변수가 아니라 문자열로 SQL에 끼워 넣으므로 사용자 입력을 필터 값으로 쓸 때 주의한다.
- **SQL로 내려가면 둘은 같다.** 래퍼가 무엇이든 결국 `ORDER BY embedding <=> :q LIMIT k`이고, 메타데이터가 JSONB라 `WHERE ...->>'section' = :section`을 같은 문장에 더할 수 있다. 이것이 pgvector를 쓰는 가장 큰 이유다.

### 실행 결과 비교
실행하지 않았다(사용자 결정). 실행하면 다음을 확인한다.
- 2단계: `embedding` 컬럼의 `data_type`이 `USER-DEFINED`, `udt_name`이 `vector`로 나오는지, `pg_indexes`에 hnsw 인덱스 정의가 보이는지.
- 3·5단계: 두 구현 모두 마지막에 Q1의 래퍼 id 순서와 SQL 직접 id 순서가 같은지(`일치=True` / `같은가? True`)를 출력한다. 같은 모델, 같은 본문, 같은 코사인 거리라 두 라이브러리의 id 순서도 같아야 하고, LangChain 거리와 LlamaIndex 유사도의 합은 1에 가까워야 한다.
- 4단계: 결과가 모두 `비밀번호 정책` 섹션인지.

## 더 공부할 것
- 행이 많아졌을 때 `EXPLAIN ANALYZE`로 HNSW 인덱스를 타는지, `hnsw.ef_search`를 바꾸면 결과와 속도가 어떻게 달라지는지.
- HNSW + WHERE 조건: 인덱스 탐색 후에 조건을 거르므로 조건이 까다로우면 k개보다 적게 나올 수 있다. pgvector 0.8의 반복 인덱스 스캔(`hnsw.iterative_scan`)으로 보완한다.
- IVFFlat 인덱스(`lists`, `ivfflat.probes`), `halfvec`(절반 정밀도로 메모리 절약).
- 다음 주제 `07_filter_and_hybrid`: 메타데이터 필터와 키워드+벡터 하이브리드 검색.
