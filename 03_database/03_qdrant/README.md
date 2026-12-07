# Qdrant 기초

> **실행 미검증**: 사용자 결정으로 main.py 실행, Ollama, Docker를 쓰지 않았다. 아래 내용은 py_compile·import, 설치된 라이브러리 소스 확인(inspect), 코드 읽기를 근거로 한다. 검색 점수와 결과 예시는 싣지 않는다.

## 개념
Qdrant는 벡터 검색 전용 DB다. 기본 단위는 다음과 같다.
- **collection**: 같은 차원·거리 함수를 쓰는 point의 묶음(RDB의 테이블). 이 예제는 `handbook`(1024차원, 코사인).
- **point**: `id` + `vector` + `payload`. id는 **양의 정수나 UUID만** 된다. 그래서 `"s001"` 같은 원래 id는 `uuid5`로 항상 같은 UUID로 바꾸고, 원래 id는 payload에 남긴다.
- **거리 함수**: COSINE 컬렉션에서 Qdrant가 돌려주는 `score`는 코사인 **유사도**(클수록 가깝다)다. 거리가 아니다.
- **payload 필터**: `Filter(must=AND, should=OR, must_not=NOT)` 안에 `FieldCondition(match=...)`이나 `FieldCondition(range=...)`를 넣는다.
- **payload 인덱스**: 인덱스가 없어도 필터는 동작한다. 인덱스는 점이 많을 때 필터를 빠르게 하고 HNSW 탐색 중 조건을 효율적으로 적용하게 한다. **로컬 모드에서는 효과가 없다**: `create_payload_index`는 경고만 내고, `get_collection().payload_schema`는 항상 `{}`다(qdrant-client 1.15.1 소스 확인).
- **로컬 모드와 서버 모드**: `QdrantClient(path=...)`(설치 불필요, 파일 저장, 한 폴더를 한 프로세스만 연다)와 `QdrantClient(url=...)`(Docker 서버)는 같은 API다. 두 구현 모두 `make_client()` 한 곳에서만 갈리고 나머지 코드는 같다.

```mermaid
flowchart LR
    J[handbook_sentences.jsonl 37줄] -->|id → uuid5| P["point<br/>(UUID, 1024차원 벡터, payload)"]
    P --> C[(collection handbook<br/>COSINE)]
    Q[질문] -->|임베딩| C
    F["payload 필터<br/>(match / range)"] --> C
    C -->|score = 코사인 유사도| R[top 3]
```

## 실행
루트에서 실행한다. Ollama에 `bge-m3`가 있어야 한다.

로컬 모드(설치 불필요, `storage/03_database__03_qdrant__{library}/`에 저장):
```
PYTHONIOENCODING=utf-8 uv run python 03_database/03_qdrant/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/03_qdrant/llamaindex/main.py
```

서버 모드(Docker, 데이터는 `storage/03_database__03_qdrant__server/`):
```
docker compose -f 03_database/03_qdrant/shared/docker-compose.yml up -d
QDRANT_URL=http://localhost:6333 PYTHONIOENCODING=utf-8 uv run python 03_database/03_qdrant/langchain/main.py
QDRANT_URL=http://localhost:6333 PYTHONIOENCODING=utf-8 uv run python 03_database/03_qdrant/llamaindex/main.py
docker compose -f 03_database/03_qdrant/shared/docker-compose.yml down
```
두 구현이 같은 서버의 같은 컬렉션 이름(`handbook`)을 쓰고 시작할 때 지우고 새로 만든다. 서버 모드에서는 하나씩 차례로 실행한다. 대시보드는 http://localhost:6333/dashboard 에서 볼 수 있다. 이미지 태그(`qdrant/qdrant:v1.15.1`)가 받아지는지는 확인하지 않았다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 클라이언트 | `QdrantClient(path=...)` / `QdrantClient(url=...)` | 같음 |
| 컬렉션 생성 | `client.create_collection(VectorParams(size=1024, distance=COSINE))` | 같음 |
| 입력 단위 | `Document(page_content, metadata)` | `TextNode(id_, text, metadata, excluded_embed_metadata_keys)` |
| point id | `add_documents(docs, ids=uuid5 목록)` | `TextNode(id_=uuid5)` |
| 래퍼 | `langchain_qdrant.QdrantVectorStore(client, collection_name, embedding)` | `llama_index.vector_stores.qdrant.QdrantVectorStore(collection_name, client)` + `StorageContext` + `VectorStoreIndex(nodes)` |
| 검색 | `store.similarity_search_with_score(q, k=3)` | `index.as_retriever(similarity_top_k=3).retrieve(q)` |
| 일치 필터 | `models.Filter(must=[FieldCondition(key="metadata.section", match=MatchValue(...))])` | `MetadataFilters(filters=[MetadataFilter(key="section", value=...)])` |
| 범위 필터 | `FieldCondition(key="metadata.section_no", range=Range(gte=4))` | `MetadataFilter(key="section_no", value=4, operator=FilterOperator.GTE)` |
| payload 인덱스 | `client.create_payload_index("metadata.section", KEYWORD)` 등 | `client.create_payload_index("section", KEYWORD)` 등 |
| 원시 검색 | `client.query_points(query=emb.embed_query(q))` | `client.query_points(query=get_query_embedding(q), using=dense_vector_name or None)` |

### 설계 차이
- **payload 모양이 다르다.** 같은 metadata라도 저장되는 경로가 다르다.
  - LangChain: `{"page_content": 본문, "metadata": {"id", "section", "section_no"}}`. Document 구조를 그대로 중첩한다. 그래서 필터·인덱스 키가 `metadata.section`처럼 점 경로가 된다.
  - LlamaIndex: metadata를 payload **최상위**에 펼치고(`id`, `section`, `section_no`), Node 전체(본문 포함)는 `_node_content` JSON 문자열에, 그 밖에 `_node_type`, `doc_id`, `document_id`, `ref_doc_id`를 넣는다. 키가 그냥 `section`이다. 대신 원시 클라이언트로 본문을 꺼내려면 `_node_content`를 `json.loads`해야 한다.
  - 실무에서 중요한 차이다. 한 라이브러리로 만든 컬렉션을 다른 라이브러리나 원시 클라이언트로 필터할 때 키 경로를 맞춰야 한다.
- **필터 추상화 수준이 다르다.** LangChain `QdrantVectorStore`는 필터를 추상화하지 않고 `qdrant_client.models.Filter`를 그대로 받는다. Qdrant 기능을 전부 쓸 수 있지만 코드가 Qdrant에 묶인다. LlamaIndex는 DB 중립적인 `MetadataFilters`를 받아 래퍼가 Qdrant `Filter`로 번역한다(EQ → `MatchValue`, GTE → `Range(gte=)`, 번역 결과를 `_build_subfilter`로 확인). 다른 벡터 DB로 바꿔도 필터 코드가 남지만, 번역기가 지원하는 연산까지만 쓸 수 있다. OR는 LangChain은 `Filter(should=[...])`, LlamaIndex는 `MetadataFilters(condition=FilterCondition.OR)`다(두 코드 모두 주석으로만 언급).
- **저장 흐름**: LangChain은 벡터 저장소 하나(`store.add_documents`)가 임베딩과 upsert를 한다. LlamaIndex는 `VectorStoreIndex`가 Node를 임베딩하고 `StorageContext`에 연결된 vector store에 넣는다. 검색도 index → retriever를 거친다.
- **임베딩 텍스트**: LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다. 이 구현은 `excluded_embed_metadata_keys`로 모두 빼서 LangChain(본문만 임베딩)과 같은 텍스트를 임베딩하게 맞췄다(37개 모두 일치 확인).
- **컬렉션 생성 책임**: 두 래퍼 모두 컬렉션이 없으면 직접 만들 수 있지만, 이 예제는 "코사인, 1024차원" 설정을 보이려고 `qdrant_client`로 먼저 만들고 래퍼가 이를 그대로 쓰게 했다. 그래서 이름 없는(unnamed) 벡터 하나짜리 컬렉션이 되고, 두 래퍼 모두 벡터 이름을 `""`로 인식한다. LlamaIndex 래퍼가 직접 만들 때 기본으로 생기는 `doc_id` 인덱스는 이 경우 생기지 않는다.

### 실행 결과 비교
실행 미검증이라 결과를 싣지 않는다. 실행 없이 확인한 사실은 다음과 같다.
- 두 구현의 point id(uuid5, `NAMESPACE_URL`, 원래 id 입력) 37개가 완전히 같다. 본문과 metadata도 같다.
- 두 필터는 키 경로(`metadata.section` vs `section`)만 다르고 Qdrant `Filter` 구조는 같다.
- 로컬 모드 4단계의 `payload_schema`는 소스상 `{}`가 나온다. 서버 모드에서만 `section`·`section_no` 인덱스가 보일 것이다.

실행할 때 볼 것:
- 같은 질문에서 두 구현의 top-3 id와 점수가 같은가(같은 텍스트·같은 임베딩 모델·같은 거리 함수이므로 같아야 한다).
- 5단계에서 래퍼 순서와 원시 `query_points` 순서가 같은가(`같은가? True`).
- 로컬 모드와 서버 모드의 2·3단계 결과가 같은가. 37개 규모에서는 서버의 HNSW 근사 검색도 사실상 전수 검색과 같을 것으로 예상하지만 확인이 필요하다.

## 더 공부할 것
- `07_filter_and_hybrid`: should/must_not 조합, 필터와 HNSW의 상호작용, sparse 벡터를 더한 하이브리드 검색.
- 점이 수십만 개 이상일 때 payload 인덱스 유무에 따른 필터 검색 속도 차이(서버 모드에서만 의미 있음).
- named vectors(한 point에 여러 벡터)와 `using=` 인자. 이 예제는 이름 없는 벡터 하나만 쓴다.
- 로컬 모드는 학습·테스트용이다. 폴더 잠금 때문에 여러 프로세스가 같은 저장소를 쓸 수 없고, payload 인덱스도 동작하지 않는다.
