# Weaviate 기초

> **실행 미검증**: 사용자 결정으로 main.py 실행, Ollama, Docker를 쓰지 않았다. 아래 내용은 py_compile·import, 설치된 라이브러리 소스 확인(inspect), 코드 읽기를 근거로 한다(weaviate-client 4.25.1, langchain-weaviate 0.0.8, llama-index-vector-stores-weaviate 1.8.1). 검색 점수와 결과 예시는 싣지 않는다.

## 개념
Weaviate는 **스키마를 먼저 정의하는** 벡터 DB다. 기본 단위는 다음과 같다.
- **collection**: 같은 스키마를 가진 object의 묶음(RDB의 테이블). 이름은 대문자로 시작한다(`Handbook`).
- **object**: `uuid` + `properties` + `vector`. `id`는 예약어라 원래 id(`"s001"`)는 `source_id` property에 담고, object uuid는 `uuid5(원래 id)`로 만든다.
- **property**: 타입(`TEXT`, `INT` 등)과 **tokenization**(BM25가 글자를 자르는 방식), 그리고 `index_searchable`(BM25 대상 여부), `index_filterable`(필터 대상 여부)을 정한다. 이 예제의 스키마는 다음과 같다.
  - `text` TEXT, `WORD`: 영숫자가 아닌 문자에서 자르고 소문자로 바꾼다. BM25를 거는 유일한 property다.
  - `section`, `source_id` TEXT, `FIELD`, `index_searchable=False`: 값 전체를 토큰 하나로 본다. 정확히 같은 값만 걸리는 필터용이다.
  - `section_no` INT: 스키마 없이 넣으면 auto-schema가 숫자를 실수로 추측한다.
  - 벡터 설정은 vectorizer none(Ollama `bge-m3`로 계산한 벡터를 직접 넣는다)과 HNSW 코사인이다.
- **하이브리드 검색**: BM25(키워드)와 벡터 검색을 DB 안에서 한 번에 하고, 두 점수를 정규화해 `alpha`로 섞는다. `alpha=0`이면 BM25만, `1`이면 벡터만 쓴다. 반환 `score`는 **융합 점수**다. 클수록 가깝지만 한 번의 검색 안에서 정규화한 값이라 다른 질문이나 다른 alpha의 점수와 절대값을 비교하면 안 된다.
- **한국어 BM25의 약점**: `WORD` 토크나이저에는 형태소 분석이 없다. Q2 "SMS 인증을 못 쓰는 이유"는 `[sms, 인증을, 못, 쓰는, 이유]`로 잘린다. `sms`는 s011 "문자 메시지(SMS) 인증은..."과 정확히 겹친다. 하지만 "인증을"과 "인증은"은 조사가 달라 다른 토큰이 된다. 한국어 형태소 토크나이저 `kagome_kr`는 서버 환경 변수 `ENABLE_TOKENIZER_KAGOME_KR=true`를 켜야 쓸 수 있다(이 예제에서는 끔).

```mermaid
flowchart LR
    S["스키마 직접 정의<br/>Handbook: text(WORD) · section/source_id(FIELD) · section_no(INT)"] --> C[(Weaviate collection)]
    J[handbook_sentences.jsonl 37줄] -->|래퍼 + Ollama 임베딩| C
    Q[질문] --> H{"hybrid(alpha)"}
    C --> H
    H -->|"BM25(text) × (1-alpha) + 벡터 × alpha"| R[top 3, 융합 점수]
```

## 실행
루트에서 실행한다. Ollama에 `bge-m3`가 있어야 한다. 데이터는 `storage/03_database__05_weaviate__server/`에 저장된다.
```
docker compose -f 03_database/05_weaviate/shared/docker-compose.yml up -d
PYTHONIOENCODING=utf-8 uv run python 03_database/05_weaviate/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/05_weaviate/llamaindex/main.py
docker compose -f 03_database/05_weaviate/shared/docker-compose.yml down
```
- 서버: `cr.weaviate.io/semitechnologies/weaviate:1.30.0`, 포트는 8080(REST)과 50051(gRPC)이고 익명 접속을 허용한다. 이 이미지 태그가 실제로 받아지는지는 확인하지 않았다.
- 두 구현은 같은 컬렉션 `Handbook`을 쓰고, 시작할 때 지우고 새로 만든다. 하나씩 차례로 실행한다.
- 두 구현 모두 deprecated `vectorizer_config=Configure.Vectorizer.none()`을 쓰므로 Dep024 경고가 날 수 있다. 래퍼가 넣는 '이름 없는 벡터'와 맞추려고 고른 설정이다. 실행할 때 저장이 정상인지 확인한다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 접속 | `weaviate.connect_to_local()` | 같음 |
| 스키마 | `client.collections.create(properties=[Property(...)], vectorizer_config=Configure.Vectorizer.none(), vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE))` | 같음 |
| 입력 단위 | `Document(page_content, metadata)` + `uuids=` | `TextNode(id_=uuid5, text, metadata, excluded_embed_metadata_keys)` |
| 래퍼 | `langchain_weaviate.WeaviateVectorStore(client, index_name, text_key, embedding)` → `add_documents(docs, uuids=)` | `llama_index.vector_stores.weaviate.WeaviateVectorStore(weaviate_client, index_name)` + `StorageContext` + `VectorStoreIndex(nodes)` |
| 벡터 검색 | `store.similarity_search_with_score(q, k=3, alpha=1)` | `index.as_retriever(similarity_top_k=3).retrieve(q)` (래퍼가 alpha=1로 보냄) |
| 하이브리드 | `similarity_search_with_score(q, k=3, alpha=a)` | `as_retriever(vector_store_query_mode="hybrid", alpha=a, vector_store_kwargs={"alpha": a, "query_properties": ["text"]})` |
| 필터 | `filters=Filter.by_property("section").equal(...)` (Weaviate 객체 그대로) | `MetadataFilters(filters=[MetadataFilter(key="section", value=...)])` (래퍼가 번역) |
| 거리 직접 보기 | `collection.query.near_vector(..., return_metadata=MetadataQuery(distance=True))` | (없음) |
| 종료 | `client.close()` (finally) | 같음 |

### 설계 차이
- **검색은 두 래퍼 모두 항상 `collection.query.hybrid()`다.** "벡터 검색"도 alpha=1인 하이브리드로 처리된다. 그래서 두 래퍼 모두 거리 대신 융합 점수를 돌려준다.
  - LangChain은 alpha를 정하지 않는다. 그래서 alpha를 주지 않으면 서버 기본값(BM25와 벡터를 섞음)으로 돈다. 순수 벡터 검색을 하려면 `alpha=1`을 직접 줘야 한다. `similarity_search_with_score` docstring의 "Lower score represents more similarity"는 hybrid score에 맞지 않는 설명이다.
  - LlamaIndex는 모드로 alpha를 정한다. DEFAULT 모드는 alpha=1, HYBRID 모드는 사용자가 준 alpha를 쓴다.
- **kwargs 전달 방식이 다르다.** LangChain은 검색 메서드의 kwargs를 그대로 `hybrid()`에 넘긴다. 그래서 `alpha`, `filters` 같은 Weaviate 인자를 바로 쓸 수 있다. LlamaIndex는 `VectorStoreQuery`라는 DB 중립 객체를 래퍼가 번역하고, DB 전용 인자는 `vector_store_kwargs`로 따로 넘긴다. 이 kwargs가 번역 결과를 마지막에 덮어쓴다.
  - **LlamaIndex 래퍼 1.8.1의 함정**: `alpha = query.alpha or 0.5` 때문에 `alpha=0.0`이 0.5로 바뀐다. 그래서 `vector_store_kwargs={"alpha": 0.0}`로 덮어써야 BM25만으로 검색된다.
- **래퍼가 저장하는 property가 다르다.** LangChain은 `text`와 metadata만 저장한다. LlamaIndex는 여기에 Node 전체 JSON인 `_node_content`, 그리고 `_node_type`, `doc_id`, `ref_doc_id`, `document_id`를 더 넣는다. 이 property들은 Weaviate auto-schema가 검색 가능한 text로 추가한다.
  - 그대로 두면 하이브리드의 BM25가 이 JSON까지 본다. 그래서 LlamaIndex 쪽은 `query_properties=["text"]`로 BM25 대상을 LangChain과 같게 제한했다.
  - LlamaIndex가 metadata의 `doc_id` 키를 내부용으로 덮어쓰기 때문에 원래 id의 이름을 `source_id`로 정했다.
- **스키마 자동 생성.** 컬렉션이 이미 있으면 두 래퍼 모두 그대로 붙는다. 없으면 각자 최소 스키마를 만든다. LangChain은 `text` 하나만, LlamaIndex는 `text`·`ref_doc_id`·`node_info`·`relationships`만 만든다. 나머지 타입은 auto-schema가 추측하므로 `section_no`가 INT인지, `section`이 FIELD인지를 우리가 정할 수 없다. 이것이 스키마를 먼저 직접 만든 이유다.
- **필터 추상화.** LangChain은 Weaviate `Filter` 객체를 그대로 받는다. LlamaIndex는 DB 중립적인 `MetadataFilters`를 받아 스키마 타입에 맞게 Weaviate 필터로 번역한다.

### 실행 결과 비교
실행 미검증이다. 실행하면 다음을 확인한다.
- `[저장]`의 object 수가 두 구현 모두 37인지
- LlamaIndex의 "저장 뒤 property 목록"에 auto-schema가 추가한 `_node_content` 등이 보이는지
- Q2를 alpha 0/0.5/1로 검색했을 때 s011의 순위가 어떻게 바뀌는지. 두 구현의 BM25 범위와 alpha가 같으므로 순위도 같아야 한다.
- Q1에 section 필터를 걸었을 때 결과가 모두 "비밀번호 정책"인지
- (LangChain) near_vector의 코사인 거리와 alpha=1 융합 점수의 의미가 다르다는 점

## 더 공부할 것
- 새 벡터 설정 API `vector_config=Configure.Vectors.self_provided()`(이름 있는 벡터)와 래퍼의 호환성. 이름 있는 벡터를 여러 개 쓰면 한 object에 임베딩을 여러 종류 넣을 수 있다.
- `fusion_type`(relativeScoreFusion과 rankedFusion)에 따른 하이브리드 점수 차이, `kagome_kr` 토크나이저를 켰을 때 한국어 BM25의 변화
- 03_database/07_filter_and_hybrid에서 다른 DB의 하이브리드 검색과 비교하기
- 실무에서는 auto-schema를 끄고(`AUTOSCHEMA_ENABLED=false`) 스키마를 명시적으로 관리하는 편이 안전하다.
