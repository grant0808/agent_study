# 벡터 DB 벤치마크 (FAISS, Chroma, Qdrant 로컬, LanceDB)

> **실행 미검증**: 사용자 결정으로 `main.py`와 `bench_data.py`를 실행하지 않았다. 아래 내용은 py_compile, 설치된 라이브러리 소스 확인(inspect), 코드 읽기를 근거로 한다. 측정 수치와 결과 예시는 싣지 않는다.

## 개념
같은 벡터를 여러 벡터 DB에 넣고 세 가지를 잰다.
- **인덱싱 시간**: `add` 호출 전체에 걸린 시간. 클라이언트·컬렉션·인덱스 객체 생성은 시간 밖이다(예외는 아래 "주의" 참고).
- **검색 지연 p50·p95**: 질문 하나씩 검색한 시간의 중앙값과 95번째 분위수(ms). 평균은 튀는 값 하나에 흔들린다. p50은 보통 속도, p95는 "느릴 때" 속도다.
- **recall@10**: 검색 top-10 중 정답(numpy 전수 내적 top-10)과 겹치는 비율. 근사 검색이 얼마나 정확한지를 본다.

측정할 때 주의할 점:
- **임베딩 분리**: 임베딩 모델을 부르지 않는다. `shared/bench_data.py`가 합성 벡터(시드 42, 가우시안 군집 50개, N=20,000, d=128, 질문 200개, 정규화)를 만들고, 세 스크립트가 이것을 import한다. 임베딩 시간이 섞이면 DB 차이가 묻힌다.
- **워밍업**: 처음 몇 번의 검색은 파일 로딩·캐시 때문에 느리다. 질문 10개로 먼저 검색해 결과를 버린다.
- **반복**: 질문 200개를 한 개씩 재고 분위수로 본다. 배치 검색이 아니라 서비스에서 질문 하나를 받는 상황의 지연이다.

같은 측정을 원시 클라이언트(`shared/`)와 두 래퍼(`langchain/`, `llamaindex/`)로 하고, 같은 DB 줄끼리 빼서 **래퍼 오버헤드**를 본다.

```mermaid
flowchart LR
    B[bench_data.make_data<br/>합성 벡터 + 정답 top-10] --> S[shared<br/>원시 클라이언트]
    B --> L[langchain<br/>VectorStore 래퍼]
    B --> I[llamaindex<br/>VectorStore 래퍼]
    S & L & I --> T["같은 표<br/>DB | 인덱싱(s) | p50(ms) | p95(ms) | recall@10"]
    T --> O[래퍼 - 원시 = 래퍼 오버헤드]
```

### DB별 설정 (세 스크립트 공통)
| DB | 모드 | 검색 알고리즘 | 거리 |
| --- | --- | --- | --- |
| FAISS | 메모리 | HNSW (`IndexHNSWFlat`, M=32, efSearch=64) | 내적 |
| Chroma | 로컬 persistent | HNSW (Chroma 기본 파라미터) | `ip` |
| Qdrant | 로컬 모드 `QdrantClient(path=...)` | **전수 탐색** | `DOT` |
| LanceDB | 파일 | **전수 탐색** (인덱스를 만들지 않음) | 원시 `dot`, 래퍼 둘은 `l2` |

### 주의: 결과를 같은 선상에서 비교하면 안 되는 것
- **Qdrant 로컬 모드와 LanceDB(인덱스 없음)는 전수 탐색이다.** recall@10이 1.0 근처로 나오고, 지연은 N에 비례해 커진다. HNSW인 FAISS·Chroma와 recall·지연을 바로 비교하면 "Qdrant가 더 정확하다"처럼 잘못 읽게 된다. 먼저 어떤 알고리즘으로 찾았는지를 맞춰야 공정하다. Qdrant 서버 모드는 HNSW를 쓰므로 숫자가 크게 다르다.
- **LanceDB 거리**: 래퍼 둘은 거리를 지정할 수단이 없어 l2로 검색한다. LangChain `LanceDB`는 `distance` 인자를 저장만 하고 검색에 쓰지 않는다. 벡터가 정규화돼 있고 전수 탐색이라 순위는 내적과 같다.
- **LanceDB 테이블 생성 시간**: 두 래퍼 모두 첫 add에서 `create_table`을 부른다. 그래서 래퍼의 LanceDB 인덱싱 시간에는 테이블 생성이 들어간다. 원시(shared)는 빈 테이블을 스키마로 먼저 만들고 `add`만 잰다.
- **배치 크기**: Chroma는 세 스크립트 모두 `client.get_max_batch_size()` 단위로 나눠 넣는다. Qdrant upsert는 원시 256개, 래퍼 둘은 기본값 64개다. 래퍼 기본 동작의 비용을 보려는 의도다.

## 실행
루트에서 실행한다. Ollama·Docker는 필요 없다.
```
PYTHONIOENCODING=utf-8 uv run python 03_database/08_vector_db_benchmark/shared/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/08_vector_db_benchmark/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/08_vector_db_benchmark/llamaindex/main.py
```
- 크기 변경: `N=10000 D=64`를 앞에 붙인다(`N_QUERIES`도 가능).
- 저장: `storage/03_database__08_vector_db_benchmark__{shared|langchain|llamaindex}/{db}/`. 시작할 때 지우고 새로 만든다.
- 서버 DB로 확장: 클라이언트 생성 한 줄만 바꾼다. 예: `QdrantClient(url="http://localhost:6333")`, `chromadb.HttpClient(host="localhost", port=8000)`. 이 주제에는 docker-compose가 없다. 서버 띄우기는 `03_qdrant` 등 각 DB 주제를 참고한다.

## 두 라이브러리 비교
| 단계 | 원시 (shared) | LangChain | LlamaIndex |
| --- | --- | --- | --- |
| 데이터 단위 | numpy 배열, 정수 id | 텍스트 `"i"` + `PrecomputedEmbeddings`(직접 구현) | `TextNode(id_=UUID(int=i), embedding=v)` |
| FAISS | `IndexHNSWFlat` + `index.add` | `FAISS(index=IndexHNSWFlat, docstore=InMemoryDocstore(), distance_strategy=MAX_INNER_PRODUCT)` + `add_embeddings` | `FaissVectorStore(faiss_index=IndexHNSWFlat)` + `add(nodes)` |
| Chroma | `create_collection(configuration=ip)` + `col.add` | `Chroma(client=, collection_configuration=ip)` + `add_texts` | `get_or_create_collection(configuration=ip)` → `ChromaVectorStore(chroma_collection=)` |
| Qdrant | `create_collection(DOT)` + `upload_collection` | 원시로 컬렉션 생성 → `QdrantVectorStore(distance=DOT, validate_collection_config=False)` + `add_texts` | 원시로 `text-dense` 이름 컬렉션 생성 → `QdrantVectorStore(collection_name, client)` + `add` |
| LanceDB | `create_table(schema)` + `tbl.add(Arrow 표)` | `LanceDB(uri, embedding, mode="overwrite")` + `add_texts` | `LanceDBVectorStore(uri, mode="overwrite")` + `add` |
| 벡터로 검색 | 각 클라이언트의 search/query | `similarity_search_by_vector(q, k=10)` | `query(VectorStoreQuery(query_embedding=q, similarity_top_k=10))` |
| 결과 → 정수 id | 그대로 / `int(str)` | `int(doc.page_content)` | FAISS는 `int(id)`(FAISS 내부 순번), 나머지는 `UUID(id).int` |

### 설계 차이
- **벡터를 넣는 방법이 다르다.** LangChain `VectorStore`의 기본 입구는 `add_texts`다. "텍스트를 받아 래퍼가 임베딩한다"는 것이 전제다. 그래서 미리 계산한 벡터를 넣으려면 텍스트 → 벡터 조회만 하는 `Embeddings`를 직접 만들어 끼워야 한다. FAISS만 `add_embeddings`로 벡터를 바로 받는다. LlamaIndex는 `TextNode.embedding`에 벡터를 담아 `add(nodes)`로 넘긴다. 임베딩은 Node의 속성이고, VectorStore는 이미 임베딩된 Node를 저장만 한다.
- **임베딩 객체를 쓰는 방식**: LangChain Qdrant 래퍼는 생성자에서 `embed_documents(["dummy_text"])`로 컬렉션 차원을 검사한다. 조회 전용 임베딩은 이 호출을 처리할 수 없어서 `validate_collection_config=False`로 검사를 껐다. 래퍼가 "임베딩 모델이 항상 있다"고 가정한다는 것을 보여 준다.
- **id 모델**: LangChain은 Document 본문(`page_content`)으로 원래 번호를 되찾는다. LlamaIndex는 `node_id`를 DB id로 그대로 쓴다. 그런데 Qdrant id는 정수나 UUID만 받으므로 `UUID(int=i)`를 쓴다. `FaissVectorStore`는 node_id를 보관하지 않고 FAISS 내부 순번을 돌려준다. 이 순번을 node로 되돌리는 일은 상위 Index(docstore)가 맡는다.
- **래퍼가 더하는 일**(소스에서 확인한 것. 수치는 미검증):
  - LlamaIndex: Chroma·Qdrant·LanceDB에 노드 JSON(`_node_content`)을 메타데이터로 함께 저장하고, 검색 결과를 TextNode로 다시 만든다. `FaissVectorStore.add`는 노드를 1개씩 `index.add`한다. LanceDB 검색은 `to_pandas()`를 거친다.
  - LangChain: 검색 결과마다 `Document`를 만든다. Chroma·Qdrant는 본문을 함께 읽어 온다. 원시 Chroma는 `include=[]`로 id만 받는다.
  - 두 래퍼 공통: 질문 벡터를 `list[float]`로 받는다. 변환은 측정 밖에서 한 번만 한다.
- **컬렉션 생성 책임**: 두 래퍼 모두 컬렉션이 없으면 직접 만들 수 있다. 하지만 기본 거리(Qdrant COSINE, Chroma l2)가 원시 설정과 다르고 생성 시간이 add 시간에 섞인다. 그래서 Qdrant와 Chroma는 원시 클라이언트 설정으로 먼저 만들고 래퍼가 기존 컬렉션을 쓰게 했다. LlamaIndex Qdrant 래퍼는 기존 컬렉션의 벡터 이름이 `text-dense`면 새 형식으로, 이름 없는 벡터면 옛(legacy) 형식으로 인식한다.

### 실행 결과 비교
실행 미검증이라 결과를 싣지 않는다. 세 스크립트의 요약 표는 머리글과 서식이 글자 단위로 같다(`DB | 인덱싱(s) | p50(ms) | p95(ms) | recall@10`, `.2f/.3f/.3f/.3f`). 같은 DB 줄끼리 바로 뺄 수 있다.

실행할 때 볼 것:
- recall@10: 세 스크립트에서 같은 DB의 값이 같은가. 같은 알고리즘과 같은 데이터라 같아야 한다. FAISS·Chroma HNSW는 그래프가 add 순서에 따라 달라질 수 있어 약간 다를 수 있다. Qdrant 로컬·LanceDB는 1.0 근처여야 한다.
- 래퍼 오버헤드: (래퍼 p50 − 원시 p50)이 DB마다 얼마인가. 결과를 Document/TextNode로 만드는 비용은 DB 검색이 빠를수록(FAISS) 상대적으로 크게 보인다.
- 인덱싱 시간: LlamaIndex FAISS(1개씩 add)와 Qdrant(64개 배치)가 원시보다 얼마나 느린가. LanceDB 래퍼에는 테이블 생성이 포함돼 있다.
- N을 늘리면(`N=100000`) 전수 탐색 DB(Qdrant 로컬·LanceDB)의 지연이 N에 비례해 커지는가.

## 더 공부할 것
- LanceDB에 `create_index`(IVF_PQ 등)를 만들고 Qdrant 서버 모드(HNSW)로 바꿔, 네 DB 모두 근사 검색인 상태에서 다시 비교하기.
- HNSW 파라미터(efSearch, M, ef_construction)를 바꿔 recall–지연 곡선 그리기(`01_index_algorithms` 참고).
- 필터를 건 검색의 지연(`07_filter_and_hybrid`). 실무 벤치마크는 필터·동시 요청·디스크 캐시 상태까지 맞춰야 의미가 있다.
- 합성 벡터 대신 실제 임베딩(bge-m3, 1024차원)으로 바꿨을 때 차원 증가가 지연에 주는 영향.
