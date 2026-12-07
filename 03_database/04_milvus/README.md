# Milvus

> **실행 미검증**: 사용자 결정으로 main.py 실행, Ollama, Docker를 쓰지 않았다. 아래 내용은 py_compile, 설치된 라이브러리 소스 확인(inspect: langchain-milvus 0.3.3, llama-index-vector-stores-milvus 1.3.0, pymilvus 2.6.18)과 코드 읽기를 근거로 한다. 검색 점수와 결과 예시는 싣지 않는다.

## 개념
Milvus는 대규모 벡터 검색용 DB다. 구성 단위는 다음과 같다.
- **collection**: RDB의 테이블에 해당한다. **schema**(필드 이름·타입)가 고정되고, 벡터 필드(`FLOAT_VECTOR`)는 dim이 정해진다. 이 예제는 1024차원(bge-m3)이다.
- **index**: 벡터 필드에 거는 검색 구조다. 여기서는 두 구현 모두 HNSW(M=16, efConstruction=200)와 COSINE을 쓰고, 검색 때 ef=64를 준다.
- **load**: Milvus는 메모리에 올린(load) 컬렉션만 검색한다. index와 함께 컬렉션을 만들면 자동으로 load된다.
- **partition**: 컬렉션 안의 물리적 구획이다. 모든 컬렉션에는 `_default` partition이 있다. `partition_names`를 주면 그 구획만 훑는다. filter(expr)는 "전체를 대상으로 조건 거르기"이고, partition은 "처음부터 일부만 훑기"다.
- **점수**: metric이 COSINE이면 Milvus가 `distance`라는 이름으로 돌려주는 값은 실제로 코사인 **유사도**(클수록 가깝다)다.
- **consistency_level="Strong"**: 방금 넣은 데이터가 바로 검색되게 한다. 기본값(Bounded)에서는 삽입 직후 검색에서 일부가 빠질 수 있다.

### Milvus Lite와 서버
- `MILVUS_URI`가 `xxx.db` 파일 경로면 pymilvus가 **Milvus Lite**(파일 1개, 별도 서버 없음)로 동작한다. 코드는 같고 URI만 다르다.
- **Milvus Lite는 Windows를 지원하지 않는다(Linux/macOS 전용).** 이 저장소는 Windows 기준이라 기본값은 Docker standalone 서버(`http://localhost:19530`)이고 milvus-lite 패키지도 설치하지 않았다.
- standalone 서버는 컨테이너 3개로 이루어진다. etcd가 메타데이터를, minio가 데이터 파일(객체 저장소)을, milvus가 검색을 맡는다.

```mermaid
flowchart LR
    J[handbook_sentences.jsonl 37줄] -->|임베딩 1회| V[1024차원 벡터]
    V --> C1[("handbook<br/>HNSW + COSINE<br/>(래퍼가 생성)")]
    V --> C2[("handbook_part<br/>(MilvusClient로 생성)")]
    C2 --- E[partition early: section_no 1~3]
    C2 --- L[partition late: section_no 4~6]
    Q[Q1~Q3] --> C1
    F["필터 section == '비밀번호 정책'"] --> C1
    Q3[Q3] -->|"partition_names=['late']"| L
```

## 실행
루트에서 실행한다. Ollama에 `bge-m3`가 있어야 한다.

```
docker compose -f 03_database/04_milvus/shared/docker-compose.yml up -d
PYTHONIOENCODING=utf-8 uv run python 03_database/04_milvus/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/04_milvus/llamaindex/main.py
docker compose -f 03_database/04_milvus/shared/docker-compose.yml down
```

- 데이터는 `storage/03_database__04_milvus__server/`(etcd, minio, milvus)에 쌓인다. 이미지 태그(etcd v3.5.18, minio RELEASE.2024-12-18T13-15-44Z, milvus v2.5.4)가 받아지는지는 확인하지 않았다.
- **두 스크립트는 차례로 실행한다.** 같은 서버에서 같은 컬렉션 이름(`handbook`, `handbook_part`)을 쓰고, 시작할 때 지우고 끝에 drop하므로 동시에 돌리면 서로의 컬렉션을 지운다.
- Lite(Linux/macOS만): `MILVUS_URI=storage/03_database__04_milvus__{langchain|llamaindex}/milvus.db`를 붙여 실행한다. 폴더는 코드가 만든다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 저장소 | `Milvus(connection_args, index_params, search_params, drop_old=True, consistency_level="Strong")` | `MilvusVectorStore(uri, dim, overwrite=True, similarity_metric, index_config, search_config, scalar_field_names/types)` + `StorageContext.from_defaults` + `VectorStoreIndex` |
| 저장(미리 계산한 벡터) | `add_embeddings(texts, embeddings, metadatas, ids)` | `TextNode.embedding`에 넣고 `VectorStoreIndex(nodes, ...)` |
| schema 확인 | `store.client.describe_collection` / `list_indexes` / `describe_index` | `vector_store.client.describe_collection` / `describe_index` / `get_load_state` |
| 검색 | `similarity_search_with_score(q, k=3)` | `index.as_retriever(similarity_top_k=3).retrieve(q)` |
| 필터 | `expr='section == "비밀번호 정책"'` (Milvus 표현식 문자열 그대로) | `MetadataFilters([MetadataFilter(key="section", value=..., operator=FilterOperator.EQ)])` → 래퍼가 표현식으로 변환 |
| partition | pymilvus `MilvusClient`: `create_schema`, `create_partition`, `insert(partition_name=)`, `search(partition_names=)` | 같음(pymilvus `MilvusClient`) |
| 정리 | `client.drop_collection`, `store.drop()` | `raw.drop_collection`, `vector_store.client.drop_collection` |

### 설계 차이
- **schema를 정하는 방식**: LangChain 래퍼는 첫 insert 때 첫 문서의 metadata 키마다 스칼라 필드를 자동으로 만든다(`section` VARCHAR, `section_no` INT64). PK 필드 이름은 `pk`, 벡터는 `vector`다. LlamaIndex 래퍼는 `id`(PK)·`doc_id`·`embedding` 같은 고정 필드를 만든다. `scalar_field_names`로 지정한 메타데이터만 정식 필드가 되고, 나머지는 dynamic field(`$meta`, JSON)에 들어간다. LangChain은 "데이터를 보고 추론", LlamaIndex는 "명시한 것만 정식 필드"다.
- **index 기본값**: LlamaIndex 래퍼의 기본 index는 FLAT(전수 탐색)이라 HNSW를 쓰려면 `index_config`로 지정해야 한다. LangChain 래퍼는 `index_params`를 주지 않으면 AUTOINDEX + L2를 쓴다. 두 구현 모두 HNSW + COSINE을 명시해 조건을 맞췄다.
- **필터 추상화**: LangChain은 Milvus 표현식 문자열을 그대로 넘긴다(DB 문법을 그대로 노출). LlamaIndex는 DB와 무관한 `MetadataFilters` 객체를 받아 각 DB 문법으로 바꾼다(다른 벡터 DB로 바꿔도 필터 코드가 같다).
- **partition**: 두 래퍼 모두 검색 대상 partition을 고르는 인자는 있다(LangChain `partition_names`, LlamaIndex `milvus_partition_names` kwargs). 하지만 이름 있는 partition을 만들고 문서를 골라 넣는 API는 없다. 그래서 두 구현 모두 원시 `MilvusClient`로 내려가고, 이 단계 코드는 사실상 같다. 래퍼가 감싸지 못하는 DB 고유 기능은 원시 클라이언트로 다룬다는 점이 공통 교훈이다.
- **id**: 두 구현 모두 jsonl의 id(s001…)를 PK 값으로 쓴다. 필드 이름만 `pk`(LangChain)와 `id`(LlamaIndex)로 다르다.
- **임베딩 입력**: LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다. `excluded_embed_metadata_keys`로 빼서 LangChain과 같은 문자열을 임베딩하게 했다.

### 실행 결과 비교
실행 미검증이라 결과를 싣지 않는다. 위 [실행](#실행) 절의 명령으로 직접 확인한다. 두 구현의 임베딩 입력, metric, HNSW 파라미터, 검색 ef가 같으므로 [2]~[4]의 top 3 id와 점수는 같게 나올 것으로 예상한다. 다르면 schema 필드 차이가 아니라 임베딩 입력이나 검색 파라미터부터 의심한다.

## 더 공부할 것
- partition key(`is_partition_key=True`, LangChain `partition_key_field`): 값으로 partition을 자동 분배한다. 테넌트가 많을 때 이름 있는 partition 대신 쓴다.
- index 종류 비교: FLAT, IVF_FLAT, HNSW, DiskANN과 검색 파라미터(nprobe, ef)가 recall과 속도에 미치는 영향(03_database/01_index_algorithms와 연결).
- 하이브리드 검색: Milvus 2.5의 BM25 함수 필드와 sparse 벡터(03_database/07_filter_and_hybrid).
- 실무: consistency level 선택(Strong은 느리다), 컬렉션 release로 메모리 관리, standalone과 cluster의 차이.
