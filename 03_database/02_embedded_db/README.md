# 임베디드 벡터 DB — Chroma, FAISS, LanceDB

## 개념
서버를 띄우지 않고 파이썬 프로세스 안에서 파일(또는 메모리)로 쓰는 벡터 DB다. 학습이나 작은 서비스에서는 이걸로 충분하다. 세 DB는 같은 "벡터 + 본문 + 메타데이터" 데이터를 저장하는 방식이 다르다.

- **Chroma**: `chroma.sqlite3`(본문·메타데이터) + 세그먼트 폴더(HNSW 벡터 인덱스). 쓰면 바로 디스크에 반영되고 메타데이터 `where` 필터를 DB 안에서 실행한다.
- **FAISS**: 벡터 검색 라이브러리라 **벡터만** 저장한다. 본문·메타데이터는 프레임워크가 따로 저장한다(LangChain `index.pkl`, LlamaIndex `docstore.json`). 명시적으로 저장을 호출해야 파일이 생기고, 메타데이터 필터는 검색 뒤에 거르는 **사후 필터**다.
- **LanceDB**: Lance 컬럼 포맷 테이블(`{table}.lance/`) 하나에 벡터·본문·메타데이터를 열로 둔다. SQL 형태 `where`를 DB 안에서 실행하고, 쓸 때마다 새 버전(manifest)이 생긴다.

세 DB 모두 기본 거리는 L2²(제곱 유클리드)다. bge-m3 벡터는 길이 1로 정규화돼 있어 L2² = 2 − 2·코사인 유사도다.

```mermaid
flowchart LR
    J[handbook_sentences.jsonl 37문장] --> E[Ollama bge-m3 임베딩 1번]
    E --> C[Chroma: sqlite3 + HNSW 폴더]
    E --> F[FAISS: 벡터 파일 + docstore 별도]
    E --> L[LanceDB: .lance 컬럼 테이블]
    C & F & L --> S[검색 Q1~Q3 top_k=3 / Q1 필터 / 다시 열기 비교]
```

## 실행
루트에서 실행한다. Ollama(`bge-m3`)가 켜져 있어야 한다. 저장 파일은 `storage/03_database__02_embedded_db__{langchain|llamaindex}/{chroma,faiss,lancedb}/`에 생기고 실행할 때마다 지우고 새로 만든다.

```
PYTHONIOENCODING=utf-8 uv run python 03_database/02_embedded_db/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/02_embedded_db/llamaindex/main.py
```

DB마다 다음 5단계를 출력한다: 1) 저장 시간과 파일 목록 2) 공통 질문 3개 top_k=3 3) Q1을 `section == "비밀번호 정책"`으로 필터 4) 새 객체로 다시 열어 Q1 결과 id가 같은지 True/False 5) 요약 표(저장 시간, 파일 크기 합, 필터 방식, 다시 열기 일치).

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 임베딩 1번 계산 | `OllamaEmbeddings.embed_documents` | `OllamaEmbedding.get_text_embedding_batch`, `get_query_embedding` |
| 미리 계산한 벡터 넣기 | FAISS `FAISS.from_embeddings`, Chroma·LanceDB는 직접 만든 `PrecomputedEmbeddings(Embeddings)` | `TextNode(embedding=...)` |
| 미리 계산한 질문 벡터로 검색 | `similarity_search_by_vector_with_relevance_scores`(Chroma), `similarity_search_with_score_by_vector`(FAISS), `similarity_search_by_vector(score=True)`(LanceDB) | `index.as_retriever(...).retrieve(QueryBundle(embedding=...))` |
| Chroma 저장 | `Chroma(persist_directory=...)` + `add_texts` | `chromadb.PersistentClient` → `ChromaVectorStore` → `VectorStoreIndex` |
| FAISS 저장 | `save_local` → `index.faiss` + `index.pkl` | `FaissVectorStore(faiss.IndexFlatL2)` + `storage_context.persist` → `default__vector_store.json`(내용은 FAISS 바이너리) + `docstore.json` + `index_store.json` |
| LanceDB 저장 | `LanceDB(uri, table_name)` + `add_texts` | `LanceDBVectorStore(uri, table_name, mode="overwrite")` |
| 필터 | Chroma `filter={"section": ...}`, FAISS `filter=`(내장 사후 필터, fetch_k=20), LanceDB `filter="metadata.section = '...'"` + `prefilter=True` | `MetadataFilters([MetadataFilter(key="section", ...)])`(Chroma·LanceDB), FAISS는 직접 구현한 사후 필터(후보 20개) |
| 다시 열기 | 같은 경로로 `Chroma(...)` / `FAISS.load_local(..., allow_dangerous_deserialization=True)` / `LanceDB(...)` | `VectorStoreIndex.from_vector_store`(Chroma·LanceDB), `FaissVectorStore.from_persist_dir` + `load_index_from_storage`(FAISS) |
| 점수 | 세 DB 모두 L2² 거리(작을수록 가까움) | Chroma·LanceDB는 `exp(-L2²)` 유사도(클수록 가까움), FAISS는 L2² 거리. 코드가 Q1 1위를 거리로 환산해 출력 |

### 설계 차이
- **벡터 DB를 무엇으로 감싸나.** LangChain은 DB마다 `VectorStore` 구현 클래스 하나가 저장·검색·저장 파일 관리까지 맡는다. 그래서 DB를 바꾸면 메서드 이름과 인자(`filter` 형식, `prefilter`, `score=True`)까지 바뀐다. LlamaIndex는 DB를 `VectorStore` 어댑터로 만들어 `StorageContext`에 꽂고, 검색은 늘 `VectorStoreIndex` → retriever로 한다. DB를 바꿔도 검색 코드와 필터(`MetadataFilters`) 코드는 같다.
- **미리 계산한 벡터.** LlamaIndex는 노드가 `embedding` 필드를 가지고 있어 채워 두면 다시 임베딩하지 않는다. LangChain은 FAISS만 벡터를 직접 받는 공개 메서드(`from_embeddings`)가 있고, Chroma·LanceDB 래퍼는 `add_texts` 안에서 늘 `embed_documents`를 부른다. 그래서 캐시를 돌려주는 `Embeddings`를 직접 만들어 같은 벡터를 넣었다.
- **본문을 누가 저장하나(stores_text).** Chroma·LanceDB는 본문까지 DB에 있어 DB만 열면 인덱스를 되살린다. FAISS는 벡터만 있으므로 두 라이브러리 모두 본문 저장소를 따로 둔다. LangChain은 pickle(`index.pkl`, 열 때 `allow_dangerous_deserialization=True` 필요), LlamaIndex는 JSON docstore와 index_store다.
- **FAISS 사후 필터.** FAISS 인덱스는 메타데이터를 모른다. LangChain FAISS 래퍼는 `fetch_k`(기본 20)개를 찾은 뒤 파이썬에서 거르는 사후 필터를 **내장**하고 있다. LlamaIndex `FaissVectorStore`는 필터를 받으면 `ValueError`를 내므로, 이 예제는 후보 20개를 받아 docstore 메타데이터로 거르는 사후 필터를 **직접 구현**했다(20은 LangChain 기본값과 맞춘 값). 두 쪽 모두 조건에 맞는 문장이 후보 20개 밖에 있으면 top_k보다 적게 나온다. 37문장 중 "비밀번호 정책"이 8문장이라 이 데이터에서는 문제가 작지만, 데이터가 크면 DB 내부 필터를 쓰는 DB를 고른다.
- **LanceDB 필터 위치.** 두 라이브러리 모두 메타데이터를 `metadata` struct 열에 넣는다. LlamaIndex 어댑터는 `metadata.section = '...'`을 알아서 만들지만, LangChain 래퍼의 dict 필터는 `section = '...'`을 만들어 열 이름이 맞지 않는다. 그래서 LangChain 쪽은 문자열 필터를 직접 넘기고, 래퍼 기본값 `prefilter=False`(검색 뒤 거르기)를 `prefilter=True`로 바꿨다.
- **점수 표현.** 같은 L2² 거리를 LangChain은 그대로, LlamaIndex Chroma·LanceDB 어댑터는 `exp(-거리)`로 바꿔 "클수록 가까움"으로 통일한다. LlamaIndex FAISS 어댑터만 거리 그대로라, LlamaIndex 안에서도 DB를 바꾸면 점수 방향이 뒤집힌다. 같은 벡터를 넣었으므로 거리로 환산하면 두 라이브러리의 값이 같아야 한다.

### 실행 결과 비교
**실행 미검증.** 사용자 결정으로 main.py를 실행하지 않고 Ollama를 부르지 않았다. `py_compile`, 모듈 import, 설치된 라이브러리 소스와 대조만 했다. 위 실행 명령으로 직접 확인한다.

실행하면 확인할 것:
- 같은 벡터를 넣었으므로 질문별 top-3 id는 세 DB·두 라이브러리에서 같아야 한다(Chroma는 HNSW 근사라 드물게 다를 수 있다).
- LangChain의 거리와 LlamaIndex의 "L2² 거리 환산" 값이 같은지.
- LanceDB `metadata.section` 필터가 비밀번호 정책 문장 3개를 돌려주는지.
- 파일 목록: Chroma `chroma.sqlite3` + 세그먼트 폴더, FAISS 벡터 파일 + 본문 저장 파일, LanceDB `handbook.lance/` 아래 `data/`, `_versions/`, `_transactions/`.
- Chroma 다시 열기는 같은 프로세스 안이라 chromadb 내부 시스템을 공유한다. 프로세스를 새로 띄운 재시작 검증과는 다르다.

## 더 공부할 것
- 서버 모드 DB(Qdrant·Milvus·Weaviate·pgvector)와 저장·필터 방식 비교: `03_qdrant` ~ `06_pgvector`
- 필터와 하이브리드 검색(사전/사후 필터가 recall에 주는 영향): `07_filter_and_hybrid`
- FAISS 인덱스 알고리즘(Flat·IVF·HNSW·PQ): `01_index_algorithms`
- 실무 주의: FAISS pickle docstore는 신뢰할 수 있는 파일만 연다. LanceDB는 쓰기마다 버전이 쌓이므로 주기적으로 정리(compaction)한다.
