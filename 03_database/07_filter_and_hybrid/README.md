# 필터 시점과 하이브리드 검색

> **실행 미검증**: 사용자 결정으로 두 main.py를 실행하지 않았다(Ollama 호출, fastembed 모델 다운로드 없음). `py_compile`, import, 라이브러리 소스 읽기로만 검토했다. 아래에 실행 결과 수치는 없다.

## 개념

**필터 시점.** 메타데이터 조건(예: `section == "보안 사고 신고"`)을 언제 적용하느냐에 따라 결과 개수가 달라진다.
- 사전 필터: DB가 조건에 맞는 point 안에서 top_k를 고른다. 맞는 point가 k개 이상이면 항상 k개를 채운다. 질문과 관련이 없어도 "그 절에서 가장 가까운 k개"가 나온다.
- 사후 필터: 전체에서 top_k를 먼저 뽑고 파이썬에서 거른다. 조건에 맞는 문장이 top_k 밖에 있으면 k보다 적게, 심하면 0개가 남는다.

**하이브리드 검색.** dense 벡터(bge-m3 임베딩)는 뜻이 비슷한 문장을 잘 찾지만 "9119", "MDM" 같은 숫자·약어에는 약하다. sparse 벡터(BM25)는 질문 단어가 문장에 그대로 있는지를 본다. 두 결과를 합치면 의미 질문과 키워드 질문을 함께 다룰 수 있다. 이 주제에서는 Qdrant 한 컬렉션의 point마다 dense·sparse 두 named vector를 저장하고, BM25의 IDF(드문 단어일수록 큰 가중치)는 Qdrant가 컬렉션 통계로 계산한다(`modifier=IDF`).

```mermaid
flowchart LR
    Q[질문] --> D[dense 검색 top 3]
    Q --> S[sparse BM25 검색 top 3]
    D --> F{융합}
    S --> F
    F -->|LangChain: Qdrant RRF| R1[최종 top 3]
    F -->|LlamaIndex: 파이썬 relative_score_fusion| R2[최종 top 3]
```

## 실행

루트에서 실행한다. Qdrant 로컬 모드라 Docker는 필요 없다. Ollama에 `bge-m3`가 있어야 하고, 첫 실행 때 fastembed가 `Qdrant/bm25` 모델을 내려받는다.

```bash
PYTHONIOENCODING=utf-8 uv run python 03_database/07_filter_and_hybrid/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/07_filter_and_hybrid/llamaindex/main.py
```

저장 위치: `storage/03_database__07_filter_and_hybrid__{langchain|llamaindex}/` (실행할 때마다 컬렉션을 지우고 다시 만든다).

출력 단계:
1. Q1 "계정이 잠기면 어떻게 풀어?"에 사전 필터와 사후 필터를 적용하고 결과 개수를 비교한다.
2. "내선 9119", "MDM", "SMS 인증을 못 쓰는 이유", "계정 공유해도 돼?"를 dense, sparse, hybrid로 검색해 1위를 보여 준다.
3. 질문×모드 O/X 표. 판정 키워드(두 구현 공통): `내선 9119`, `(MDM) 앱을 설치`, `심 스와핑`, `다른 사람과 함께 쓰는 것`.

## 두 라이브러리 비교

| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 컬렉션 생성 | `QdrantClient.create_collection`으로 직접 생성 (dense `dense` + sparse `sparse`, `models.Modifier.IDF`) | `QdrantVectorStore(enable_hybrid=True, fastembed_sparse_model="Qdrant/bm25")`가 첫 add 때 자동 생성 (`text-dense` + `text-sparse-new`, IDF 자동) |
| sparse 모델 | `FastEmbedSparse(model_name="Qdrant/bm25")` | `fastembed_sparse_model` 인자(내부 `fastembed_sparse_encoder`) |
| 저장 | `QdrantVectorStore.add_documents` (HYBRID store로 한 번) | `VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(vector_store=...))` |
| 검색 모드 전환 | store를 `RetrievalMode.DENSE/SPARSE/HYBRID`로 세 개 만듦 | 같은 index에서 `as_retriever(vector_store_query_mode=VectorStoreQueryMode.DEFAULT/SPARSE/HYBRID)` |
| 사전 필터 | `similarity_search_with_score(filter=models.Filter(...))`, 키 `metadata.section` | `as_retriever(filters=MetadataFilters([MetadataFilter(key="section", ...)]))` |
| 사후 필터 | 파이썬 리스트 컴프리헨션 (기능 없음) | 파이썬 리스트 컴프리헨션 (기능 없음) |
| 하이브리드 융합 | Qdrant `query_points(prefetch=[...], query=FusionQuery(RRF))` | `search_batch` 두 번 요청 후 파이썬 `relative_score_fusion` |

### 설계 차이

- **스위치 위치.** LangChain은 검색 방식이 `QdrantVectorStore` 객체의 속성(`retrieval_mode`)이라 모드마다 store를 따로 만든다. LlamaIndex는 저장소는 하나이고 질의(`VectorStoreQuery.mode`)마다 모드를 고른다. LangChain은 "어떤 저장소인가"로, LlamaIndex는 "어떤 질의인가"로 하이브리드를 표현한다.
- **컬렉션 관리.** LangChain `from_documents(retrieval_mode=HYBRID)`가 만드는 sparse 설정에는 IDF가 없어서(langchain-qdrant 1.2.0) 컬렉션을 직접 만들었다. LlamaIndex는 모델 이름이 `IDF_EMBEDDING_MODELS`에 있으면 IDF를 알아서 켠다. 결과적으로 두 컬렉션의 IDF 설정은 같다.
- **융합 방식(의도된 차이).** 두 구현 모두 dense 후보 3개와 sparse 후보 3개를 받아 최종 3개를 고른다. 후보 수는 같고 합치는 방법만 다르다.
  - LangChain RRF: Qdrant 안에서 순위만 보고 합친다. 점수 단위가 달라도 상관없다.
  - LlamaIndex `relative_score_fusion`: 파이썬에서 각 결과 점수를 min-max 정규화한 뒤 alpha=0.5로 가중합한다. 점수 차이가 크면 순위보다 많이 반영된다.
  - 같은 질문에서 hybrid 1위가 다르면 이 차이가 먼저 의심할 원인이다. 한쪽 top 3에 없는 문서는 두 방식 모두 결과에 들어오지 못한다.
- **점수 표기.** dense는 코사인 유사도, sparse는 BM25 점수(IDF 적용, 상한 없음)이다. hybrid는 LangChain이 RRF 점수, LlamaIndex가 정규화 가중합 점수다. 셋 다 클수록 가깝고 모드끼리 크기를 비교하면 안 된다. LlamaIndex 코드의 라벨은 "융합 점수(0~1)"지만 항상 0~1은 아니다. 한쪽 결과가 비면 다른 쪽 점수가 그대로 나오고, sparse 점수가 모두 같으면(결과 1개 포함) 정규화하지 않은 BM25 값이 섞여 1을 넘을 수 있다.
- **숨은 차이: 질문 쪽 sparse 인코딩.** LangChain `FastEmbedSparse.embed_query`는 fastembed `query_embed()`(질문 토큰마다 가중치 1)를 쓴다. LlamaIndex 기본 인코더는 질문도 문서용 `embed()`(BM25 TF·길이 정규화 가중치)로 만든다. 질문 안에 같은 토큰이 반복되지 않으면 토큰 가중치가 모두 같아 sparse 순위는 같고 점수 크기만 다를 것으로 본다(미검증 추정). hybrid에서는 LlamaIndex가 min-max 정규화를 하고 LangChain은 순위만 쓰므로 이 차이가 거의 상쇄된다. 맞추려면 LlamaIndex `QdrantVectorStore(sparse_query_fn=...)`에 `query_embed`를 쓰는 함수를 넘긴다.
- **metadata 처리.** LangChain은 payload를 `{"page_content", "metadata": {...}}`로 저장해 필터 키가 `metadata.section`이다. LlamaIndex는 metadata를 payload 최상위에 두어 `section`이다. LlamaIndex는 metadata를 본문 앞에 붙여 임베딩하는 것이 기본이라 `excluded_embed_metadata_keys`로 빼서 LangChain과 같은 텍스트를 임베딩하게 했다.

### 실행 결과 비교

실행 미검증이라 결과가 없다. 위 실행 명령으로 두 파일을 돌린 뒤 다음을 비교하면 된다.
- 1단계: 두 구현의 사전 필터와 사후 필터 개수가 같은지. 같은 임베딩 모델과 같은 텍스트를 쓰므로 dense 순위는 같아야 한다.
- 2·3단계: dense·sparse 1위는 두 구현이 같아야 하고, hybrid 1위만 융합 방식 때문에 다를 수 있다.

## 더 공부할 것

- 융합 방식 맞춰 보기: LangChain `similarity_search_with_score(hybrid_fusion=models.FusionQuery(fusion=models.Fusion.DBSF))`(점수 분포 정규화), LlamaIndex `hybrid_fusion_fn`, `alpha`, `sparse_top_k`, `hybrid_top_k`. 후보 수를 늘리면 한쪽 top 3 밖 문서도 융합에 들어온다.
- 한국어 BM25 토큰화: `Qdrant/bm25`는 공백·구두점 기준으로 나눠서 "MDM은"과 "MDM"이 다른 토큰이 될 수 있다(미검증). 형태소 분석기를 쓴 sparse 인코딩과 비교해 볼 만하다.
- 실무에서는 사후 필터보다 사전 필터를 쓰고, 필터에 쓰는 필드에는 payload 인덱스(`create_payload_index`)를 만든다.
- 다른 하이브리드 경로: 로드맵 메모의 `BM25Retriever` + `EnsembleRetriever`(LangChain), `BM25Retriever` + `QueryFusionRetriever`(LlamaIndex)는 DB 밖에서 합친다. 이 주제는 Qdrant 내장 sparse 벡터를 썼다.
