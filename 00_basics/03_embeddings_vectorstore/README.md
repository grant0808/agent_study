# 임베딩과 벡터 저장소

## 개념
**임베딩**은 문장을 고정 길이의 실수 벡터로 바꾸는 것이다. 문장 길이와 상관없이 같은 모델은 항상 같은 차원(bge-m3는 1024)의 벡터를 낸다. 모델이 의미가 비슷한 문장을 비슷한 방향의 벡터로 보내도록 학습됐기 때문에, 두 벡터의 **코사인 유사도**(내적 / 길이 곱)가 의미가 얼마나 가까운지를 나타내는 점수가 된다. 그래서 "고양이"라는 단어가 겹치는 것보다 "고양이 ≈ 반려묘"처럼 의미가 같은 것이 점수를 더 크게 좌우하기를 기대한다.

**의미 검색**은 이 점수로 문서를 정렬하는 것이다. 문서를 모두 임베딩해 두고, 질문을 임베딩해 모든 문서와 유사도를 계산한 뒤 상위 k개를 고른다. 3단계에서 이 과정을 numpy로 직접 한다.

**벡터 저장소**는 이 과정을 대신해 준다. 문서 벡터와 원문·metadata를 함께 보관하고, 질문을 받으면 유사도 계산·정렬·metadata 필터를 처리한다. 디스크에 저장하면 다음 실행 때 문서를 다시 임베딩하지 않아도 된다(질문 임베딩은 매번 한 번 필요하다). 이 주제의 저장소(`InMemoryVectorStore`, `SimpleVectorStore`)는 전수 비교 방식이라 작은 데이터에 적합하다. 문서가 많아지면 근사 최근접 탐색(ANN)을 쓰는 전용 벡터 DB로 넘어간다(03_database).

```mermaid
flowchart LR
    S[문장 10개] -->|배치 임베딩| V[(벡터 + 원문 + metadata<br/>벡터 저장소)]
    Q[질문] -->|임베딩| QV[질문 벡터]
    QV --> C{코사인 유사도<br/>metadata 필터}
    V --> C
    C --> K[top_k=3]
    V -->|저장| F[(storage/)]
    F -->|불러오기, 재임베딩 없음| V
```

## 실행
```
uv run python 00_basics/03_embeddings_vectorstore/langchain/main.py
uv run python 00_basics/03_embeddings_vectorstore/llamaindex/main.py
```
Ollama가 켜져 있고 `EMBED_MODEL`(기본 `bge-m3`)을 받아 두어야 한다(`ollama pull bge-m3`). LLM은 쓰지 않는다. Windows 콘솔에서 한글이 깨지면 `PYTHONIOENCODING=utf-8`을 붙인다. 6단계에서 각 구현 폴더 아래 `storage/`가 생긴다(`.gitignore` 대상).

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 임베딩 모델 | `OllamaEmbeddings(model=..., base_url=...)` | `OllamaEmbedding(model_name=..., base_url=...)`, `Settings.embed_model`에 등록 |
| 1. 임베딩 1개 | `emb.embed_query(text)` | `embed_model.get_text_embedding(text)` |
| 3. 배치 임베딩 / 질문 임베딩 | `embed_documents(texts)` / `embed_query(q)` | `get_text_embedding_batch(texts)` / `get_query_embedding(q)` |
| 문서 객체 | `Document(page_content, metadata={"line", "category"})` | `Document(text, metadata={...}, excluded_embed_metadata_keys=[...], excluded_llm_metadata_keys=[...])` |
| 4. 저장소 구성 | `InMemoryVectorStore.from_documents(docs, emb)` | `VectorStoreIndex.from_documents(documents)` (기본 `SimpleVectorStore`) |
| 4. 검색 | `store.similarity_search_with_score(q, k=3)` → `(Document, score)` | `index.as_retriever(similarity_top_k=3).retrieve(q)` → `NodeWithScore` |
| 5. metadata 필터 | `filter=lambda d: d.metadata["category"] == "finance"` | `MetadataFilters(filters=[MetadataFilter(key="category", value="finance")])` |
| 6. 저장 | `store.dump(".../vectorstore.json")` (JSON 파일 1개) | `index.storage_context.persist(persist_dir=...)` (docstore·index_store·vector_store 등 여러 JSON) |
| 6. 불러오기 | `InMemoryVectorStore.load(path, emb)` | `load_index_from_storage(StorageContext.from_defaults(persist_dir=...))` |

### 설계 차이
- **저장소 vs 인덱스**: LangChain에서는 벡터 저장소 객체가 바로 검색 주체다. `InMemoryVectorStore`에 문서를 넣고 같은 객체에 `similarity_search_with_score`를 부른다. LlamaIndex는 한 겹이 더 있다. `VectorStoreIndex`가 Document → Node 변환과 임베딩을 맡고, 실제 벡터는 그 아래 `SimpleVectorStore`에 들어가며, 검색은 인덱스에서 꺼낸 **Retriever**가 한다. 저장소를 Chroma 같은 DB로 바꿔도 인덱스·리트리버 코드는 그대로 두는 구조다.
- **임베딩 모델을 넘기는 방식**: LangChain은 `from_documents(docs, emb)`, `load(path, emb)`처럼 임베딩 객체를 매번 인자로 넘긴다. LlamaIndex는 `Settings.embed_model`이라는 전역 설정에 한 번 등록하면 인덱스 생성·검색·로드가 그것을 쓴다. 코드는 짧아지지만, 어떤 모델이 쓰이는지 호출부에서 보이지 않는다.
- **metadata와 임베딩**: LangChain은 `page_content`만 임베딩하고 metadata는 옆에 보관만 한다. LlamaIndex는 기본적으로 metadata를 `"line: 3\ncategory: pet\n\n본문"`처럼 본문 앞에 붙여 임베딩한다. metadata가 검색 품질을 높일 수도 있다는 설계지만, 줄 번호 같은 키가 섞이면 점수가 달라진다. 이 구현은 `excluded_embed_metadata_keys`로 빼서 3단계 수동 계산과 4단계 저장소 점수가 같아지게 했다.
- **필터 표현**: LangChain `InMemoryVectorStore`는 파이썬 함수(`Document → bool`)를 받는다. 자유롭지만 이 저장소에서만 통하고, DB 통합마다 필터 문법이 다르다. LlamaIndex는 `MetadataFilters`라는 선언형 객체를 쓰고, 각 벡터 저장소 통합이 이를 자기 DB의 필터로 번역한다. 두 방식 모두 "검색 후 거르기"가 아니라 "조건에 맞는 후보 안에서 top_k"다.
- **저장 형식**: LangChain `dump`는 문서·벡터를 JSON 파일 하나에 쓴다. LlamaIndex `persist`는 원문(`docstore.json`), 인덱스 구조(`index_store.json`), 벡터(`default__vector_store.json`) 등을 따로 쓴다. 인덱스가 저장소 여러 개의 묶음(`StorageContext`)이라는 설계가 파일 구조에 드러난다.

### 실행 결과 비교
2026-12-07, bge-m3(Ollama)로 두 구현을 실행했다. 둘 다 오류 없이 끝났고, **모든 단계의 점수와 순위가 두 라이브러리에서 소수 넷째 자리까지 같았다.**

| 단계 | 결과 |
| --- | --- |
| 1. 임베딩 | 1024차원 |
| 2. 유사도 | 의미 유사 0.8153 > 단어 겹침 0.6292 > 무관 0.4668 |
| 3·4. 질문1 "밤에 고양이가 뛰어다니는 이유는?" | 3번 줄(0.7764) → 1번 → 2번. 수동 계산과 저장소 순위 같음 ✅ |
| 4. 질문2 "금리 인상이 주식에 미치는 영향" | 5번 줄(0.6616) → 6번(0.6212) ✅ |
| 4. 질문3 "운동하고 뭘 먹어야 해?" | 10번 줄(0.5877) → 9번 ✅ |
| 5. finance 필터 "돈을 불리는 방법" | 6 → 4 → 5번 줄, 모두 finance |
| 6. 저장 후 로드 | 저장 전과 같은 순위 [3, 1, 2] |

- **의미 vs 단어**: "고양이"가 겹치는 문장(0.6292)보다 단어가 다른 "반려묘는 사랑스럽다"(0.8153)가 더 가깝다. 임베딩은 단어가 아니라 의미를 비교한다.
- **같은 점수**: LlamaIndex에서 메타데이터를 임베딩 입력에서 뺐기 때문에 두 라이브러리 점수가 같다. 빼지 않았다면 LlamaIndex 점수만 달라졌을 것이다.
- **필터의 한계**: 필터 결과 1위는 금리 인상 문장으로, "돈을 불리는 방법"에 딱 맞는 문장은 데이터에 없다. 필터는 후보를 좁힐 뿐 관련성을 보장하지 않는다.

## 더 공부할 것
- 2단계의 "단어 겹침, 의미 다름" 쌍(고양이 사료 가격)이 실제로 "의미 유사" 쌍보다 낮게 나오는지 확인한다. 임베딩 모델이 단어 겹침에 끌리는 정도는 모델마다 다르다.
- 점수가 유사도인지 거리인지는 저장소마다 다르다(Chroma 기본은 L2 거리라 작을수록 가깝다). 저장소를 바꿀 때 점수 방향과 임계값을 다시 확인한다.
- 다음 주제: `04_bi_vs_cross_encoder`(임베딩 검색 뒤 재순위화), `03_database`(ANN 인덱스를 쓰는 벡터 DB).
- 문서와 질문에 서로 다른 지시문을 붙이는 임베딩 모델(e5 계열 등)은 `embed_query`/`embed_documents`, `get_query_embedding`/`get_text_embedding`의 구분이 실제로 의미가 있다. bge-m3는 둘이 같은 벡터를 낸다.
