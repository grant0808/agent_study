# 하이브리드 검색 (BM25 + 벡터, RRF)

## 개념
벡터 검색은 뜻이 비슷한 문장을 잘 찾는다. 하지만 "MDM"같은 약어나 "9119"같은 숫자는 임베딩에서 의미가 흐려져 놓치기 쉽다. BM25는 반대다. 질문과 글자가 그대로 겹치는 토큰이 많을수록, 그 토큰이 드물수록 점수가 높다. 그래서 약어와 숫자에는 강하지만, 말을 바꾼 질문("휴대폰을 분실" ↔ "원격으로 지울")에는 약하다.

하이브리드 검색은 두 검색기를 모두 돌린 뒤 결과를 합친다. 두 점수는 눈금이 다르다(BM25는 0부터 상한 없음, 코사인은 -1~1). 그래서 점수를 그대로 더하지 않고 RRF(Reciprocal Rank Fusion)로 합친다. RRF는 각 검색기에서 "몇 위였나"만 보고 `Σ 1/(k + 순위)`로 점수를 매긴다. k=60이 클수록 1위와 5위의 차이가 작아지고, 두 목록에 모두 나온 청크가 위로 올라간다.

이 주제에서는 각 검색기에서 후보 5개를 받아 RRF로 합치고 최종 3개를 쓴다. 테스트 질문 넷은 다음을 보도록 골랐다: BM25에 유리한 질문(약어 "MDM", 숫자 "9119"), 벡터에 유리한 질문(말바꿈), 조사 때문에 BM25가 놓칠 수 있는 질문("SMS 인증을").

**토큰화 한계:** 두 구현의 BM25는 같은 `TOKENIZE`(`re.findall(r"[0-9A-Za-z]+|[가-힣]+", text.lower())`)를 쓴다. 한국어 형태소 분석을 하지 않으므로 조사가 붙은 덩어리가 그대로 토큰이 된다. 그래서 질문의 "인증을"과 본문의 "인증은"은 서로 다른 토큰이고 BM25에서 겹치지 않는다. "MDM이"는 글자 종류가 바뀌는 곳에서 잘려 `mdm`과 `이`가 되므로 영문 약어는 조사와 분리된다. 실무에서는 Kiwi·Mecab 같은 형태소 분석기로 조사를 떼어 낸다.

```mermaid
flowchart LR
    C[청크: 직접 문단 분할] --> B[BM25 색인: TOKENIZE + BM25Okapi]
    C --> V[bge-m3 임베딩: 본문만]
    Q[질문] --> B --> BR[BM25 후보 5개]
    Q --> V --> VR[코사인 후보 5개]
    BR --> R["RRF: Σ 1/(60+순위)"]
    VR --> R
    R --> T[최종 3개]
    T --> P["ANSWER_PROMPT: [id] 본문 + 질문"] --> L[qwen3:8b] --> A[답변 + 근거 id]
```

## 실행
루트에서 실행한다. Ollama(`qwen3:8b`, `bge-m3`)가 켜져 있어야 한다.

```
PYTHONIOENCODING=utf-8 uv run python 04_rag/02_hybrid_search/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/02_hybrid_search/llamaindex/main.py
```

출력: 1) 청크 목록 2~4) 질문마다 BM25·벡터·하이브리드 결과(id, 점수, 점수 종류, 본문 앞 60자) 5) 질문별 세 검색기의 top 3 id와 기대 청크 순위 비교 표 6) 하이브리드 결과로 만든 답변과 근거 id.

기대 청크는 EXPECT 키워드("MDM", "9119", "원격으로 지울", "심 스와핑")가 본문에 든 청크다. 표의 기대 순위는 BM25·벡터는 후보 5개 안에서, 하이브리드는 최종 3개 안에서 센다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 청크 | 직접 쓴 `load_chunks` → `Document` | 같은 규칙의 `load_chunks` → `TextNode(id_=청크 id, excluded_*_metadata_keys=모든 키)` |
| BM25 검색기 | 기본 제공 `BM25Retriever.from_documents(docs, preprocess_func=TOKENIZE, k=5)` (내부 `rank_bm25.BM25Okapi`) | `BaseRetriever`를 상속한 `RankBM25Retriever`를 직접 만듦(`BM25Okapi` + `get_top_n`) |
| BM25 점수 출력 | Retriever가 점수를 버려서 `bm25.vectorizer.get_scores()`로 꺼냄 | `_retrieve`가 `NodeWithScore`에 점수를 담아 돌려줌 |
| 벡터 검색기 | `InMemoryVectorStore.from_documents` → `as_retriever(search_kwargs={"k": 5})`, 점수는 `similarity_search_with_score`로 따로 조회 | `VectorStoreIndex(nodes).as_retriever(similarity_top_k=5)` |
| 결합 | `EnsembleRetriever(retrievers=[bm25, vector], weights=[0.5, 0.5], c=60, id_key="id")` → `invoke(q)[:3]` | `QueryFusionRetriever([bm25, vector], mode="reciprocal_rerank", num_queries=1, similarity_top_k=3, use_async=False)` |
| RRF 식 | `Σ weight/(c + 순위)`, 순위 1부터 (1위 = 0.5/61) | `Σ 1/(60 + 순위)`, 순위 0부터 (1위 = 1/60), k 고정, 가중치 미사용 |
| RRF 점수 출력 | 결합기가 점수를 버려서 같은 식을 `rrf_scores()`로 다시 계산 | 결합 결과 `NodeWithScore.score`가 RRF 점수 |
| 중복 제거 | `id_key="id"`(metadata의 청크 id) | `node.hash`(본문 + metadata) |
| 답변 | `ChatPromptTemplate.from_template(ANSWER_PROMPT) \| ChatOllama(reasoning=False) \| StrOutputParser()` | `ANSWER_PROMPT.format(...)` → `Settings.llm.complete()` (`Ollama(thinking=False)`) |

### 설계 차이
- **BM25가 기본 부품인가.** LangChain은 `langchain_community`에 `BM25Retriever`가 있어서 토큰화 함수만 넘기면 된다. LlamaIndex의 BM25는 별도 패키지(`llama-index-retrievers-bm25`)인데, Windows에서 의존성 `pystemmer` 빌드가 실패해 설치하지 않았다. 대신 `BaseRetriever._retrieve(QueryBundle) -> list[NodeWithScore]` 하나만 구현해 직접 만들었다. LlamaIndex에서는 이 메서드 하나만 맞추면 어떤 검색 로직이든 다른 검색기와 같은 자리에 끼울 수 있다.
- **점수를 들고 다니는가.** LangChain의 Retriever는 `Document` 목록만 돌려준다. BM25 점수, 코사인 점수, RRF 점수가 모두 버려지므로 학습용으로 보여 주려면 내부 객체(`vectorizer`)를 꺼내거나 같은 식을 다시 계산해야 한다. LlamaIndex는 모든 검색기가 `NodeWithScore`를 주고받으므로 각 단계의 점수가 그대로 따라온다. 대신 결합 후 `score`는 원래 점수를 덮어쓴 RRF 점수다.
- **결합기의 성격.** `EnsembleRetriever`는 "여러 retriever를 가중 RRF로 합치는 Runnable"이고, 가중치와 상수 `c`를 인자로 바꿀 수 있다. `QueryFusionRetriever`는 원래 "LLM으로 질문을 여러 개 만들어 각각 검색하고 합치는" 검색기다. `num_queries=1`로 질의 생성을 끄면 단순 결합기가 된다. `reciprocal_rerank` 모드에서는 k=60이 코드에 고정돼 있고 `retriever_weights`를 쓰지 않는다.
- **RRF 식 차이가 결과에 미치는 영향.** 두 식은 상수 배와 순위 시작값(1/0)만 다르다. 두 목록에 후보 5개씩일 때 나올 수 있는 순위 조합을 모두 비교해 보면 어떤 두 청크의 대소·동점 관계도 뒤집히지 않는다(검토 때 산술로 확인). 그래서 **최종 순서는 같고 점수 크기만 다르다.** 동점일 때는 두 쪽 모두 BM25 목록, 벡터 목록 순으로 처음 나온 순서를 지킨다.
- **BM25 동점 순서.** 질문 토큰이 대부분 청크와 겹치지 않아 점수 0 동점이 많다. 동점일 때 어떤 청크가 후보 5개에 들어가는지가 하이브리드 결과까지 바꿀 수 있다. 그래서 LlamaIndex 구현도 LangChain `BM25Retriever`와 같은 `BM25Okapi.get_top_n`(`np.argsort` 역순)으로 순서를 정한다.
- **답변 단계.** 두 구현 모두 query engine이나 체인의 문맥 조립 기능을 쓰지 않고 `"[id] 본문"`을 빈 줄로 이어 직접 만든다. 하이브리드 검색 결과만 다르게 두고 나머지 조건은 같게 하기 위해서다.

### 실행 결과 비교
**실행 미검증**: 사용자 결정으로 두 main.py와 그 안의 함수를 실행하지 않았다(Ollama 호출 없음). 검토는 py_compile, 모듈 import(main 미호출), inspect, 라이브러리 소스와 코드 대조까지만 했다. 결과 수치는 없다.

코드로 확인한 동등성:
- 두 `load_chunks`는 같은 규칙으로 쓰여 있어 같은 청크와 id를 만든다.
- `TOKENIZE`, `QUESTIONS`, `EXPECT`, `ANSWER_PROMPT`가 글자 단위로 같다.
- BM25는 둘 다 `BM25Okapi` 기본값(k1=1.5, b=0.75, epsilon=0.25), 후보 5개, 점수 0 청크도 거르지 않음, 같은 동점 순서다.
- RRF는 식이 달라도 순서가 같다(위 설명). 최종 3개, 중복 제거 결과도 같다.

실행하면 볼 것:
- "MDM이 뭐야?", "내선 9119는 언제 걸어?"에서 BM25 열의 기대 순위가 벡터 열보다 높은지.
- 말바꿈 질문("휴대폰을 분실했을 때…")에서 벡터가 기대 청크를 찾고 BM25는 놓치는지.
- "SMS 인증을 써도 되나요?"에서 BM25가 `sms` 토큰 하나로만 매칭하는지(조사 때문에 "인증을"은 겹치지 않음).
- 하이브리드 열이 질문마다 두 검색기 중 나은 쪽에 가까운 순위를 내는지. 두 구현의 하이브리드 id 순서는 같아야 하고, RRF 점수 값은 달라야 한다(LangChain 1위 단독 0.5/61, LlamaIndex 1/60).
- 두 구현의 결과 id가 다르면 먼저 벡터 쪽 metadata가 임베딩에 섞였는지 확인한다. 그다음 BM25 동점 순서를 확인한다.

## 더 공부할 것
- 03_reranking: 하이브리드로 후보를 넉넉히 뽑은 뒤 재순위 모델로 다시 고른다.
- 형태소 분석기(Kiwi 등)로 `TOKENIZE`를 바꾸면 "인증을"/"인증은" 문제가 어떻게 달라지는지 본다.
- 실무 주의: RRF는 점수 크기를 버리므로 "BM25 점수가 압도적으로 높다"는 정보가 사라진다. 점수 정규화 결합(LlamaIndex `relative_score`, `dist_based_score` 모드)과 비교해 볼 만하다.
- 실무 주의: 쿼리 토큰이 거의 매칭되지 않으면 BM25 후보가 점수 0 청크로 채워진다. 그 순서는 사실상 임의라서 RRF에 잡음이 섞인다. 점수 0 후보를 빼는 선택지도 있다.
