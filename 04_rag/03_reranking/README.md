# 재순위화 (Reranking)

> **실행 미검증**: 사용자 결정으로 main.py 실행, Ollama 접속, Cross-encoder 모델 다운로드를 하지 않았다. 아래 내용은 py_compile·import, 설치된 라이브러리 소스 확인, 코드 읽기를 근거로 한다. 결과 예시와 수치는 싣지 않는다.

## 개념
벡터 검색은 **Bi-encoder**다. 질문과 문서를 따로 임베딩해 두고 코사인 유사도만 계산하므로 빠르고, 문서 임베딩을 미리 저장해 둘 수 있다. 대신 질문과 문서의 단어가 서로 어떻게 맞물리는지는 보지 못해 순위가 거칠다.

**Cross-encoder**는 (질문, 문서) 쌍을 한 입력으로 넣어 점수 하나를 낸다. 두 텍스트를 함께 읽으므로 더 정확하지만, 쌍마다 모델을 돌려야 해서 전체 말뭉치에는 쓸 수 없다.

그래서 두 단계로 나눈다. Bi-encoder로 넓게(top 10) 후보를 뽑고, 그 10개에만 Cross-encoder를 돌려 상위 3개를 LLM 문맥으로 넘긴다. 이 주제에서는 재순위화 전후 순위가 어떻게 바뀌는지와 재순위화에 시간이 얼마나 더 드는지를 본다. Cross-encoder 모델은 00_basics/04와 같은 다국어 모델 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`(환경 변수 `CROSS_ENCODER_MODEL`)이다.

```mermaid
flowchart LR
    Q[질문] --> V[Bi-encoder<br/>bge-m3 코사인]
    V -->|top 10| C[후보 10개]
    C --> R[Cross-encoder<br/>질문·청크 쌍 점수]
    R -->|top 3| L[ANSWER_PROMPT + qwen3:8b]
    L --> A[답변]
```

말뭉치는 `it_security_handbook.md`, `remote_work_policy.txt`, `onboarding_guide.md`이고, 두 구현은 04_rag 공통 규칙(빈 줄 문단 분할, `#` 첫 줄은 section, 20자 미만 버림)으로 직접 나눠 같은 청크를 만든다.

## 실행
루트에서 실행한다. Ollama(`qwen3:8b`, `bge-m3`)가 필요하고, 처음 실행할 때 Cross-encoder 모델을 HuggingFace에서 내려받는다.

```
PYTHONIOENCODING=utf-8 uv run python 04_rag/03_reranking/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/03_reranking/llamaindex/main.py
```

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 1 청크 | `Document(page_content, metadata)` 직접 생성 | `TextNode(text, id_, metadata, excluded_embed_metadata_keys, excluded_llm_metadata_keys)` 직접 생성 |
| 1 벡터 저장 | `InMemoryVectorStore.from_documents` + `OllamaEmbeddings` | `VectorStoreIndex(nodes)` + `Settings.embed_model = OllamaEmbedding` |
| 2 벡터 top 10 | `vector_store.similarity_search_with_score(q, k=10)` | `index.as_retriever(similarity_top_k=10).retrieve(q)` |
| 3 Cross-encoder | `HuggingFaceCrossEncoder(model_name)` | `SentenceTransformerRerank(model, top_n=3)` 안에서 생성 |
| 3 재순위화 | `CrossEncoderReranker(model, top_n=3).compress_documents(docs, q)` | `reranker.postprocess_nodes(nodes, query_bundle=QueryBundle(q))` |
| 3 점수 표시 | 리랭커가 점수를 버림 → `cross_encoder.score(pairs)`로 다시 계산 | `NodeWithScore.score`가 cross-encoder 점수로 덮어써짐 → 미리 복사본을 넘김 |
| 4 시간 측정 | `compress_documents`만 | `postprocess_nodes`만 |
| 한 번에 묶은 형태 | `ContextualCompressionRetriever(base_retriever, base_compressor)` (assert로 결과 일치 확인) | 코드에서는 쓰지 않음. 실서비스에서는 `as_query_engine(node_postprocessors=[reranker])` |
| 5 답변 | `PromptTemplate \| ChatOllama(reasoning=False) \| StrOutputParser()` | `Settings.llm.complete(ANSWER_PROMPT.format(...))`, `Ollama(thinking=False)` |

### 설계 차이
- **재순위화를 어디에 끼우는가.** LangChain은 재순위화를 "문서 압축기(document compressor)"로 본다. 문서 목록을 받아 줄인 목록을 돌려주는 단계이고, `ContextualCompressionRetriever`가 기본 retriever와 압축기를 묶어 **또 하나의 retriever**가 된다. 그래서 LCEL 체인에서는 일반 retriever 자리에 그대로 꽂힌다. LlamaIndex는 재순위화를 "노드 후처리기(node postprocessor)"로 본다. 검색 결과 `NodeWithScore` 목록을 받아 고치는 훅이고, query engine·chat engine이 검색 뒤에 자동으로 부른다. 앞은 "검색기를 감싼다", 뒤는 "검색 파이프라인에 단계를 추가한다"는 사고방식이다.
- **점수를 어떻게 다루는가.** LangChain `Document`에는 점수 필드가 없다. `similarity_search_with_score`는 `(Document, score)` 튜플을 따로 돌려주고, `CrossEncoderReranker`는 정렬에 쓴 점수를 버리고 문서만 돌려준다. 점수를 보려면 `HuggingFaceCrossEncoder.score()`를 다시 불러야 한다(같은 모델·같은 입력이라 값은 같다. 측정 구간 밖이다). LlamaIndex는 점수가 `NodeWithScore`에 붙어 다니며, 재순위화가 그 `score`를 **제자리에서** cross-encoder 점수로 바꾼다. 원래 코사인 점수가 필요하면 복사본을 넘기거나 `keep_retrieval_score=True`(metadata에 보관)를 써야 한다.
- **같은 후보에 재순위화하기 위해 둘 다 단계를 나눴다.** 명세는 "벡터 top 10을 따로 print하고 같은 후보에 재순위화"를 요구한다. 묶인 형태(`ContextualCompressionRetriever.invoke`, query engine)는 검색과 재순위화를 한 번에 돌려 중간 후보를 보여 주지 않고 재순위화 시간만 잴 수도 없다. 그래서 두 구현 모두 검색과 재순위화를 직접 나눠 부른다.
  - LangChain은 묶인 retriever도 만들어 질문마다 `retriever.invoke(question)` 결과와 나눠 부른 결과의 id 순서가 같은지 assert한다. 이 확인 때문에 **질문마다 벡터 검색(Ollama 임베딩 1회)과 cross-encoder 10쌍 점수화가 한 번 더 돈다.** 측정 구간 밖이라 출력된 ms에는 영향이 없지만 전체 실행 시간은 늘어난다. 실서비스에서는 `retriever.invoke` 한 번만 쓰면 된다.
  - LlamaIndex는 query engine 대신 `postprocess_nodes`를 직접 부른다. query engine의 `node_postprocessors`도 내부에서 같은 메서드를 부르므로 재순위화 결과는 같다. response synthesizer는 context를 `[id] 본문` 형식으로 만들지 않아서 답변도 프롬프트를 직접 채워 `llm.complete`로 만든다.
- **metadata가 재순위화 입력에 섞이는가.** LangChain 리랭커는 `page_content`만 넣는다. LlamaIndex 리랭커는 `get_content(MetadataMode.EMBED)`로 읽어 metadata를 본문 앞에 붙일 수 있다. 이 구현은 모든 metadata 키를 `excluded_embed_metadata_keys`에 넣어 두 쪽 입력을 본문만으로 맞췄다. 빼지 않으면 같은 모델이라도 cross-encoder 점수가 달라진다.
- **숨은 차이.**
  - Cross-encoder 생성 인자: LlamaIndex `SentenceTransformerRerank`는 `max_length=512`, `device=infer_torch_device()`, `trust_remote_code=True`를 넘긴다. LangChain `HuggingFaceCrossEncoder`는 `model_kwargs`가 비어 있어 sentence-transformers 기본값을 쓴다. 청크가 짧은 문단이라 잘림 차이는 없을 것으로 보지만, 장치가 다르게 잡히면 재순위화 ms가 달라진다.
  - 첫 질문의 재순위화 시간에는 모델의 첫 추론 준비 비용이 섞일 수 있다. 두 구현 모두 같은 조건이지만, 질문 사이 ms를 비교할 때 첫 질문은 따로 봐야 한다.
  - 점수 출력 형식: LangChain `+.4f`, LlamaIndex `.4f`. 값의 의미는 같다(`CrossEncoder.predict` 출력).

### 실행 결과 비교
실행 미검증이라 결과는 싣지 않는다. 실행하면 다음을 나란히 보면 된다.
1. `[2]` 벡터 top 10: 같은 청크·같은 임베딩 모델·코사인이므로 두 구현의 id 순서가 거의 같아야 한다.
2. `[3]` 재순위화 top 3의 "이전 순위 → 새 순위": 같은 후보·같은 모델이므로 두 구현의 결과가 같아야 한다. 벡터 순위 4~10위에 있던 청크가 1~3위로 올라오는 경우가 재순위화의 효과다.
3. `[4]` 재순위화 ms: 후보 10쌍 점수화 비용. 벡터 검색 시간에 이만큼 더해진다.
4. 질문별 기대 키워드 포함 여부: 질문 1 "내선 2040", 질문 2 "60일", 질문 3 "징계". 재순위화 top 3에 정답 청크가 들어오는지와 함께 본다.

## 더 공부할 것
- top_k(후보 수)와 top_n을 바꿔 정확도와 시간의 균형 보기. 후보를 늘리면 재순위화 시간은 쌍 수에 비례해 늘어난다.
- LLM 기반 재순위화(LlamaIndex `LLMRerank`, LangChain `LLMListwiseRerank`)나 API 리랭커(Cohere 등)와 Cross-encoder 비교.
- 02_hybrid_search 결과에 재순위화를 붙여 "하이브리드 검색 → Cross-encoder" 구성으로 확장하기.
- 05_evaluation의 검색 지표(Hit Rate, MRR)로 재순위화 전후를 숫자로 비교하기.
