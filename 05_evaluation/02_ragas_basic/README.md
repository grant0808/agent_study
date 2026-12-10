# RAGAS 기본 4지표로 RAG 평가

> 실행 미검증: 사용자 결정으로 두 구현을 실행하지 않았다. py_compile, import, 설치본(ragas 0.4.4) 소스 확인까지만 했다. 아래에 결과 수치는 없다.

## 개념
01_retrieval_metrics는 정답 청크 id로 검색만 채점했다. RAGAS는 LLM을 심판(judge)으로 써서 답변까지 채점한다. 한 샘플은 질문(`user_input`), 검색 문맥 본문(`retrieved_contexts`), RAG 답변(`response`), 사람이 쓴 정답(`reference`)을 가진다. 네 지표는 이 중 서로 다른 두 가지를 비교한다.

| 지표 (클래스 / 결과 열) | 비교하는 쌍 | 심판이 하는 일 | 점수 |
| --- | --- | --- | --- |
| `Faithfulness` / `faithfulness` | 답변 ↔ 문맥 | 답변을 주장 단위로 쪼개고, 주장마다 문맥에서 추론되는지 판정 | 지지된 주장 비율. 낮으면 환각 |
| `ResponseRelevancy` / `answer_relevancy` | 답변 ↔ 질문 | 답변만 보고 질문을 역생성(strictness=3), 얼버무림 여부 판정 | 역생성 질문과 원래 질문의 임베딩 코사인 평균. 임베딩 모델 필요 |
| `LLMContextPrecisionWithReference` / `llm_context_precision_with_reference` | 문맥 순위 ↔ 정답 | 문맥 청크마다 "정답을 내는 데 쓸모 있었나" 판정 | 쓸모 있는 청크가 위 순위에 있을수록 높음 |
| `LLMContextRecall` / `context_recall` | 정답 ↔ 문맥 | 정답을 문장으로 쪼개고, 문장마다 문맥에 근거가 있는지 판정 | 근거를 찾은 정답 문장 비율 |

앞의 둘은 생성 품질, 뒤의 둘은 검색 품질을 본다. 그래서 Faithfulness는 높은데 Context Recall이 낮으면 "주어진 문맥에는 충실했지만 검색이 필요한 문서를 못 가져왔다"로 읽는다.

```mermaid
flowchart LR
    Q[질문 user_input] --> R[검색 top 3]
    R --> C[문맥 retrieved_contexts]
    C --> G[생성 ANSWER_PROMPT]
    Q --> G
    G --> A[답변 response]
    Ref[정답 reference]
    A -. Faithfulness .- C
    A -. ResponseRelevancy .- Q
    C -. ContextPrecision .- Ref
    Ref -. ContextRecall .- C
```

### 8B 심판의 한계와 해석 주의
- **파싱 실패 = NaN**: 지표마다 심판이 정해진 JSON을 내야 한다. 8B 모델은 형식을 자주 어기고, ragas가 고쳐 쓰기 프롬프트로 재시도해도 실패하면 그 칸이 NaN이 된다(`raise_exceptions=False`라 멈추지 않는다). 그래서 두 구현 모두 NaN 수를 따로 출력한다.
- **NaN을 뺀 평균**: pandas `mean()`은 NaN을 빼고 평균을 낸다. NaN이 많은 지표의 평균은 일부 질문만 대표한다. 평균은 항상 NaN 수와 함께 읽는다.
- **자기 평가 편향**: 답변을 만든 모델과 심판이 같은 qwen3:8b다. 자기 답변의 주장을 너그럽게 판정할 수 있다.
- **판정 흔들림**: temperature 0이어도 주장 쪼개기·문장 분할 방식이 조금만 달라지면 분모가 바뀌어 점수가 크게 움직인다. 질문 8개에서 0.1 안팎의 차이는 의미 있는 차이로 보기 어렵다.
- **한국어**: ragas 기본 프롬프트와 예시는 영어다. 한국어 답변·정답을 영어 지시로 판정하므로 문장 분할과 주장 추출이 더 불안정할 수 있다.
- **ResponseRelevancy와 temperature 0**: strictness=3은 원래 temperature 0.3으로 서로 다른 역질문 3개를 만들려는 설계다. 이 주제는 명세대로 심판 temperature를 0으로 고정했으므로 사실상 같은 질문 1개로 계산한 것과 같다.
- **느린 심판과 타임아웃**: 로컬 Ollama 한 대라 `RunConfig(max_workers=1)`로 순차 호출한다. 질문 8개 × 지표 4개에 지표마다 여러 번 LLM을 부르므로 오래 걸린다. LlamaIndex 쪽은 공통 규칙의 `request_timeout=120.0` 때문에 120초를 넘는 심판 호출이 실패해 재시도·NaN이 될 수 있고, LangChain 쪽(ChatOllama)은 그 제한이 없다. 두 구현의 NaN 수가 다르면 이것부터 의심한다.
- **num_ctx**: llama-index `Ollama`는 매 호출 모델의 context_length를 `num_ctx`로 보내고, `ChatOllama`는 보내지 않아 Ollama 서버 기본값을 쓴다. 긴 RAGAS 프롬프트에서 LangChain 쪽만 문맥이 잘릴 수 있다(미검증, 서버 버전에 따라 다름).

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/02_ragas_basic/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/02_ragas_basic/llamaindex/main.py
```
Ollama에 `qwen3:8b`, `bge-m3`가 있어야 한다. 말뭉치·청크 규칙·평가셋(EVAL_SET 8개)은 `05_evaluation/01_retrieval_metrics/shared/eval_common.py`를 쓴다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 청크 → 저장 단위 | `Document` | `TextNode`(`excluded_embed_metadata_keys`, `metadata_template`, `text_template`) |
| 검색 + 생성 | `InMemoryVectorStore.similarity_search(k=3)` + `PromptTemplate \| ChatOllama \| StrOutputParser` | `VectorStoreIndex.as_query_engine(similarity_top_k=3, text_qa_template=...)` → `query()` |
| 문맥 본문 꺼내기 | `d.page_content` | `response.source_nodes` → `sn.node.get_text()` |
| 평가 데이터셋 | `EvaluationDataset.from_list([dict])` | `EvaluationDataset(samples=[SingleTurnSample])` |
| 심판 LLM 연결 | `LangchainLLMWrapper(ChatOllama, bypass_temperature=True)` | `LlamaIndexLLMWrapper(Ollama, bypass_temperature=True)` |
| 심판 임베딩 연결 | `LangchainEmbeddingsWrapper(OllamaEmbeddings)` | `LlamaIndexEmbeddingsWrapper(OllamaEmbedding)` |
| 평가 | `ragas.evaluate(..., run_config=RunConfig(timeout=300, max_workers=1, max_retries=2), raise_exceptions=False, show_progress=True)` | 같음 |

지표 클래스는 두 구현 모두 `ragas.metrics`의 레거시 클래스다. ragas 0.4.4에서 DeprecationWarning이 나지만, 새 `ragas.metrics.collections` 클래스는 `ragas.evaluate`가 받지 않는다.

### 설계 차이
- **ragas는 두 라이브러리 위에 얹는 어댑터 방식이다.** ragas 지표는 자기 인터페이스(`BaseRagasLLM`, `BaseRagasEmbeddings`)만 안다. 두 라이브러리 모델 모두 래퍼로 감싸 넘기고, 그다음은 같은 `ragas.evaluate` 경로다. 즉 이 주제에서 두 라이브러리가 실제로 갈라지는 곳은 "RAG를 돌려 샘플을 만드는 부분"과 "래퍼가 모델을 부르는 방식"이다.
- **샘플을 만드는 방식**: LangChain은 검색 결과(`Document` 목록)와 답변 문자열이 따로 나오고, 그것을 dict로 조립한다. LlamaIndex는 `query()` 한 번이 `Response`를 돌려주고, 답변과 근거(`source_nodes`)가 한 객체에 같이 들어 있다. LlamaIndex의 "응답이 출처를 들고 다닌다"는 설계 덕에 평가 샘플 조립이 자연스럽다.
- **통합 함수의 유무**: ragas에는 `ragas.integrations.llama_index.evaluate(query_engine, dataset, ...)`가 있어 QueryEngine을 그대로 받아 질의·샘플 채우기·평가를 한 번에 한다. 이 구현은 그 함수를 쓰지 않았다. 함수 안에서 `LlamaIndexLLMWrapper(llm, run_config)`를 직접 만들어 `bypass_temperature`를 넘길 수 없어서, LangChain과 같은 단계를 직접 밟는다. 다만 설치본 소스상 llama-index `Ollama.achat`은 래퍼가 넘기는 temperature·n·stop kwargs를 무시하고 생성자 값만 보내므로, 통합 함수를 썼어도 실제 temperature는 0이었다. LangChain 쪽 통합(`ragas.integrations.langchain`의 EvaluatorChain)은 LangChain v1에서 사라진 `langchain.chains.base`에 기대어 이 환경에서 쓸 수 없다.
- **래퍼가 temperature를 다루는 방식**: `LangchainLLMWrapper`는 LangChain 모델 객체의 `temperature` 속성을 호출 직전에 직접 바꿨다가 되돌린다(객체 변경). `LlamaIndexLLMWrapper`는 호출 인자(kwargs)로 넘긴다(인자 전달). 그래서 LangChain 쪽은 `bypass_temperature=True`가 없으면 실제로 temperature 0.01/0.3이 Ollama에 가고, LlamaIndex 쪽은 Ollama 클래스가 kwargs를 버려서 이 옵션과 무관하게 0이 간다. 두 구현 모두 `bypass_temperature=True`를 적어 의도를 같게 드러냈다.
- **n개 생성(ResponseRelevancy)**: `ChatOllama`에는 `n` 속성이 없어 `LangchainLLMWrapper`가 같은 프롬프트를 3번 보내 생성 3개를 만든다. `LlamaIndexLLMWrapper`는 n>1을 지원하지 않아 생성 1개만 돌려주고, ragas가 경고를 남긴 채 1개로 계산한다. temperature 0이라 점수는 같고, LangChain 쪽이 질문당 LLM 호출이 2번 더 많다.

### 실행 결과 비교
실행 미검증. 실행하면 두 구현 모두 다음 순서로 출력한다: 질문 8개의 답변과 검색 청크 id → ragas 진행 막대 → 질문별 4지표 표 → NaN 제외 평균 → 지표별 NaN 수. 표 모양은 다르다(LangChain은 Q1~Q8와 짧은 열 이름, LlamaIndex는 질문 앞 25자와 지표 전체 이름). 비교할 때 볼 것:
- 검색 청크 id가 같은지(같은 청크 규칙·본문 임베딩·코사인이라 같아야 한다). 다르면 Context Precision/Recall 차이는 검색 차이에서 온 것이다.
- 같은 청크인데 점수가 다르면 답변 문장 차이(생성 경로가 `ChatOllama` 대 QueryEngine 합성기)와 심판 흔들림, 위의 num_ctx·타임아웃 차이를 의심한다.
- NaN 수가 많은 지표는 평균을 믿지 않는다.

## 더 공부할 것
- 03_synthetic_testset: 사람이 정답을 쓰지 않고 ragas로 평가셋을 만드는 방법과 그 한계.
- 04_tracing: 심판 호출을 추적해 어떤 프롬프트에서 파싱이 실패했는지 직접 보기.
- 심판을 평가 대상보다 큰 모델로 바꾸면 NaN과 자기 평가 편향이 얼마나 줄어드는지 비교해 볼 만하다.
- 실무에서는 LLM 심판 점수를 사람 판정 몇십 건과 대조해(일치율) 심판 자체를 먼저 검증한 뒤에 쓴다.
