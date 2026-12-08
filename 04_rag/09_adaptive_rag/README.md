# Adaptive RAG (질문 분류 → 전략 선택)

## 개념
모든 질문에 같은 RAG 파이프라인을 쓰면 낭비가 생기거나 품질이 모자란다. "파이썬 리스트 길이" 같은 일반 지식 질문은 사내 문서를 찾을 필요가 없다. 반대로 "재택 신입 개발자의 첫 주 계정·보안 수칙"처럼 여러 문서를 모아야 하는 질문은 한 번 검색해서는 근거가 부족하다.

Adaptive RAG는 LLM 라우터가 질문을 먼저 분류하고, 분류 결과에 맞는 전략 하나만 실행한다.
- `no_retrieval`: 검색 없이 LLM이 바로 답한다. LLM 2회(라우터 포함).
- `single`: top 3 검색 → ANSWER_PROMPT. LLM 2회.
- `multi_step`: DECOMP_PROMPT로 하위 질문 2~3개 생성 → 하위 질문마다 top 2 검색·하위 답변 → SYNTH_PROMPT로 종합. LLM 1 + 1 + (하위 질문 수) + 1회.

라우터는 자유 텍스트가 아니라 구조화 출력(`route: Literal[...]`, `reason: str`)으로 받는다. 그래서 분기 키를 파싱하지 않고 바로 쓴다. 이 주제의 핵심은 전략별 LLM 호출 수와 시간(비용)을 답변 품질과 함께 보는 것이다. 단, 라우터가 잘못 분류하면 비싼 경로를 건너뛰거나 쓸데없이 타게 된다는 점을 기억한다.

```mermaid
flowchart LR
    Q[질문] --> R["라우터 (구조화 출력 route·reason)"]
    R -->|no_retrieval| D[DIRECT_PROMPT 바로 답변]
    R -->|single| S[top 3 검색 → ANSWER_PROMPT]
    R -->|multi_step| M[DECOMP → 하위 질문별 top 2 검색·답변]
    M --> Y[SYNTH_PROMPT 종합]
    D --> A[답변 + 전략·LLM 호출 수·시간]
    S --> A
    Y --> A
```

## 실행
루트에서 실행한다. Ollama(`qwen3:8b`, `bge-m3`)가 켜져 있어야 한다.

```
PYTHONIOENCODING=utf-8 uv run python 04_rag/09_adaptive_rag/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/09_adaptive_rag/llamaindex/main.py
```

출력은 질문마다 라우팅 결과와 이유, 검색된 청크 id·코사인 점수·본문 앞 60자, (multi_step이면) 하위 질문과 하위 답변, 전략·LLM 호출 수·걸린 시간, 근거 청크와 답변이다. 마지막에 요약 표를 출력한다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 청크 | 직접 분할 `load_chunks` → `Document` | 같은 규칙의 `load_chunks` → `TextNode`(metadata 키 전부 임베딩·LLM 제외) |
| 저장·검색 | `InMemoryVectorStore.similarity_search_with_score(k=3/2)` | `VectorStoreIndex(nodes).as_retriever(similarity_top_k=3/2)` + `aretrieve` |
| 라우터 | `PromptTemplate \| llm.with_structured_output(Route)` (기본 method `json_schema`) | `llm.astructured_predict(Route, PromptTemplate(ROUTER_PROMPT), ...)` |
| 흐름 정의 | `StateGraph(RagState)` + `add_node` | `Workflow` 하위 클래스 + `@step` 메서드 |
| 분기 | `add_conditional_edges("route", lambda s: s["route"], [...])` | `route` step이 `NoRetrievalEvent \| SingleEvent \| MultiStepEvent` 중 하나를 반환 |
| 생성 | `PromptTemplate \| llm \| StrOutputParser()` | `llm.acomplete(PROMPT.format(...))` |
| LLM 호출 수 | 상태 키 `llm_calls`를 노드마다 더해 돌려줌 | 이벤트 필드 `llm_calls`로 넘기고 `StopEvent.result`에 담음 |
| 종료 | 전략 노드 → `END` | 전략 step → `StopEvent` |
| 실행 | `app.invoke({...})` (동기) | `await wf.run(question=...)` (비동기, `timeout=None`) |

### 설계 차이
**분기를 그래프의 엣지로 표현하는가, 이벤트 타입으로 표현하는가.**
- LangGraph는 노드와 엣지를 명시적으로 등록한다. 노드 함수는 공유 상태(`RagState` TypedDict)를 받아 바꾼 키만 돌려주고, LangGraph가 그 값을 상태에 합친다. 분기는 `add_conditional_edges`의 라우팅 함수가 고르고, 이 구현에서는 상태의 `route` 값이 곧 다음 노드 이름이다. 그래프 구조가 `compile()` 시점에 정해지므로 그림으로 그리거나 검증하기 쉽다.
- LlamaIndex `Workflow`에는 엣지 등록이 없다. 각 `@step`이 받는 이벤트 타입이 연결을 정한다. `route` step의 반환 타입을 `A | B | C`로 적고 그중 하나를 내보내면, 그 이벤트를 받는 step만 실행된다. 즉 "어느 이벤트 클래스를 만드는가"가 조건부 엣지 역할을 한다. 공유 상태 대신 이벤트가 데이터를 실어 나르므로, 이 구현은 `llm_calls`를 이벤트 필드로 넘긴다. 연결 검증은 `run()` 시점에 한다.
- 구조화 출력은 두 라이브러리 모두 내부적으로 Pydantic JSON 스키마를 Ollama `format`에 넘기고 응답을 Pydantic으로 검증한다. 겉 API만 다르다(Runnable 래핑 vs LLM 메서드). 스키마를 어기면 두 구현 모두 폴백 없이 예외로 멈춘다(LangChain `OutputParserException`, LlamaIndex `ValidationError`).

**RouterQueryEngine이라는 대안.** LlamaIndex에는 이 패턴을 위한 기성 구성 요소 `RouterQueryEngine`이 있다. 여러 `QueryEngineTool`을 만들고 각각에 설명(description)을 붙이면, 선택기(`LLMSingleSelector`, `PydanticSingleSelector` 등)가 "선택지 설명 목록 + 질문"을 LLM에 보여 주고 하나를 고른다. 이 주제에서 쓰지 않은 이유는 다음과 같다.
- 선택 프롬프트 형식이 고정돼 있어 명세의 ROUTER_PROMPT를 글자 그대로 쓸 수 없다. 두 구현의 공정한 비교가 깨진다.
- 분류 이유(`reason`)를 우리 스키마로 받기 어렵다.
- "검색 없음"과 "분해 후 종합" 경로도 각각 query engine으로 감싸야 한다(예: 분해 경로는 `SubQuestionQueryEngine`). 그러면 내부 프롬프트도 라이브러리 기본값으로 바뀐다.

실무에서 프롬프트를 세밀하게 통제할 필요가 없다면 `RouterQueryEngine`이 더 짧다. 대신 분류 기준은 "도구 설명을 어떻게 쓰느냐"로 옮겨 간다. LangChain 쪽에서는 이런 기성 라우터 대신 LangGraph로 직접 그리는 방식이 표준이다.

### 실행 결과 비교
**실행 미검증.** 사용자 결정으로 두 main.py를 실행하지 않았다(Ollama 접속 없음). 확인한 것은 py_compile, 모듈 import, 두 구현의 프롬프트·질문 상수가 서로 같고 명세와도 글자 단위로 같은지, 라이브러리 소스 inspect, 코드 대조뿐이다. 결과 수치는 없다. 위 실행 명령으로 돌린 뒤 다음을 비교해 볼 것:
- 세 질문이 기대대로(no_retrieval / single / multi_step) 분류되는가. 두 구현의 라우터 입력이 같으므로 분류도 같아야 한다.
- 전략별 LLM 호출 수(2 / 2 / 5~6)와 시간 차이.
- multi_step의 하위 질문이 계정 발급과 보안 수칙을 따로 겨냥하는가. 근거 청크가 여러 파일에 걸치는가.

알려진 사소한 차이(결과에 영향 없을 것으로 본다): 요약 표의 열 구성, multi_step 하위 답변 출력 길이(LangChain 100자, LlamaIndex 전체), `Route` docstring(JSON 스키마 description)이 다르다.

## 더 공부할 것
- 라우터 오분류 대비: 신뢰도가 낮으면 single로 떨어뜨리거나, 검색 결과가 빈약하면 multi_step으로 올리는 피드백 루프(07_self_rag·08_crag와 결합).
- 분류기를 LLM 대신 작은 분류 모델이나 임베딩 유사도로 바꿔 라우터 비용 자체를 줄이기.
- 하위 질문 검색·답변의 병렬화: LangGraph `Send`, LlamaIndex Workflow의 여러 이벤트 발행·`ctx.collect_events`.
- 10_agentic_rag: 고정된 세 경로 대신 에이전트가 도구 호출로 경로를 스스로 정하는 방식과 비교.
