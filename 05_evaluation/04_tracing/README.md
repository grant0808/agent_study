# 추적(Tracing): Arize Phoenix + OpenInference

> 실행 미검증: 사용자 결정으로 코드와 docker를 실행하지 않았다. 아래 span 이름과 트리는 설치본 계측기 소스(arize-phoenix-otel 0.17.3, openinference-instrumentation-langchain 0.1.91, openinference-instrumentation-llama-index 4.7.12, llama-index-core 0.14.26)에서 읽은 예상치이며, 결과 수치는 없다.

## 개념
- **trace**는 요청 한 번의 전체 기록이고, **span**은 그 안의 단계 하나(검색, 프롬프트 만들기, LLM 호출)다. span은 부모-자식 관계로 트리를 이루고, 각 span에 시작·끝 시각과 속성(입력, 출력, 토큰 수)이 붙는다.
- OpenTelemetry(OTel)는 이 trace·span의 표준 형식과 전송 규약(OTLP)이다. **OpenInference**는 그 위에 LLM 앱용 속성 규칙(span kind: CHAIN·RETRIEVER·LLM·EMBEDDING, `llm.input_messages`, `llm.token_count.*`, `retrieval.documents` 등)을 얹은 것이다.
- **TracerProvider**는 span을 만들고 내보내는 공장이다. `phoenix.otel.register()`가 Phoenix로 OTLP 전송하도록 설정된 provider를 만들어 준다. `batch=False`는 span이 끝날 때마다 바로 보낸다.
- **Instrumentor**는 라이브러리 내부에 훅을 걸어 코드 수정 없이 span을 만든다. 여기에 직접 만든 span(`rag_session`)을 얹으면, 계측기가 "현재 OTel 컨텍스트"를 부모로 삼기 때문에 두 질문이 한 trace로 묶인다.

```mermaid
flowchart LR
  A[main.py] -->|register + instrument| B[TracerProvider]
  A -->|rag_session 안에서 질문 2개| C[RAG 체인/QueryEngine]
  C -->|자동 span| B
  B -->|OTLP HTTP /v1/traces| D[Phoenix :6006]
```

### 왜 Langfuse 대신 Phoenix인가
- 셀프호스팅이 컨테이너 1개(SQLite 내장)로 끝난다. Langfuse는 웹 서버 외에 DB 등 여러 컨테이너가 필요하다.
- OpenInference 계측기(`LangChainInstrumentor`, `LlamaIndexInstrumentor`)가 두 라이브러리를 모두 지원하므로 같은 서버·같은 속성 규칙으로 두 구현을 나란히 비교할 수 있다.

## 실행
```
# 1) Phoenix 서버 띄우기 (데이터는 storage/05_evaluation__04_tracing__phoenix 에 남는다)
docker compose -f 05_evaluation/04_tracing/shared/docker-compose.yml up -d

# 2) 구현 실행 (Ollama에 qwen3:8b, bge-m3 필요)
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/04_tracing/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/04_tracing/llamaindex/main.py

# 3) http://localhost:6006 에서 프로젝트 05_tracing_langchain / 05_tracing_llamaindex 선택

# 4) 종료 (볼륨 데이터는 남는다)
docker compose -f 05_evaluation/04_tracing/shared/docker-compose.yml down
```
- 이미지: `arizephoenix/phoenix:22.3.0`, 포트 6006(UI·HTTP OTLP), 4317(gRPC OTLP), `PHOENIX_WORKING_DIR=/mnt/data`.
- 환경 변수: `PHOENIX_ENDPOINT`(기본 `http://localhost:6006/v1/traces`, `.env.example` 참고).
- 공통 입력: 01_retrieval_metrics/shared의 청크(MAIN_CORPUS 3개 문서), top 3, ANSWER_PROMPT, 질문 2개("로그인에 몇 번 연속 실패하면 계정이 잠기나요?", "재택근무는 일주일에 몇 번까지 할 수 있나요?").

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| provider 설정 | `register(project_name, endpoint, batch=False)` | `register(project_name, endpoint, batch=False)` |
| 계측기 | `LangChainInstrumentor().instrument(tracer_provider=...)` | `LlamaIndexInstrumentor().instrument(tracer_provider=...)` |
| 저장소·검색 | `InMemoryVectorStore` + `as_retriever(search_kwargs={"k": 3})` | `VectorStoreIndex(nodes)` + `as_query_engine(similarity_top_k=3)` |
| 문맥 형식 `[id] 본문` | `RunnableLambda(format_context)` | `TextNode`의 `metadata_template`·`text_template` |
| 프롬프트 | `PromptTemplate.from_template(ANSWER_PROMPT)` (`{context}`, `{question}`) | `PromptTemplate(ANSWER_PROMPT)` as `text_qa_template` (`{context_str}`, `{query_str}`) |
| LLM | `ChatOllama(reasoning=False)` | `Ollama(thinking=False)` |
| 사용자 span | `tracer.start_as_current_span("rag_session")` + `question_count=2` | 같음 |
| 마무리 | `tracer_provider.force_flush()` | 같음 |

### 설계 차이: 계측기가 무엇을 span으로 보는가
- **LangChain: 콜백 → Runnable run 하나 = span 하나.** 계측기는 LangChain 콜백(run 시작·끝)을 받아 span으로 바꾼다. span 이름은 run 이름(`Runnable.get_name()` 또는 `run_name`), kind는 run_type에서 정한다(retriever→RETRIEVER, llm→LLM, 그 밖 prompt·parser·lambda→CHAIN). 파이프(`|`)로 이은 조각 하나하나가 span이 되므로 트리 모양이 곧 체인 구성이다. 임베딩 모델은 Runnable이 아니어서 span이 없다.
- **LlamaIndex: instrumentation dispatcher → `@dispatcher.span` 메서드 호출 하나 = span 하나.** 계측기는 LlamaIndex 자체의 dispatcher에 span 핸들러를 등록한다. span 이름은 `{실제 클래스}.{메서드}`(예: `VectorIndexRetriever.retrieve`). `DispatcherSpanMixin`이 하위 클래스의 구현 메서드까지 자동으로 감싸므로 공개 메서드와 내부 `_retrieve`·`_query` 같은 메서드가 겹겹이 보이고, 임베딩 호출도 EMBEDDING span이 된다.
- 결과적으로 LangChain 트리는 "내가 조립한 파이프 모양", LlamaIndex 트리는 "프레임워크 내부 호출 스택 모양"을 보여 준다.

### 계측 시점과 trace 수
두 구현 모두 인덱스·저장소를 만들기 **전에** 계측을 켠다. 그래도 프로젝트에 쌓이는 trace 수가 다를 것으로 예상된다.
- LangChain: `add_documents`의 임베딩은 span이 생기지 않는다(임베딩이 Runnable이 아님). trace 1개(`rag_session`).
- LlamaIndex: `VectorStoreIndex(nodes)`가 부르는 `OllamaEmbedding.get_text_embedding_batch`가 부모 없는 span이라 별도 trace가 된다(이 말뭉치는 insert_batch_size 2048 안이라 한 번). trace 2개(인덱스 임베딩 + `rag_session`).

### 예상 span 트리
LangChain(프로젝트 `05_tracing_langchain`):
```
rag_session                                   사용자 span, question_count=2
├─ rag_chain                        CHAIN     질문 1
│  ├─ RunnableParallel<context,question>  CHAIN
│  │  ├─ RunnableSequence           CHAIN
│  │  │  ├─ VectorStoreRetriever    RETRIEVER retrieval.documents: 청크 3개(점수 없음)
│  │  │  └─ format_context          CHAIN
│  │  └─ RunnablePassthrough        CHAIN
│  ├─ PromptTemplate                CHAIN     템플릿과 변수
│  ├─ ChatOllama                    LLM       입력 메시지, 모델 이름, 토큰 수
│  └─ StrOutputParser               CHAIN
└─ rag_chain                        CHAIN     질문 2, 같은 구조
```

LlamaIndex(프로젝트 `05_tracing_llamaindex`, 순서·중첩은 실제와 다를 수 있음):
```
OllamaEmbedding.get_text_embedding_batch      EMBEDDING  별도 trace(인덱스 구축)

rag_session                                   사용자 span, question_count=2
└─ RetrieverQueryEngine.query       CHAIN     질문마다 하나
   └─ RetrieverQueryEngine._query
      ├─ VectorIndexRetriever.retrieve        RETRIEVER  청크 3개와 점수
      │  └─ VectorIndexRetriever._retrieve
      │     └─ OllamaEmbedding.get_query_embedding  EMBEDDING
      └─ CompactAndRefine.synthesize          CHAIN
         └─ CompactAndRefine.get_response (Refine.get_response가 한 번 더 중첩될 수 있음)
            └─ Ollama.predict → Ollama.chat   LLM  입력 메시지, 토큰 수
```

### Phoenix UI에서 볼 것
| 볼 것 | LangChain | LlamaIndex |
| --- | --- | --- |
| span 트리 | `rag_session` 아래 `rag_chain` 2개, 파이프 조각별 span | `rag_session` 아래 `RetrieverQueryEngine.query` 2개, 클래스.메서드 span. 인덱스 임베딩 trace가 따로 하나 |
| 검색 결과 | `VectorStoreRetriever` span의 문서 3개(본문·metadata) | `VectorIndexRetriever.retrieve` span의 청크 3개와 점수 |
| LLM 입력 프롬프트 | `ChatOllama` span의 input messages(ANSWER_PROMPT가 채워진 전문). 템플릿 자체는 `PromptTemplate` span | `Ollama.chat` span의 input messages(같은 전문) |
| 토큰 수 | `ChatOllama` span의 `llm.token_count.prompt/completion/total`(ChatOllama의 `usage_metadata`에서) | `Ollama.chat` span의 같은 속성(Ollama 응답의 `prompt_eval_count`·`eval_count`를 `raw["usage"]`로 옮긴 값에서) |
| 지연 시간 | 각 span의 latency. 질문 임베딩 시간은 `VectorStoreRetriever`에 포함 | 각 span의 latency. 질문 임베딩은 `get_query_embedding` span으로 따로 보임 |
| 사용자 속성 | `rag_session`의 `question_count=2` | 같음 |

### 의도된 차이
- 출력: LlamaIndex만 질문별 근거 청크 id를 함께 print한다. LangChain 체인은 `StrOutputParser`로 답 문자열만 돌려주기 때문이다(명세는 답만 요구). LangChain에서 근거는 Phoenix의 `VectorStoreRetriever` span에서 본다.
- LangChain은 04_rag처럼 점수를 붙이는 `@chain` retriever 대신 `as_retriever()`를 쓴다. `@chain` 함수는 run_type이 chain이라 RETRIEVER span과 문서 목록이 기록되지 않기 때문이다. 그래서 점수는 출력하지 않는다.
- LangChain 루트 체인에 `run_name="rag_chain"`을 붙여 내부 `RunnableSequence`와 이름이 겹치지 않게 했다.

### 실행 결과 비교
실행 미검증. 위 실행 순서대로 돌린 뒤 두 프로젝트의 trace 수, 트리 깊이, LLM span의 프롬프트 전문과 토큰 수, 질문별 지연 시간을 비교한다.

## 더 공부할 것
- `batch=True`(BatchSpanProcessor): 운영에서는 일괄 전송이 기본이다. 이때는 종료 전 `force_flush()`가 없으면 마지막 span이 사라질 수 있다.
- `separate_trace_from_runtime_context=True`로 계측기를 켜면 `rag_session` 아래로 묶이지 않고 질문마다 별도 trace가 된다. 차이를 직접 비교해 볼 것.
- Phoenix에서 trace를 데이터셋으로 모아 평가(02_ragas_basic의 지표)와 연결하기.
- span 속성에 프롬프트·문서 전문이 남으므로 민감 정보가 있는 문서는 마스킹(OpenInference `TraceConfig`의 hide 옵션)을 검토한다.
