# 10 Agentic RAG (네이티브 도구 호출 에이전트)

> **실행 미검증**: 사용자 결정으로 두 구현을 실행하지 않았다. py_compile·import·inspect와 코드·라이브러리 소스 읽기로만 검토했다. 아래에 결과 수치는 없다.

## 개념
기본 RAG는 "질문 → 한 저장소 검색 → 답변"을 한 번만 한다. 질문 하나에 출처가 다른 정보가 섞여 있으면 이 방식으로는 부족하다. 예: "핸드북을 쓴 사람(조직 정보)의 팀은 몇 분 안에 대응하나(보안 문서)". Agentic RAG는 검색을 **도구**로 만들어 LLM에게 넘긴다. LLM은 어느 도구를 어떤 입력으로 부를지 정하고, 결과를 보고 또 부를지 답할지를 반복해서 정한다.

06_react_rag(텍스트 ReAct)와 다른 점은 **네이티브 도구 호출(function calling)**을 쓴다는 것이다. 모델이 `Action: ...` 같은 글을 쓰고 코드가 그것을 파싱하는 대신, 채팅 API의 `tools` 필드로 도구 스키마(이름·설명·인자 JSON 스키마)를 받는다. 모델은 구조화된 `tool_calls`(이름 + JSON 인자)를 돌려준다. 파싱 오류가 없고, 도구 설명이 곧 모델이 도구를 고르는 근거가 된다.

이 주제의 도구 3개는 성격이 다르다.
- `search_security`, `search_hr`: 출처별로 나눈 벡터 저장소의 top 3 검색이다. 저장소를 나눴기 때문에 "어디를 검색할지"는 에이전트가 정한다.
- `lookup_org`: 조직 정보 파일에서 이름·팀명이 들어간 줄을 찾는 **임베딩 없는 문자열 검색**이다. 사람 이름처럼 정확히 일치해야 하는 조회에는 벡터 검색보다 확실하다. 에이전트 입장에서는 이것도 "이름·설명·인자 스키마를 가진 함수"일 뿐이다.

```mermaid
flowchart LR
    Q[질문 + SYSTEM_PROMPT] --> M[LLM 호출<br/>tools 스키마 함께 전달]
    M -- tool_calls 있음 --> T[도구 실행<br/>search_security / search_hr / lookup_org]
    T -- 도구 결과를 대화에 추가 --> M
    M -- tool_calls 없음 --> A[최종 답변 + 근거 청크 id]
    M -. LLM 호출 6번 넘음 .-> X[중단]
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 04_rag/10_agentic_rag/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/10_agentic_rag/llamaindex/main.py
```
- 준비: Ollama에 `qwen3:8b`(도구 호출 지원)와 `bge-m3`가 있어야 한다.
- 말뭉치: `data/chunking/it_security_handbook.md`(보안 저장소), `data/parsing/remote_work_policy.txt`와 `data/parsing/onboarding_guide.md`(HR 저장소). 조직 정보는 `data/graph/company_org.txt`다.
- 청크: 두 구현이 같은 청크를 쓰도록 문단 단위로 직접 나눈다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 청크·저장소 | `Document` + `InMemoryVectorStore`(출처별 2개) | `TextNode` + `VectorStoreIndex`(기본 인메모리, 출처별 2개) |
| 검색 | `similarity_search_with_score(k=3)` | `as_retriever(similarity_top_k=3).retrieve()` |
| 도구 정의 | `@tool("이름", description=...)` (main 안 클로저) | `FunctionTool.from_defaults(fn=, name=, description=)` |
| LLM | `ChatOllama(temperature=0, reasoning=False)` | `Ollama(temperature=0, thinking=False, request_timeout=120.0)` |
| 에이전트 | `create_agent(llm, tools, system_prompt=...)` → LangGraph `CompiledStateGraph` | `FunctionAgent(tools=, llm=, system_prompt=)` → Workflow |
| 실행·관찰 | `agent.stream(..., stream_mode="updates")` → `AIMessage.tool_calls`, `ToolMessage` | `agent.run(...)` → `handler.stream_events()` → `ToolCall`, `ToolCallResult` |
| 반복 한도 | `config={"recursion_limit": 12}` | `run(..., max_iterations=7)` |
| 한도 초과 | `GraphRecursionError` | `WorkflowRuntimeError`(코드는 `Exception`으로 잡음) |
| 최종 답 | `tool_calls` 없는 마지막 `AIMessage.content` | `await handler` → `AgentOutput.response.content` |

두 구현에서 같은 것:
- `SYSTEM_PROMPT`, `QUESTIONS`, 도구 이름·설명이 글자 그대로 같다.
- 모델이 받는 도구 인자 스키마가 같다. 검색 도구는 `{query: string}`, `lookup_org`는 `{keyword: string}`이다. LlamaIndex 쪽에만 pydantic `title` 필드가 더 붙는다.

### 설계 차이

**1. 루프를 무엇으로 표현하나: 그래프 vs 이벤트 워크플로**

같은 "LLM 호출 → 도구 실행 → 다시 LLM" 루프를 두 라이브러리가 다른 실행 모델로 만든다.
- LangChain `create_agent`는 루프를 **LangGraph 상태 그래프**로 만든다. 노드는 `model`과 `tools`이고, 상태는 `messages` 리스트 하나다. 각 노드는 상태에 메시지를 덧붙인다. `model` 뒤의 조건 간선이 `tool_calls`가 있으면 `tools`로, 없으면 끝으로 보낸다. 도구 호출이 여러 개면 `Send`로 같은 단계에서 나란히 실행한다. 미들웨어를 넣으면 `before_model`·`after_model` 같은 노드가 그래프에 더해진다.
- LlamaIndex `FunctionAgent`는 루프를 **이벤트 기반 Workflow**로 만든다. `@step` 메서드들이 `AgentInput → AgentSetup → AgentOutput → ToolCall → ToolCallResult → AgentInput …` 이벤트를 주고받는다. 대화는 `Context` 안의 메모리(`ChatMemoryBuffer`)에 쌓인다. 같은 Workflow 위에서 여러 에이전트가 넘겨주기를 하는 `AgentWorkflow`로 바로 확장된다.

관찰 방식도 이 차이를 따른다. LangChain은 "어느 노드가 상태에 무엇을 더했나"(`{"model": {...}}`, `{"tools": {...}}`)를 스트림으로 받는다. LlamaIndex는 "어떤 이벤트가 났나"(`ToolCall`, `ToolCallResult`, `AgentOutput`)를 스트림으로 받는다.

**2. 반복 한도를 세는 단위가 다르다 (12 ↔ 7이 같은 이유)**

설치된 소스로 확인했다(langgraph 1.2, llama-index-core 0.14.26).
- LangGraph `recursion_limit`은 **superstep 수**를 센다. 새 실행에서는 `stop = recursion_limit + 1`이 되고, step 0(`__start__`)부터 12까지 13개 superstep이 돈다.
  - `model`은 step 1·3·5·7·9·11, `tools`는 step 2·4·…·12에서 돈다. 그래서 LLM 호출은 최대 **6번**이다.
  - 6번째 응답에도 `tool_calls`가 있으면 도구까지 실행한 뒤 `GraphRecursionError`가 난다.
- LlamaIndex `max_iterations`는 **LLM 응답 수**를 센다. 응답을 받을 때마다 1을 더하고, `횟수 >= max_iterations`이면 그 응답을 처리하기 **전에** 오류를 낸다(`early_stopping_method="force"` 기본값).
  - 7로 두면 응답 1~6은 처리되고, 7번째 응답은 최종 답이어도 버려진다.
- 결과: 답에 쓰일 수 있는 LLM 응답은 두 구현 모두 6개까지다. 한도를 넘을 때만 다르다. LlamaIndex는 7번째 LLM 호출을 한 번 더 하고 버리고, LangChain은 그 호출을 하지 않는다.
- LlamaIndex에는 `early_stopping_method="generate"`도 있다. 한도에 닿으면 예외를 내는 대신 "지금까지 정보로 답하라"는 프롬프트로 마지막 답을 한 번 만든다. LangChain `create_agent`에서 비슷한 동작을 원하면 미들웨어(모델 호출 횟수 제한 등)를 써야 한다.

**3. 도구를 만드는 방식**
- LangChain `@tool`은 함수를 `BaseTool`로 바꾸고 타입 힌트로 인자 스키마를 만든다. 검색 도구가 저장소를 잡아야 해서 `main` 안의 클로저로 정의했다.
- LlamaIndex `FunctionTool.from_defaults`도 함수 시그니처로 스키마를 만든다. `description`을 주면 docstring 대신 그 문장을 그대로 쓴다. 저장소를 감싸는 팩토리 함수(`make_search_tool`)로 도구를 만든다.
- LlamaIndex에는 쿼리 엔진을 바로 도구로 바꾸는 `QueryEngineTool`도 있다. 이 구현은 쓰지 않았다. 그 도구는 검색 결과가 아니라 "합성된 답변"을 돌려주기 때문이다. 이 주제는 두 구현 모두 `"[id] text"` 줄을 그대로 돌려줘서, 근거 청크 id를 최종 답변까지 끌고 가게 했다.

**4. 상태 격리**
- LangChain: checkpointer를 주지 않으면 `stream` 호출마다 새 상태로 시작한다. `thread_id`와 checkpointer를 주면 대화가 이어진다.
- LlamaIndex: `run()`에 `ctx`를 주지 않으면 매번 새 `Context`(메모리·반복 횟수)를 만든다. 같은 `Context`를 넘기면 대화가 이어진다.
- 이 구현은 두 쪽 모두 질문마다 새로 시작한다.

**5. 작은 차이 (검토 권고로 남김)**
- `lookup_org`에 빈 문자열이 들어오면 LangChain은 모든 줄을, LlamaIndex는 "결과 없음"을 돌려준다. 다른 입력에서는 같다. 조직 파일에는 빈 줄·앞뒤 공백이 없음을 확인했다.
- 한도 초과 처리: LangChain은 `GraphRecursionError`만 잡고, LlamaIndex는 `Exception` 전체를 잡는다. 그래서 LlamaIndex는 Ollama 연결 오류도 "에이전트 중단"으로 표시된다.
- 근거 id 출력: 두 구현 모두 "최종 답변 문자열에 들어 있는 청크 id"를 보여 준다. LlamaIndex는 "도구가 돌려준 청크 id"를 하나 더 보여 준다.
- 도구 결과 print 형식이 조금 다르다. LangChain은 줄바꿈을 `⏎`로 바꾸고, LlamaIndex는 `repr`로 찍는다.

### 실행 결과 비교
실행 미검증이다. 실행하면 아래를 비교해 보면 된다.
- 질문 1(lookup_org + search_security): 에이전트가 먼저 핸드북 작성자를 `lookup_org`나 `search_security`로 찾는지 본다. 그다음 그 사람의 팀 이름으로 `lookup_org`를 다시 부르는지, 대응 시간은 `search_security`로 찾는지 본다. 도구 호출 순서와 횟수가 두 구현에서 같은지도 본다.
- 질문 2(search_hr + lookup_org): 계정 발급 팀을 온보딩 문서에서 찾은 뒤, 그 팀 이름(예: 문서에 적힌 팀명 그대로)을 `keyword`로 넘기는지 본다. 팀명을 조금 다르게 쓰면 문자열 검색이 "결과 없음"을 돌려준다. 그때 모델이 입력을 바꿔 다시 부르는지도 본다.
- 질문 3(search_security만): 도구를 하나만 부르고 끝내는지, 불필요하게 다른 도구까지 부르는지 본다.
- 두 구현이 같은 모델(`qwen3:8b`, temperature=0)을 써도 래퍼가 만드는 요청이 달라 도구 호출 경로가 다를 수 있다. LangChain `ChatOllama`와 LlamaIndex `Ollama`는 메시지·도구 스키마 직렬화가 조금 다르다. 예: LlamaIndex 스키마의 `title`.

## 더 공부할 것
- `create_agent`의 `middleware`로 도구 호출 횟수 제한·사람 승인(human-in-the-loop)을 넣는 방법. 다음은 LlamaIndex `AgentWorkflow`로 에이전트 여러 개(보안 담당·HR 담당)를 나눠 넘겨주기를 하는 구성이다.
- 도구 설명은 모델이 도구를 고르는 유일한 단서다. 설명을 바꿔 가며 도구 선택이 어떻게 달라지는지 보면 프롬프트 설계 감각이 생긴다.
- 문자열 검색 도구는 표기가 조금만 달라도 놓친다. 조직 정보가 커지면 그래프 DB 조회로 바꾸는 쪽이 낫다(→ `03_database`의 Neo4j 주제, `04_rag/11_graph_rag`).
- 에이전트는 LLM 호출이 여러 번이라 느리고 비싸다. 단순한 질문은 라우팅으로 기본 RAG에 보내는 구성과 함께 쓴다(→ `04_rag/09_adaptive_rag`).
