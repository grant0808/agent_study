# 06_react_rag — ReAct RAG

> **실행 미검증**: 사용자 결정에 따라 두 main.py를 실행하지 않았다. py_compile, import, inspect, 코드 읽기로만 확인했다. 아래에 실행 결과 수치는 없다.

## 개념
ReAct는 LLM이 `Thought → Action → Action Input → Observation`을 텍스트로 반복하면서 도구를 부르고, 충분하면 최종 답을 쓰는 방식이다. 여기서는 검색 도구를 문서 묶음별로 둘로 나눴다. `search_security`는 정보보안 핸드북을, `search_hr`는 재택근무 지침과 온보딩 문서를 검색한다. LLM은 질문을 읽고 어느 저장소를 검색할지 도구 이름으로 고른다. 질문이 두 문서에 걸치면 도구를 차례로 부른다.

도구 호출 API(function calling)를 쓰지 않고, 프롬프트에 적은 형식을 파서가 읽어 도구를 실행한다. 모델이 형식을 어기면(Action 누락, 잘못된 Action Input) 파싱 오류가 나므로 오류를 어떻게 복구하고 반복 횟수를 어디서 끊을지가 중요하다.

```mermaid
flowchart LR
    Q[질문] --> T[Thought]
    T --> A["Action + Action Input"]
    A -->|파서| Tool{"search_security / search_hr"}
    Tool --> O["Observation: [id] text 줄"]
    O --> T
    T -->|충분| F["최종 답변 + 근거 id"]
    A -.->|형식 오류| E[오류 안내 후 재시도]
    E -.-> T
```

공통 조건은 다음과 같다.
- 청크: 두 구현이 같은 규칙으로 직접 분할한다.
- 검색: 도구마다 별도 인메모리 벡터 저장소에서 top 3을 코사인 유사도로 찾고, 결과를 `"[id] text"` 줄로 이어 돌려준다.
- 반복 한도: 최대 6회.
- 모델: qwen3:8b(thinking 끔)와 bge-m3.
- 지시문: 근거 청크 id를 답에 넣으라는 한국어 지시문(`INSTRUCTIONS`)이 두 구현에서 글자까지 같다.

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 04_rag/06_react_rag/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/06_react_rag/llamaindex/main.py
```
Ollama에 `qwen3:8b`와 `bge-m3`가 있어야 한다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 청크 | `Document`(직접 분할) | `TextNode`(직접 분할, `excluded_embed/llm_metadata_keys`) |
| 저장소·검색 | `InMemoryVectorStore.similarity_search_with_score` | `VectorStoreIndex(nodes).as_retriever(similarity_top_k=3)` |
| 도구 | `Tool(name, func, description)` | `FunctionTool.from_defaults(fn, name, description)` |
| 에이전트 | `create_react_agent`(langchain_classic) + `AgentExecutor` | `ReActAgent`(llama_index.core.agent.workflow) |
| 프롬프트 | `PromptTemplate.from_template(REACT_PROMPT)`(전체를 직접 작성) | 기본 ReAct 헤더 + `ReActChatFormatter.from_defaults(context=INSTRUCTIONS)` |
| Action Input | 문자열 한 줄 | JSON kwargs (`{"query": "..."}`) |
| 파싱 오류 | `handle_parsing_errors=True` → 오류 문구가 Observation으로 들어가고, intermediate_steps에 `_Exception`으로 남는다 | 옵션 없이 기본으로 처리한다. 형식 안내를 user 메시지(`retry_messages`)로 넣어 재시도한다 |
| 반복 한도 | `AgentExecutor(max_iterations=6)`. 넘으면 "Agent stopped due to iteration limit or time limit." 문자열을 돌려준다 | `agent.run(..., max_iterations=6)`. 넘으면 `WorkflowRuntimeError`가 나고, 구현이 잡아서 출력한다 |
| 과정 보기 | `verbose=True`, `return_intermediate_steps=True` | `handler.stream_events()`의 `AgentStream`·`ToolCall`·`ToolCallResult` |

### 설계 차이
- **루프의 주인**: LangChain은 프롬프트, LLM, 출력 파서를 Runnable 하나로 묶고(`create_react_agent`), 실행기(`AgentExecutor`)가 바깥에서 도구 실행과 scratchpad 누적을 맡는다. 프롬프트 문자열 전체를 사용자가 쥐고 있다. LlamaIndex는 에이전트가 워크플로 한 단계(`take_step`)로 돌고, 프롬프트는 formatter가 헤더, 도구 설명, 대화 기록, 이전 추론 단계를 조립한다. 사용자는 정해진 자리(`context`)만 채운다.
- **지시문 넣는 자리**: llama-index-core 0.14.26의 `ReActAgent.take_step`은 첫 system 메시지를 떼어 내고 쓰지 않는다. 그래서 `system_prompt`로 준 지시문은 LLM에 가지 않고, formatter의 `context`에 넣어야 한다. LangChain은 지시문을 프롬프트 맨 앞에 그대로 이어 붙였다.
- **도구 입력의 모양**: LangChain의 단일 입력 ReAct는 `Action Input:` 뒤 텍스트를 그대로 도구 문자열로 넘긴다. 파서는 공백과 `"`만 떼므로, 구현은 도구 안에서 줄바꿈이 섞인 따옴표를 한 번 더 지운다. LlamaIndex는 함수 시그니처로 인자 스키마를 만들고 JSON을 요구한다. 그래서 인자가 여러 개여도 되지만, JSON을 틀리는 형식 오류가 하나 더 생길 수 있다.
- **실패를 다루는 방식**: 둘 다 파싱 오류를 LLM에 되돌려 다시 쓰게 한다. 이 재시도도 반복 횟수를 쓴다. 한도에 닿으면 LangChain은 정상 종료처럼 고정 문자열을 돌려주고, LlamaIndex는 예외를 던진다(`early_stopping_method="generate"`로 바꾸면 마지막 답을 생성한다).

### 실행 결과 비교
실행 미검증이라 결과가 없다. 위 실행 명령으로 돌린 뒤 다음을 비교하면 된다.
- 질문 1("SMS 인증을 써도 되나요?"): `search_security` 하나만 부르는지 본다.
- 질문 2(노트북 보안 설정과 수령 장소): `search_security`와 `search_hr`를 모두 부르는지, 어떤 순서로 부르는지 본다.
- 두 질문 공통: Action Input을 어떤 질의문으로 바꿔 쓰는지, 파싱 오류가 나는지(LangChain `_Exception`, LlamaIndex 재시도 메시지)를 본다.
- 답변에 적힌 근거 id와 도구가 실제로 돌려준 id가 일치하는지 확인한다. LlamaIndex는 두 목록을 따로 출력한다.

## 더 공부할 것
- 도구 호출 API 기반 에이전트(LangChain `create_agent`, LlamaIndex `FunctionAgent`)와 비교하기: 형식 오류 위험이 어떻게 줄어드는지 본다.
- 도구 설명 문구가 도구 선택을 좌우한다. 설명을 바꾸면 질문 2의 도구 호출이 어떻게 달라지는지 실험해 볼 만하다.
- 실무: 작은 로컬 모델은 텍스트 ReAct 형식을 자주 어긴다. 반복 한도와 오류 복구 방식을 정하고, 답변의 근거 id가 실제 검색 결과에 있는지 검사하는 단계를 두는 것이 안전하다.
