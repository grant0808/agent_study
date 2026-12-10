# Plan-and-Execute 에이전트 (계획 → 실행 → 재계획)

> 실행 미검증: 사용자 결정으로 두 구현을 실행하지 않았다. 확인한 것은 py_compile, import, 설치본 소스 읽기까지다. 아래에 결과 수치는 없다.

## 개념
ReAct(02_react_agent)는 생각 한 번, 도구 한 번을 반복한다. 그래서 계획이 대화 기록 속에만 있고, 매 걸음 같은 LLM이 전체 상황을 다시 판단한다. Plan-and-Execute는 역할을 셋으로 나눈다.

- **planner**: 과제를 받아 단계 목록(`Plan.steps`, 최대 4개)을 구조화 출력으로 한 번에 만든다. 계획이 state 안의 리스트라서 눈에 보인다.
- **executor**: 남은 단계 중 첫 단계 하나만 도구 호출 에이전트에게 맡긴다. 단계마다 새 대화로 시작하므로 앞 단계의 결과는 프롬프트의 `{past}`로만 전달된다.
- **replanner**: 모든 단계를 실행한 뒤 처음 계획과 실행 결과를 보고 `Decision(action, answer, new_steps)`를 낸다. `finish`면 끝내고, `replan`이면 `new_steps`(최대 3개)를 실행한다. 계획 수정은 최대 1회(`MAX_REPLANS=1`)다.

LLM 호출이 역할별로 나뉘므로 planner·executor·replanner 호출 수를 따로 출력한다. 단계 수가 정해져 있고 각 단계가 작은 일이라 8B 모델도 따라가기 쉽다. 대신 계획이 틀리면 replan 한 번으로만 고칠 수 있다.

```mermaid
flowchart LR
    S([과제]) --> P[plan<br/>Plan 구조화 출력]
    P -->|남은 단계 있음| E[execute_step<br/>실행 에이전트 1단계]
    P -->|빈 계획| R
    E -->|남은 단계 있음| E
    E -->|다 실행함| R[replan<br/>Decision 구조화 출력]
    R -->|finish / 한도 도달 / new_steps 없음| F([최종 답])
    R -->|replan, new_steps 1~3개| E
```

### 두 구현이 맞춘 세부 규칙
- 한도 검사가 가장 먼저다. 이미 1회 수정했으면 action과 관계없이 `answer`로 끝내고, `answer`가 비어 있으면 `"(계획 수정 한도 도달)"`을 쓴다.
- `finish`인데 `answer`가 비어 있거나, `replan`인데 `new_steps`(앞 3개로 자른 뒤)가 비어 있으면 `answer or "(추가 단계 없음)"`으로 끝낸다. 이 경우 수정 횟수는 늘지 않는다.
- planner가 빈 계획을 내면 실행 없이 바로 replan으로 간다.
- REPLAN_PROMPT의 `{plan}`은 replan 뒤에도 처음 계획(4개로 자른 것)을 유지한다. 추가 단계의 결과는 `{past}`에 쌓인다.
- 실행 에이전트에서 예외가 나면 `"(실행 실패: {예외 타입}: {메시지})"`를 그 단계의 결과로 남기고 계속 진행한다. replanner가 이 실패를 보고 판단한다.
- 단계 결과는 에이전트 마지막 응답을 strip한 문자열이다.

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 06_agent/06_plan_and_execute/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 06_agent/06_plan_and_execute/llamaindex/main.py
```
Ollama에 `qwen3:8b`가 있어야 한다. 도구 원본(`calculate`, `lookup_org`, `days_between`)은 `06_agent/01_tool_calling/shared/agent_tools.py`를 쓴다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 흐름 골격 | `StateGraph(PEState)` + `add_conditional_edges` | `Workflow` 하위 클래스 + `@step`, 반환 타입 `ExecuteEvent \| ReplanEvent` |
| 공유 상태 | `TypedDict` state (노드가 바뀐 키만 dict로 돌려줌) | `Context.store` (`await ctx.store.get/set`) |
| 반복 | `route`가 `"execute_step"`을 다시 고름 | `execute_step`이 `ExecuteEvent`를 다시 내보냄 |
| 종료 | `after_replan` → `END` | `StopEvent(result={...})` |
| planner / replanner | `llm.with_structured_output(Plan/Decision)` → `invoke(str)` | `llm.astructured_predict(Plan/Decision, PromptTemplate(...), **vars)` |
| 실행 에이전트 | `create_agent(llm, tools, system_prompt=...)` → `invoke({"messages": [...]}, {"recursion_limit": 39})` | `FunctionAgent(tools, llm, system_prompt=...)` → `run(user_msg=...)` + `stream_events()` |
| 도구 감싸기 | `StructuredTool.from_function(func, name, description)` | `FunctionTool.from_defaults(fn, name, description)` |
| 도구 호출 보기 | 결과 `messages`의 `AIMessage.tool_calls`, `ToolMessage` | 스트림 이벤트 `ToolCall`, `ToolCallResult` |
| executor LLM 호출 수 | 결과 `messages`의 `AIMessage` 개수 | 스트림의 `AgentOutput` 이벤트 개수 |
| LLM | `ChatOllama(temperature=0, reasoning=False)` | `Ollama(temperature=0, thinking=False, request_timeout=120.0)` |

두 라이브러리 모두 Plan-and-Execute 전용 클래스를 쓰지 않는다. LangChain은 LangGraph로, LlamaIndex는 Workflow로 직접 짠다(LlamaIndex 0.14에는 예전 `StructuredPlannerAgent` 같은 전용 클래스가 없다). 그래서 노드·step 이름(`plan`, `execute_step`, `replan`)이 같고 골격이 1:1로 대응한다.

### 설계 차이
- **그래프 대 이벤트.** LangGraph는 노드와 엣지를 먼저 선언하고, 분기 함수(`route`, `after_replan`)가 state를 보고 다음 노드 이름을 고른다. 흐름이 `build_graph` 안의 `add_edge` 목록에 모여 있다. LlamaIndex Workflow는 엣지를 따로 선언하지 않는다. step이 어떤 이벤트를 받고 내보내는지(타입 힌트)가 곧 연결이고, "어느 이벤트를 return하느냐"가 분기다. 흐름이 각 step의 return 문에 흩어져 있다. 대신 `_validate()`로 이벤트 연결이 맞는지 실행 없이 검사할 수 있다.
- **상태를 다루는 방식.** LangGraph 노드는 state를 받아 바뀐 키만 돌려주는 순수 함수에 가깝고, 합치는 일은 프레임워크가 한다. LlamaIndex step은 `Context.store`를 직접 읽고 쓴다. 이벤트(`ExecuteEvent`, `ReplanEvent`)는 필드 없는 신호이고, 데이터는 store에 있다.
- **구조화 출력(같은 것을 Ollama에 보낸다).** 설치본 소스를 확인한 결과다.
  - LangChain `ChatOllama.with_structured_output`의 기본 method는 `json_schema`다. `self.bind(format=Model.model_json_schema())`에 `PydanticOutputParser`를 잇고, `_chat_params`가 `format`을 Ollama `/api/chat`의 `format`으로, `reasoning`을 `think`로 넘긴다.
  - LlamaIndex `Ollama`는 `astructured_predict`를 직접 재정의한다(기본 `pydantic_program_mode=DEFAULT`일 때). `llm_kwargs["format"] = output_cls.model_json_schema()`를 넣고 `prompt.format_messages(...)`로 만든 user 메시지로 `achat`을 부른 뒤 `model_validate_json`으로 읽는다. `think`에는 `thinking=False`가 그대로 간다.
  - 두 쪽 모두 "user 메시지 하나 + JSON 스키마를 Ollama `format`으로 강제"다. 그래서 Pydantic 필드 description뿐 아니라 클래스 docstring도 스키마 최상위 `description`으로 모델에게 간다. 두 구현은 `Plan`·`Decision`에 docstring을 두지 않고 description 글자를 같게 맞췄다(두 모듈의 `model_json_schema()`가 같음을 확인했다).
- **실행 에이전트의 반복 한도(경계에서 1회 차이).**
  - `create_agent`는 컴파일한 그래프에 `recursion_limit=9_999`를 걸어 둔다(langchain `agents/factory.py`). 그대로 두면 단계 하나의 도구 루프에 사실상 한도가 없다. 그래서 호출할 때 `{"recursion_limit": 39}`를 넘긴다. 이 값은 Pregel `stream`의 `ensure_config(self.config, config)`에서 나중에 합쳐지므로 9,999를 덮어쓴다.
  - LangGraph는 LLM 응답 수가 아니라 super-step(model 노드 1회, tools 노드 1회가 각각 한 step)으로 센다. `_loop.py`를 보면 체크포인트 없이 시작할 때 step이 -1이고 `stop = step + recursion_limit + 1 = 39`이며, `step > stop`이면 멈춘다. 따라서 model 호출은 최대 20회이고, 21번째 model 호출 전에 `GraphRecursionError`가 난다.
  - LlamaIndex `FunctionAgent`는 `parse_agent_output`에서 LLM 응답(`AgentOutput`) 수를 세고, 기본 `max_iterations=20`에 닿으면 응답 내용과 관계없이 `WorkflowRuntimeError`를 낸다.
  - 그래서 20번째 LLM 응답이 최종 답일 때 LangChain은 성공하고 LlamaIndex는 실패한다. 둘 다 예외는 `"(실행 실패: ...)"`로 남는다. 코드 주석의 "model 20회 + tools 19회"는 위 소스 기준으로 tools 단계를 하나 적게 센 것이지만, model 상한이 20회라는 결론은 같다.
- **LLM 호출 수 세기.** executor 쪽은 LangChain이 결과 `messages`의 `AIMessage` 수를, LlamaIndex가 스트림의 `AgentOutput` 수를 센다. LlamaIndex에서 `AgentOutput`은 `run_agent_step`에서 LLM 응답 1회당 한 번만 스트림에 쓰이므로 두 기준은 같다. 실패한 단계는 다르게 센다. LangChain은 예외가 나면 결과 `messages`를 받지 못해 0으로 더하고, LlamaIndex는 실패 전까지 스트림으로 센 만큼 남는다. planner·replanner는 둘 다 호출 1회당 1이다.
- **비동기.** LangChain 구현은 동기 `invoke`, LlamaIndex 구현은 `asyncio.run` 안에서 `await wf.run(task=...)`을 쓴다. LlamaIndex Workflow는 기본 타임아웃이 있어 `timeout=None`을 줬다.

### 실행 결과 비교
실행 미검증. 실행하면 두 구현 모두 과제마다 다음을 출력한다: 계획(번호 목록) → 단계별 도구 호출(이름, 인자)·도구 결과(앞 100자)·단계 결과 → replan 판정 → 최종 답 → 역할별 LLM 호출 수. LlamaIndex는 마지막에 계획·단계 결과·판정 목록을 요약해 한 번 더 출력한다. 비교할 때 볼 것:
- planner가 같은 계획을 냈는지 본다. 스키마와 프롬프트가 같으므로 계획이 다르면 두 클라이언트가 보내는 옵션 차이를 먼저 의심한다(예: llama-index `Ollama`의 `num_ctx` 전송 여부, 05_evaluation/02 참고).
- 과제 1은 사람 → 본부 → 팀 개수로 `lookup_org`를 여러 번 이어야 하고, 과제 2는 연도 두 개를 찾아 `calculate`로 빼야 한다. 계획에서 빠진 단계가 replan으로 채워지는지 본다.
- executor 호출 수가 크게 다르면 한 단계 안에서 도구를 몇 번 불렀는지 도구 호출 로그를 비교한다.

## 더 공부할 것
- 02_react_agent와 같은 과제를 놓고 총 LLM 호출 수와 정답률을 비교해 본다. 단계가 고정된 과제에서는 Plan-and-Execute가, 탐색이 필요한 과제에서는 ReAct가 유리한 경우가 많다.
- replan 한도(`MAX_REPLANS`)를 늘리면 정답률과 호출 수가 어떻게 바뀌는지 본다. 한도가 없으면 replanner가 계속 `replan`을 내는 무한 반복을 막을 장치가 필요하다.
- 독립된 단계를 병렬로 실행하는 변형(LLMCompiler 계열)은 단계 사이 의존 관계를 계획에 함께 적게 한다.
- 실무에서는 실행 에이전트의 반복 한도를 라이브러리 기본값에 맡기지 않고 명시한다. LangChain `create_agent`의 기본 9,999처럼 사실상 한도가 없는 경우가 있다.
