# 02 ReAct 에이전트 루프: 직접 만들기 vs 기본 에이전트

> **실행 미검증.** 사용자 결정으로 두 구현을 실행하지 않았다. 검토는 py_compile, import, 설치본 소스 읽기로만 했다. 그래서 아래에 결과 수치나 실제 답변은 없다.

## 개념
에이전트의 정체는 반복문 하나다. LLM에 도구 목록을 주고 호출한다. 응답에 도구 호출이 있으면 우리 코드가 그 함수를 실행하고, 결과(관찰)를 대화 기록에 붙여 다시 LLM을 부른다. 응답에 도구 호출이 없으면 그것이 최종 답이다(멈춤 조건). 모델이 도구만 계속 부르는 경우를 막으려고 최대 단계(`MAX_STEPS=6`)를 두고, 한도에 닿으면 `(최대 단계 도달)`을 답으로 낸다(안전장치).
이 주제는 같은 루프를 두 번 돌린다. A는 for 문으로 직접 만든 루프이고, B는 라이브러리 기본 에이전트(LangChain `create_agent`, LlamaIndex `FunctionAgent`)다. C에서 질문별 도구 호출 순서와 최종 답을 나란히 보여 준다. 질문 2(책임자 → 상사 찾기, 창업 연도 → 경과 연수 계산)는 여러 번 행동하고 관찰해야 풀린다.

```mermaid
flowchart LR
  S["messages = [system, user]"] --> L[LLM 호출 + 도구 스키마]
  L --> D{tool_calls 있나?}
  D -- 없음 --> F[최종 답]
  D -- 있음 --> T["도구 실행 → [step n] 관찰"]
  T --> M[도구 메시지를 기록에 추가]
  M --> C{step < MAX_STEPS?}
  C -- 예 --> L
  C -- 아니오 --> X["(최대 단계 도달)"]
```

### 텍스트 ReAct와 네이티브 도구 호출
`04_rag/06_react_rag`의 텍스트 ReAct는 프롬프트로 "Thought / Action / Action Input / Observation" 형식을 지시하고, 모델이 쓴 글을 코드가 정규식으로 파싱해 도구를 골랐다. 형식이 조금만 어긋나도 파싱이 깨지고, 멈출 때를 "Final Answer" 같은 글자로 알아내야 한다. 여기서는 도구의 이름·설명·인자 스키마(JSON)를 Ollama 채팅 API의 `tools` 필드로 보낸다. 그러면 모델이 구조화된 `tool_calls`(이름, 인자 dict)를 돌려주므로 파싱이 필요 없다. 멈춤 조건도 "tool_calls가 비었는가"로 분명하다. 대신 모델이 도구 호출 형식을 학습했어야 하고(qwen3는 지원), "Thought" 같은 중간 생각 글은 보이지 않는다. 행동 → 관찰 → 다시 판단이라는 루프 구조는 두 방식이 같다.

### 직접 만든 루프와 기본 에이전트
A와 B는 같은 일을 한다. 대화 기록에 system·user를 넣고, LLM을 부르고, 도구를 실행해 결과를 기록에 넣고, 도구 호출이 없으면 멈춘다. A에서는 이 과정이 for 문 몇 줄에 다 보인다. 메시지 목록, 도구 실행, 오류를 관찰로 돌려주기(`도구 오류: ...`), 최대 단계를 모두 우리가 정한다. B는 같은 루프를 라이브러리 런타임에 맡긴다. LangChain `create_agent`는 LangGraph 그래프(`model` ↔ `tools` 노드)로, LlamaIndex `FunctionAgent`는 이벤트 기반 워크플로(`AgentOutput` → `ToolCall` → `ToolCallResult`)로 돌린다. 그 대가로 병렬 도구 실행, 오류 처리, 스트리밍, 체크포인트·메모리, 다중 에이전트 핸드오프 같은 기능을 얻는다. 반면 루프 안이 감춰지므로, 안을 보려면 메시지 기록(LangChain)이나 이벤트 스트림(LlamaIndex)을 들여다봐야 한다. 단계 한도도 라이브러리 단위로 맞춰 줘야 한다(아래 "한도 맞추기").

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 06_agent/02_react_agent/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 06_agent/02_react_agent/llamaindex/main.py
```
Ollama(`qwen3:8b`)가 필요하다. 도구 원본은 `06_agent/01_tool_calling/shared/agent_tools.py`(`calculate`, `lookup_org`, `days_between`)이고, 두 구현이 이 파일을 import해 감싼다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 도구 감싸기 | `tool(name, description=...)(fn)` | `FunctionTool.from_defaults(fn=, name=, description=)` |
| A: 도구 스키마 붙여 호출 | `llm.bind_tools(TOOLS).invoke(messages)` | `llm.chat_with_tools(tools, chat_history=messages)` |
| A: 도구 호출 꺼내기 | `AIMessage.tool_calls` (`name`, `args`, `id`) | `llm.get_tool_calls_from_response(resp, error_on_no_tool_call=False)` → `ToolSelection` |
| A: 관찰 넣기 | `ToolMessage(content, tool_call_id=...)` | `ChatMessage(role=MessageRole.TOOL, additional_kwargs={"tool_call_id": ...})` |
| B: 기본 에이전트 | `create_agent(llm, TOOLS, system_prompt=...)` | `FunctionAgent(tools=, llm=, system_prompt=...)` |
| B: 실행 | `agent.stream(..., config={"recursion_limit": 13}, stream_mode="values")` | `agent.run(user_msg=q, max_iterations=7)` + `handler.stream_events()` |
| B: 루프 안 보기 | 마지막 상태의 `messages`(AIMessage.tool_calls, ToolMessage) | 이벤트 `AgentOutput`, `ToolCall`, `ToolCallResult` |
| B: 한도 도달 | `GraphRecursionError` → `(최대 단계 도달)` | `WorkflowRuntimeError("Max iterations ...")` → `(최대 단계 도달)` |

### 설계 차이
- **그래프 vs 이벤트 워크플로.** LangChain(1.x)의 에이전트는 LangGraph 상태 그래프다. 상태는 `messages` 리스트 하나이고, `model` 노드가 AIMessage를 붙이고, 조건 엣지가 tool_calls 유무에 따라 `tools` 노드나 끝으로 보낸다. 그래서 "몇 번 돌았나"를 노드 실행 횟수(superstep)로 센다. LlamaIndex의 에이전트는 `@step` 함수들이 이벤트를 주고받는 워크플로다. 상태는 Context store와 Memory에 있고, "몇 번 돌았나"를 LLM 응답(`AgentOutput`) 수로 센다.
- **루프 안을 보는 방법.** LangChain은 끝난 뒤의 상태(메시지 기록)에서 되짚는다. 구현은 `stream(stream_mode="values")`의 마지막 값을 쓴다. 한도 예외가 나도 직전 상태가 남기 때문이다. LlamaIndex는 실행 중에 흘러나오는 이벤트를 받는다. 그래서 LangChain B는 한 응답의 호출을 모두 찍은 뒤 관찰을 찍고, LlamaIndex B는 이벤트가 오는 순서대로 찍는다.
- **도구 오류.** A는 두 구현 모두 예외로 멈추지 않고 `도구 오류: {e}` / `도구 오류: 없는 도구 {name}`을 관찰로 돌려준다(모델이 고쳐 부를 기회를 준다). B의 오류 문구는 라이브러리가 정한다. LangGraph `ToolNode`는 `Error: ... is not a valid tool...`과 인자 검증 오류 메시지를, FunctionAgent는 `Tool {name} not found...`와 `str(e)`를 돌려준다. shared 도구는 계산·날짜 오류를 문자열로 돌려주므로, 예외 경로는 인자 불일치나 없는 도구에서만 탄다.
- **한 응답에 도구 호출이 여러 개일 때.** 네 경로 모두 전부 순서대로 실행한다. A는 같은 step 번호로 찍는다. Ollama 통합은 병렬 플래그를 무시하고 tool call을 모두 돌려준다. Ollama는 호출 id를 주지 않아 LlamaIndex의 `tool_id`에는 도구 이름이 들어간다.

### 한도 맞추기: `recursion_limit=13` ↔ `max_iterations=7`
두 B 모두 "LLM 응답 최대 7번, 그중 6번째까지만 처리(도구 라운드 최대 6번), 7번째 응답은 버리고 `(최대 단계 도달)`"로 같은 뜻이다. A는 LLM을 6번까지만 부르고, 6번째 응답의 도구까지 실행한 뒤 `(최대 단계 도달)`을 낸다. 도구 라운드 수는 셋 다 같다. 설치본 소스 근거는 다음과 같다.
- **LangGraph** (`langgraph/pregel/_loop.py`): 새 실행은 `step = -2 + 1 = -1`에서 `stop = step + recursion_limit + 1 = 13`을 잡는다. step 0은 `__start__` 노드, 1·3·…·13은 `model`, 2·4·…·12는 `tools`다. `tick()`은 남은 작업을 보기 전에 `if self.step > self.stop: status = "out_of_steps"`부터 확인한다. 그래서 7번째 model 응답(step 13) 뒤에는 그 응답에 도구 호출이 있든 없든 `GraphRecursionError`가 난다. `2*MAX_STEPS+1`의 `+1`이 7번째 model 호출 자리다. langchain 1.5 `create_agent`에는 옛 `create_react_agent`의 `remaining_steps`("need more steps") 처리가 없다. LangChain B는 기록에 남은 7번째 응답의 (실행되지 않은) 도구 호출을 출력에서 뺀다.
- **LlamaIndex** (`BaseWorkflowAgent.parse_agent_output`, llama-index-core 0.14.26): AgentOutput마다 `num_iterations += 1`을 하고, `num_iterations >= max_iterations`이면 그 응답을 처리하기 전에 `WorkflowRuntimeError`를 낸다(기본 `early_stopping_method="force"`). `>=`이므로 `max_iterations=MAX_STEPS`를 주면 6번째 응답부터 버려져 A보다 한 라운드 적다. 그래서 `MAX_STEPS+1=7`을 준다. `early_stopping_method="generate"`를 주면 예외 대신 LLM에게 마무리 답을 한 번 더 시킨다.

### 실행 결과 비교
실행 미검증이라 결과가 없다. 위 명령으로 돌린 뒤 C 출력에서 볼 것:
1. 질문 1 — `lookup_org("한빛DB")` → 팀 이름 → `lookup_org(팀)`으로 팀장을 찾는 2라운드인가. A와 B의 호출 순서가 같은가(temperature=0이어도 기본 에이전트의 메시지 구성이 A와 조금 달라 순서가 달라질 수 있다).
2. 질문 2 — 책임자 → 상사(`lookup_org` 여러 번), 창업 연도 → `calculate("2026-연도")`까지 6라운드 안에 끝나는가. 계산을 `calculate` 없이 암산하지 않는가(시스템 프롬프트 지시).
3. 한도에 닿으면 A, LangChain B, LlamaIndex B 모두 `(최대 단계 도달)`이고, 호출 순서는 최대 6라운드인가.

## 더 공부할 것
- `06_agent`의 다음 주제: 메모리·상태, 다중 에이전트(`FunctionAgent`의 `can_handoff_to`, LangGraph 서브그래프).
- `create_agent`의 middleware(모델·도구 호출 전후에 끼어들기, 호출 수 제한)와 `FunctionAgent`의 `early_stopping_method="generate"`.
- 실무 주의: 최대 단계는 비용·지연 상한이다. 도구 오류를 관찰로 돌려주면 모델이 스스로 고칠 수 있지만, 같은 오류를 반복하는 경우도 감시해야 한다. 쓰기 작업을 하는 도구는 실행 전에 사람 승인(interrupt)을 두는 것이 안전하다.
