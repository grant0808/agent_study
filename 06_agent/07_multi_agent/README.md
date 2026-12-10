# 07_multi_agent — 감독자(supervisor)와 핸드오프(handoff)

> 상태: **실행 미검증**. 사용자 결정으로 실행하지 않았고 py_compile·import·설치본 소스 확인만 했다. 결과 수치는 없다.

## 개념
에이전트 하나에 도구를 계속 붙이면 프롬프트가 길어지고 도구 선택이 흐려진다. 멀티 에이전트는 일을 **전문 에이전트(작업자)** 여럿으로 나눈다. 여기서는 `org_agent`(조직 조회·계산: `lookup_org`, `calculate`)와 `docs_agent`(사내 규정 검색: `search_docs`)를 둔다. 두 구현은 작업자의 이름·설명·시스템 프롬프트·도구를 글자 그대로 같게 썼다. 작업자를 묶는 대표 패턴은 두 가지다.

- **감독자**(LangChain 구현): 중앙 LLM(감독자)이 매번 "다음에 누구에게 무엇을 시킬지"를 고른다. 작업자는 감독자가 준 지시(task)만 받아 일하고, 결과를 감독자에게 돌려준다. 감독자가 FINISH를 고르면 종합 단계가 모인 결과로 최종 답을 만든다. 흐름이 항상 중앙으로 돌아오므로 예측하기 쉽지만, 작업자 한 번마다 감독자 LLM 호출이 붙는다.
- **핸드오프**(LlamaIndex 구현): 중앙 조정자가 없다. 처음 받은 에이전트(triage)가 `handoff` 도구를 불러 제어를 넘기면, 다음 차례부터는 넘겨받은 에이전트가 자기 프롬프트·도구로 일한다. 모든 에이전트가 대화 기록 하나를 함께 쓴다. 호출이 적을 수 있지만, 누가 언제 끝낼지는 현재 에이전트의 판단에 달려 있다.

MA_QUESTIONS 1번("보안팀장은 누구이고, 보안 사고는 … 몇 시간 안에 신고해야 해?")은 두 작업자가 모두 필요한 질문이다. 2번(재택근무 횟수)은 docs_agent 하나면 된다.

```mermaid
flowchart LR
  subgraph S["감독자 (LangChain / LangGraph StateGraph)"]
    Q1[질문] --> SUP{supervisor<br/>Route}
    SUP -- org_agent --> O1[org_agent]
    SUP -- docs_agent --> D1[docs_agent]
    O1 --> SUP
    D1 --> SUP
    SUP -- FINISH --> F[final<br/>SYNTH_PROMPT]
    O1 -. 작업자 4회 .-> F
    D1 -. 작업자 4회 .-> F
  end
  subgraph H["핸드오프 (LlamaIndex AgentWorkflow)"]
    Q2[질문] --> T[triage]
    T -- handoff --> O2[org_agent]
    T -- handoff --> D2[docs_agent]
    O2 -- handoff --> D2
    D2 -- handoff --> O2
    O2 -- handoff --> T
    D2 -- handoff --> T
    T -. 글로 답하면 종료 .-> A[최종 답]
    O2 -. 글로 답하면 종료 .-> A
    D2 -. 글로 답하면 종료 .-> A
  end
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 06_agent/07_multi_agent/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 06_agent/07_multi_agent/llamaindex/main.py
```
Ollama(`qwen3:8b`, `bge-m3`)가 떠 있어야 한다. 질문마다 에이전트 전환 순서(감독자 결정 / 핸드오프), 작업자의 도구 호출(이름, 인자)과 결과(앞 100자), 최종 답, LLM 호출 수를 출력한다.

## 두 라이브러리 비교
| 단계 | LangChain (감독자) | LlamaIndex (핸드오프) |
| --- | --- | --- |
| 작업자 | `create_agent(llm, tools, system_prompt=, name=)` | `FunctionAgent(name=, description=, system_prompt=, tools=, can_handoff_to=, llm=)` |
| 묶는 틀 | `StateGraph(SupervisorState)` + `compile()` | `AgentWorkflow(agents=[...], root_agent="triage")` |
| 다음 담당 고르기 | supervisor 노드의 `llm.with_structured_output(Route)` → `add_conditional_edges` | 현재 에이전트가 자동으로 붙는 `handoff(to_agent, reason)` 도구를 호출 |
| 작업자에게 주는 입력 | 감독자가 쓴 `task` 문자열 하나(`HumanMessage`) | 공유 메모리의 대화 기록 전체 + handoff 결과 문구 |
| 결과 모으기 | `results: Annotated[list, operator.add]` 리듀서 | 공유 메모리(별도 결과 목록 없음) |
| 최종 답 | `final` 노드(SYNTH_PROMPT) | 도구 없이 글로 답한 에이전트의 응답 |
| 한도 | `MAX_HANDOFFS=4`(작업자 호출 수) + 작업자 내부 `recursion_limit=25` | `run(max_iterations=12)`(LLM 응답 수) + `early_stopping_method="generate"` |
| 실행 오류 | 질문별 `try/except` → `"(워크플로 중단: ...)"` | 질문별 `try/except` → 같은 문자열 |
| 진행 관찰 | `agent.stream(stream_mode="updates")` 메시지 | `handler.stream_events()`의 `AgentInput`/`AgentOutput`/`ToolCall`/`ToolCallResult` |
| LLM 호출 수 | `BaseCallbackHandler.on_chat_model_start` 콜백 | `AgentOutput` 이벤트 개수 |
| search_docs 저장소 | `InMemoryVectorStore` + `OllamaEmbeddings` | `VectorStoreIndex`(`SimpleVectorStore`) + `OllamaEmbedding` |

### 설계 차이
- **제어 흐름을 어디에 두나.** LangGraph에서는 흐름이 **그래프 구조**에 있다. 노드와 조건부 엣지로 "작업자 다음엔 반드시 supervisor"를 코드로 정하고, LLM은 Route의 `next` 값 하나만 고른다. LlamaIndex AgentWorkflow에서는 흐름이 **에이전트의 도구 호출**에 있다. 누가 다음에 일할지는 `handoff` 도구 호출이 정하고, 프레임워크는 그 결과대로 현재 에이전트만 바꾼다. 같은 "작업 분배"를 한쪽은 상태 기계로, 다른 쪽은 도구로 표현한다.
- **작업자가 아는 범위.** 감독자 패턴의 작업자는 서로를 모르고, 원래 질문도 보지 않는다. 감독자가 쓴 task 한 줄만 받는다. 핸드오프의 작업자는 공유 기록으로 원래 질문과 이전 에이전트의 대화를 모두 보고, `can_handoff_to`에 적힌 다른 에이전트로 직접 넘길 수 있다.
- **작업자 설명이 쓰이는 곳.** LangChain에서는 SUPERVISOR_PROMPT에 역할이 글로 적혀 있어, 작업자 설명(`WORKER_DESCRIPTIONS`)은 화면 출력에만 쓴다. LlamaIndex에서는 `description`이 handoff 도구 설명의 `agent_info`로 들어가 LLM이 넘길 대상을 고를 때 실제로 읽는다. handoff 도구의 설명과 결과 문구는 라이브러리 기본 영어 프롬프트(`DEFAULT_HANDOFF_PROMPT`, `DEFAULT_HANDOFF_OUTPUT_PROMPT`)다.
- **끝나는 조건이 다르다(질문 1에서 드러난다).** 감독자는 FINISH를 고를 때까지 계속 작업자를 부르고, 마지막에 final 노드가 모든 결과를 모아 답한다. 핸드오프에는 이런 종합 단계가 없다. 설치본 `parse_agent_output`은 **현재 에이전트가 누구든** 도구 없이 글로 답하면 그 답을 최종 답으로 끝낸다. 그래서 질문 1에서 triage가 org_agent에게 넘기고 org_agent가 보안팀장만 답한 뒤 triage나 docs_agent로 넘기지 않으면, 신고 시한은 빠진 채 끝날 수 있다. TRIAGE_PROMPT의 "하나씩 차례로 넘기고 모든 답이 모이면"은 triage 자신에게 주는 지시일 뿐 작업자를 묶지 못한다. 질문별 요약의 "최종 답(에이전트 이름)"으로 누가 마지막에 답했는지 확인한다.
- **한도의 단위가 다르다.** 두 한도는 직접 대응되지 않는다.
  - LangChain `MAX_HANDOFFS=4`는 **작업자 호출 수**(`len(results)`)다. 4회가 차면 감독자를 다시 부르지 않고 final로 간다. 감독자 LLM 호출은 최대 4회, final은 1회다. 작업자 내부 루프는 이 한도와 별개로 `recursion_limit=25`(슈퍼스텝 기준, 모델 약 13회)가 막는다. `create_agent`가 컴파일 때 거는 기본값 9,999는 사실상 무제한이라 따로 걸었고, 호출할 때 넘긴 config가 컴파일 config보다 우선한다.
  - LlamaIndex `max_iterations=12`는 질문 하나 전체의 **LLM 응답(AgentOutput) 수**다. 에이전트가 바뀌어도 초기화되지 않는다. 작업자 왕복 1회가 LLM 3~4회(넘김, 도구 호출, 답 또는 되넘김)이므로 12회는 작업자 왕복 2~3회와 triage 최종 답 정도다. LangChain보다 작업자 호출 여유가 적다.
  - 한도에 닿을 때 LangChain은 final 노드가 SYNTH_PROMPT로 답하고, LlamaIndex는 `early_stopping_method="generate"`로 현재 에이전트가 기본 영어 early stopping 프롬프트를 받아 한 번 더 답한다. 설치본은 tool_calls를 보기 **전에** 한도를 검사하므로, 12번째 응답이 글로 된 최종 답이어도 버려지고 early stopping 응답으로 바뀐다. 그래서 최대 LLM 호출은 13회다.
  - `timeout=None`은 LlamaIndex의 워크플로 전체 시간 제한이다. `AgentWorkflow` 기본값도 None이며(상위 `Workflow` 기본 45초를 덮어씀) 의도를 보이려고 명시했다. LLM 호출마다 걸린 `request_timeout=120초`는 따로 있다.
- **LLM 호출 수는 같은 것을 센다.** 두 구현 모두 "채팅 모델 호출 1회 = 1"이고 임베딩은 세지 않는다. LangChain 콜백은 ChatOllama 생성자에 달려 있어 감독자의 구조화 출력, 작업자 루프(`bind_tools`), final을 모두 센다. LlamaIndex는 `take_step` 한 번(LLM 1회)마다, 그리고 early stopping 응답마다 `AgentOutput`이 스트림에 하나씩 나온다. handoff 직후 내부에서 만드는 AgentOutput은 스트림에 쓰지 않는다. 다만 두 패턴은 구조상 LLM 호출의 구성이 다르다. 감독자 쪽에는 작업자마다 감독자 결정 1회와 final 1회가 붙고, 핸드오프 쪽에는 handoff를 부르는 응답 자체가 LLM 호출이다.
- **search_docs는 같다.** 두 구현이 04_rag 공통 청크 규칙을 직접 구현해 같은 청크·id를 만들고, 본문만 임베딩하며(LlamaIndex는 모든 metadata 키를 embed 제외), 코사인 유사도 top 3을 `"[id] text"` 줄로 잇는다. 차이는 검색이 아니라 오케스트레이션에서만 생긴다.

### 다른 라이브러리로는?
- **LlamaIndex로 감독자를 만들려면**: 전용 클래스가 없다. `Workflow`의 `@step`으로 supervisor·작업자·final 단계를 직접 짜거나, 작업자 에이전트를 도구로 감싸 상위 에이전트에 주는 방식("agents as tools")을 쓴다.
- **LangGraph로 핸드오프를 하려면**: 작업자가 `Command(goto="다른 작업자")`를 돌려주는 도구를 쓴다. `langgraph-swarm` 패키지가 이 방식을 묶어 제공하고, 감독자는 `langgraph-supervisor` 패키지가 있다. 이 저장소에는 둘 다 설치되어 있지 않아 StateGraph로 직접 구성했다.

### 실행 결과 비교
실행 미검증이라 두 출력을 비교하지 못했다. 위 "실행" 명령으로 돌린 뒤 다음을 보면 된다.
- 질문 1: 감독자가 org_agent와 docs_agent를 모두 부른 뒤 FINISH를 고르는지. 핸드오프에서는 최종 답을 낸 에이전트가 누구인지, 보안팀장과 신고 시한이 둘 다 답에 들어 있는지(한쪽만 답하고 끝나는지).
- 질문 2: 감독자가 docs_agent 하나만 부르는지. 핸드오프에서는 triage → docs_agent로 넘긴 뒤 docs_agent가 바로 답하는지, triage로 되돌아오는지.
- 두 구현의 LLM 호출 수 차이. 감독자 패턴은 작업자마다 감독자 결정 1회와 final 1회가 붙는다.
- 한도 도달 여부. LangChain은 `[한도] 작업자 호출 4회 도달 → final`, LlamaIndex는 13번째 LLM 호출 여부와 영어 early stopping 프롬프트의 영향을 본다.
- `docs_agent` 답에 근거 청크 id `[id]`가 붙는지.

## 더 공부할 것
- 감독자의 비용 줄이기: 작업자를 병렬로 부르기(LangGraph `Send`), 감독자 결정과 종합을 한 번으로 합치기.
- 핸드오프 종료 제어: 작업자 프롬프트에 "끝나면 triage에게 넘겨라"를 넣거나 `can_handoff_to`를 triage로만 제한해 사실상 감독자 형태로 만들어 보고, 질문 1의 결과가 어떻게 바뀌는지 비교한다.
- 공유 기록의 길이: 핸드오프는 모든 에이전트가 대화 기록 전체를 보므로 길어지면 토큰과 혼동이 늘어난다. 감독자 패턴은 task 문자열로 맥락을 좁힌다.
- 추적: 04_tracing의 Phoenix로 에이전트 전환과 호출 수를 눈으로 확인하기.
- 평가: 질문 1처럼 여러 작업자가 필요한 질문으로 "모든 부분에 답했는가"를 05_evaluation 방식으로 측정하기.
