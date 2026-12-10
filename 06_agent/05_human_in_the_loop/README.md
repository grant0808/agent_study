# 05_human_in_the_loop — 사람 승인(Human-in-the-loop)

> 상태: **실행 미검증**. 사용자 결정으로 main.py를 실행하지 않았다. py_compile, import, 설치본 소스(langchain 1.5.2, langgraph 1.2.25, llama-index-core 0.14.26, llama-index-workflows 2.26.1) 확인까지만 했다. 아래에 실행 결과 수치는 없다.

## 개념

에이전트가 메시지 전송, 결제, 삭제처럼 되돌릴 수 없는 행동을 하려 할 때는 실행을 그 자리에서 멈추고 사람의 승인을 받은 뒤 이어서 실행해야 한다. 이때 볼 것은 세 가지다.

1. **어디서 멈추나**: 여기서는 `send_message` 도구 함수 안이다. 승인 대기 지점보다 **뒤에서만** 부작용(`SENT.append`)을 일으킨다. 이것이 신뢰 경계다.
2. **멈춘 상태는 어디에 있나**: LangGraph는 checkpointer(thread_id별 저장소)에 저장한다. LlamaIndex는 실행 중인 Workflow의 Context에 둔다.
3. **어떻게 이어지나**: 두 라이브러리 모두 멈췄던 단계(도구 노드 / `call_tool` 단계)를 **처음부터 다시 실행**한다. 다시 실행될 때는 대기 지점이 멈추지 않고 사람의 응답을 돌려준다. 그래서 대기 지점 앞의 코드는 두 번 돈다. 두 구현 모두 `[승인 요청]` print를 도구 안이 아니라 호출하는 쪽(main)에 둔 이유다.

```mermaid
sequenceDiagram
    participant M as main(사람 쪽)
    participant A as 에이전트
    participant T as send_message 도구
    M->>A: 요청
    A->>T: send_message(to, text)
    T-->>M: 승인 요청 페이로드 {"tool","to","text"} 후 멈춤
    M->>M: [승인 요청] print, 결정(APPROVALS 또는 input)
    M->>A: 결정 전달(재개)
    A->>T: 도구를 처음부터 다시 실행, 대기 지점이 결정을 반환
    T-->>A: approve면 SENT에 추가, 아니면 "사용자가 전송을 거부했다."
    A-->>M: 최종 답
```

승인 값은 스크립트 `APPROVALS = ["approve", "reject"]`에서 요청이 올 때마다 하나씩 꺼낸다. 바닥나면 안전한 쪽인 `"reject"`를 쓴다. `HITL_INTERACTIVE=1`이면 콘솔에서 `approve/reject`를 입력받는다. `"approve"`일 때만 전송하므로 끝의 SENT는 1건이 기대값이다(모델이 두 요청 모두에서 send_message를 부른다는 전제, 미검증).

## 실행

```bash
PYTHONIOENCODING=utf-8 uv run python 06_agent/05_human_in_the_loop/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 06_agent/05_human_in_the_loop/llamaindex/main.py
# 직접 승인: 앞에 HITL_INTERACTIVE=1 을 붙인다
```

PowerShell에서는 `$env:PYTHONIOENCODING="utf-8"; $env:HITL_INTERACTIVE="1"`처럼 환경 변수를 먼저 설정한다. Ollama(`qwen3:8b`)가 떠 있어야 한다.

## 두 라이브러리 비교

| 단계 | LangChain (LangGraph) | LlamaIndex (Workflow) |
| --- | --- | --- |
| 에이전트 | `create_agent(llm, tools, system_prompt=..., checkpointer=InMemorySaver())` | `FunctionAgent(tools=..., llm=..., system_prompt=...)` |
| 도구 감싸기 | `@tool("send_message", description=...)` | `FunctionTool.from_defaults(fn=send_message, ...)`, 첫 인자 `ctx: Context`는 스키마에서 자동으로 빠짐 |
| 멈추기 | `decision = interrupt(payload)` | `await ctx.wait_for_event(HumanResponseEvent, waiter_id=..., waiter_event=InputRequiredEvent(prefix=..., **payload), requirements=...)` |
| 멈춤 알림 | `invoke` 결과의 `"__interrupt__"`: `[Interrupt(value, id)]`, invoke는 끝남 | `handler.stream_events()`에 `InputRequiredEvent`가 나옴, 실행은 살아 있음 |
| 상태 보관 | checkpointer, `config={"configurable": {"thread_id": ...}}` | 실행 중인 `Context`(`handler.ctx`) |
| 재개 | `agent.invoke(Command(resume={intr.id: decision}), config)` (새 invoke) | `handler.ctx.send_event(HumanResponseEvent(response=decision, request_id=...))` (같은 handler) |
| 재실행 단위 | 도구 노드 전체 | `call_tool` 단계 전체(`ToolCall` 이벤트도 다시 나와 tool_id로 중복 제거) |
| 여러 승인 요청 짝 맞추기 | interrupt id를 키로 쓰는 resume 맵 | `waiter_id`, `requirements={"request_id": ...}` |

### 설계 차이

- **LangGraph는 "끝내고 저장했다가 다시 시작"한다.** `interrupt`는 예외로 그래프를 멈추고, `invoke`는 그 시점의 상태를 checkpointer에 저장한 채 **반환된다**. 재개는 같은 `thread_id`로 하는 새 `invoke(Command(resume=...))`다. 상태가 저장소에 있으므로 다른 프로세스나 며칠 뒤에도 이어서 실행할 수 있다. 대신 checkpointer가 없으면 재개할 수 없다.
- **LlamaIndex Workflow는 "실행을 살려 둔 채 이벤트를 기다린다."** 도구가 `wait_for_event`로 대기를 걸면 `InputRequiredEvent`가 스트림에 나온다. 호출하는 쪽은 같은 handler의 Context에 `HumanResponseEvent`를 넣는다. 승인도 이벤트 하나로 다룬다. 프로세스를 넘겨 재개하려면 `handler.ctx.to_dict()`로 직렬화해 두었다가 복원해야 한다(이 구현은 쓰지 않음).
- **사람 응답을 이어 붙이는 방식**: LangGraph는 interrupt id 단위(같은 노드 안에서는 호출 순서)로 resume 값을 맞춘다. LlamaIndex는 `waiter_id` 문자열로 "이미 받은 응답"을 찾는다. 이 구현의 waiter_id는 `send_message:{to}:{text}`이므로, 같은 실행 안에서 똑같은 메시지를 두 번 보내면 두 번째는 첫 응답을 재사용한다(학습 범위 밖이라 그대로 둠).
- **같은 점**: 두 라이브러리 모두 재개할 때 멈춘 단계를 처음부터 다시 실행한다. 부작용은 대기 지점 뒤에 두고, 로그성 출력은 호출하는 쪽에 둔다. 이 원칙은 라이브러리와 상관없이 같다.

### 대안: LangChain `HumanInTheLoopMiddleware` (구현하지 않음)

`create_agent(..., middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_message": True})], checkpointer=InMemorySaver())`처럼 쓰면 도구 함수를 고치지 않아도 승인 단계를 넣을 수 있다. 설치본 1.5.2 기준으로 이 미들웨어는 `after_model`에서 동작한다. 모델이 만든 tool_call 중 `interrupt_on`에 걸린 것이 있으면 **도구가 실행되기 전에** interrupt한다. 그래서 도구 안 재실행 문제가 없다. 재개 값은 `Command(resume={"decisions": [...]})`다. 결정 타입은 `{"type": "approve"}`, `{"type": "edit", "edited_action": ...}`(인자 수정), `{"type": "reject", "message": ...}`, `{"type": "respond", ...}`(도구 대신 사람이 답함) 네 가지다. `interrupt_mode`는 `"batched"`(기본, 한 턴의 호출을 묶어서)와 `"per_call"`이다. 실무에서는 이 방식이 간편하다. 이 주제는 멈춤과 재개의 원리를 보이려고 도구 안에서 `interrupt`를 직접 부른다.

### 실행 결과 비교

실행 미검증이다. 실행하면 요청마다 다음 순서로 출력이 나올 것으로 예상한다.

- `[도구 호출]`(lookup_org → send_message)
- `[승인 요청] {'tool': 'send_message', 'to': ..., 'text': ...}`(요청당 1번)
- `[결정] approve|reject`
- `[도구 결과]`
- `[최종 답]`

끝의 SENT 목록은 1건이 기대값이다. 출력 형식은 두 구현이 조금 다르다. LangChain은 줄 앞을 두 칸 들여 쓰고 도구 결과 미리보기의 줄바꿈을 `⏎`로 바꾼다. LlamaIndex는 들여쓰기 없이 repr로 찍는다. 모델이 고른 받는 사람 이름, 메시지 문구, 최종 답 문장은 실행해 봐야 비교할 수 있다.

## 더 공부할 것

- 프로세스를 넘는 재개: LangGraph는 `InMemorySaver`를 SQLite/Postgres checkpointer로 바꾼다. LlamaIndex는 `Context.to_dict()`/`Context.from_dict()`를 쓴다.
- `HumanInTheLoopMiddleware`의 edit 결정으로 받는 사람이나 문구를 사람이 고친 뒤 실행하기.
- 재실행 때문에 대기 지점 앞에 있는 부작용(외부 API 호출, DB 쓰기)이 두 번 일어나지 않도록 멱등 키를 두거나 코드를 대기 지점 뒤로 옮기기.
- 승인 대기 시간 제한: LlamaIndex `wait_for_event(timeout=...)`(기본 2000초)와 워크플로 `timeout`.
