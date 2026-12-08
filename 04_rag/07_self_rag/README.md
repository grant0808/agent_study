# 07_self_rag — Self-RAG (자기 판정 RAG)

> **실행 미검증**: 사용자 결정으로 두 main.py를 실행하지 않았다. py_compile, import, inspect와 코드 읽기로만 검토했다. 아래에는 실행 결과나 수치가 없다.

## 개념
보통 RAG는 "검색 → 생성"을 한 번만 한다. 그래서 검색이 필요 없는 질문에도 검색하고, 관련 없는 문서를 문맥에 넣고, 문서에 없는 내용을 지어내도 그대로 끝난다.
Self-RAG는 LLM이 판정 네 가지를 스스로 내리고, 그 결과에 따라 흐름을 바꾼다.
① 검색이 필요한가 ② 검색된 문서가 관련 있는가 ③ 답변이 문서에 근거하는가 ④ 답변이 질문에 답했는가.
판정은 `Grade(decision: "yes"|"no", reason)` 구조화 출력으로 받아 바로 분기 조건으로 쓴다.
재작성 후 다시 검색하거나 답변을 다시 생성하는 루프가 있어서 일직선 체인으로는 표현하기 어렵다. 그래서 상태 기계(그래프)로 만든다.
무한 루프를 막으려고 한도를 둔다. 질문 재작성은 총 1회, 답변 재생성은 1회까지이고, 한도를 넘으면 답변 뒤에 " (검증 실패)"를 붙여 끝낸다.
LLM 호출이 질문 하나에 여러 번(문서마다 판정 등) 일어나므로 느리고 비싸다. 환각을 줄이는 것이 응답 속도보다 중요할 때 쓴다.

```mermaid
flowchart TD
    S([시작]) --> D[decide_retrieval]
    D -- no --> G0[generate: 질문만 보냄] --> E([끝])
    D -- yes --> R[retrieve top 4]
    R --> GD[grade_documents]
    GD -- 관련 0개, 재작성 전 --> RW[rewrite]
    GD -- 관련 1개 이상 / 재작성 한도 다 씀 --> G[generate]
    RW --> R
    G --> CG[check_grounded]
    CG -- no, 재시도 전 --> G
    CG -- no, 한도 초과 --> F([끝: 검증 실패])
    CG -- yes --> CU[check_useful]
    CU -- yes --> E
    CU -- no, 재작성 전 --> RW
    CU -- no, 한도 초과 --> F
```

두 구현이 공통으로 정한 세부 동작(명세에 없는 부분):
- 검색 불필요 경로는 질문 문자열만 LLM에 보내고 판정 없이 끝난다.
- `documents`는 `None`(검색 안 함)과 `[]`(검색했지만 관련 문서 0개)를 구분한다.
- 재작성 한도를 다 쓴 뒤에도 관련 문서가 0개면 빈 문맥으로 generate한다. "문서에서 찾을 수 없습니다"라는 답을 기대한다.
- rewrite는 상태의 question을 덮어쓴다. 그 뒤의 검색·판정·생성은 재작성한 질문으로 한다.

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 04_rag/07_self_rag/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/07_self_rag/llamaindex/main.py
```
Ollama에 `qwen3:8b`와 `bge-m3`이 있어야 한다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 흐름 정의 | `StateGraph(SelfRagState)` + `add_node` / `add_edge` / `add_conditional_edges` → `compile()` | `Workflow`를 상속하고 `@step` 메서드 7개 정의 |
| 상태 | `TypedDict`(question, documents, answer, rewrites, retries, trace). 노드는 바꿀 필드만 dict로 돌려준다 | `ctx.store.get/set`에 같은 키를 둔다 |
| trace 누적 | `Annotated[list[dict], operator.add]` reducer | `ctx.store`의 list에 직접 덧붙임(`add_trace`) |
| 분기 | 조건부 엣지 `route`가 상태의 `trace[-1]["next"]`를 읽음. path_map으로 갈 수 있는 노드를 선언 | 스텝이 돌려주는 사용자 정의 Event(`RetrieveEvent`, `GradeEvent`, `RewriteEvent`, `GenerateEvent`, `GroundedEvent`, `UsefulEvent`) 종류. 반환 타입 힌트로 경로를 선언 |
| 종료 | `END`로 가는 엣지 | `StopEvent(result=...)` 반환 |
| 판정(구조화 출력) | `llm.with_structured_output(Grade).invoke(prompt)` | `llm.astructured_predict(Grade, PromptTemplate(...), **kwargs)` |
| 검색 | `InMemoryVectorStore.similarity_search_with_score(k=4)` | `VectorStoreIndex(nodes).as_retriever(similarity_top_k=4)` → `aretrieve` |
| 생성·재작성 | `llm.invoke(prompt).content` | `llm.apredict(PromptTemplate(...), ...)`, 직접 답변은 `llm.acomplete(question)` |
| 실행 | `app.invoke(init_state)` (동기) | `await workflow.run(question=q)` (비동기, `asyncio.run`) |

### 설계 차이
- **분기를 어디에 두는가.** LangGraph에서 노드는 상태만 바꾸고, "다음에 어디로 갈지"는 그래프에 붙인 조건부 엣지 함수가 상태를 보고 정한다. 그래서 이 구현은 판정 노드가 한도 계산까지 마친 뒤 `next`를 trace에 적고, `route`는 그 값을 읽기만 한다. Workflow에는 엣지라는 별도 개념이 없다. 스텝이 어떤 Event를 돌려주느냐가 곧 분기이고, 그 Event를 받는 스텝이 다음에 실행된다. 분기 판단이 스텝 코드 안의 `return` 문에 그대로 있다.
- **그래프를 언제 아는가.** LangGraph는 `add_node`·`add_conditional_edges`(path_map)로 그래프를 명시적으로 조립하고 `compile()`한다. Workflow는 `@step`의 인자 Event 타입과 반환 타입 힌트에서 그래프를 추론하고, 실행 전에 "받는 스텝이 없는 Event"가 있는지 검사한다.
- **상태 모델.** LangGraph 상태는 스키마(TypedDict)와 reducer를 가진 값이다. 노드는 변경분만 돌려주고 합치는 일은 프레임워크가 한다. Workflow의 `ctx.store`는 키-값 저장소이고, 스텝이 직접 읽고 쓴다. 대신 Event 필드에 그 화살표에만 필요한 값을 실어 보낼 수 있다(`GradeEvent.candidates`, `RewriteEvent.cause`, `GenerateEvent.use_docs`).
- **trace 모양.** 위 차이 때문에 trace도 다르게 생겼다. LangChain은 노드마다 `{node, decision, next}` 하나를 남기고(grade_documents는 `관련 k/n`), 마지막에 한 줄씩 출력한다. LlamaIndex는 판정 하나마다 문자열 하나(`grade_documents[id]:no`, 한도 초과 시 `fail`)를 남기고 `경로: a → b → …`로 출력한다. LlamaIndex에는 `next`가 없다. 돌려준 Event가 이미 경로이기 때문이다.
- **동기와 비동기.** Workflow는 비동기로만 돈다. 그래서 LLM·검색도 `astructured_predict`, `apredict`, `aretrieve` 같은 a* 메서드를 쓴다.
- **판정 구성 요소.** 두 라이브러리 모두 이 프롬프트와 yes/no 형식에 맞는 내장 판정기가 없어서 구조화 출력으로 직접 만들었다. 두 경로 모두 결국 Ollama `format`에 `Grade`의 JSON 스키마를 넘긴다.

### 실행 결과 비교
실행 미검증이라 비교할 결과가 없다. 실행하면 다음을 보면 된다.
- 질문 1(인사말): `decide_retrieval=no` → generate → 끝. 근거는 LangChain에서 "없음", LlamaIndex에서 `None`으로 나와야 한다.
- 질문 2(보안 사고 신고 시한): 관련 문서가 남아 generate → check_grounded → check_useful로 끝나는지 본다.
- 질문 3(VPN 자동 끊김): 문서에는 "업무 시간이 끝나고 2시간"만 있다. "N분"이라고 지어내면 check_grounded가 no를 내야 한다. temperature=0이라 재시도해도 같은 답이 나올 수 있으니, " (검증 실패)"로 끝나는지 trace에서 확인한다.
- 두 구현의 판정은 같은 프롬프트, 같은 모델, 같은 청크에서 나온다. 그래도 클라이언트 경로(ChatOllama와 llama-index Ollama)와 검색 점수의 작은 차이로 경로가 갈릴 수 있다.

## 더 공부할 것
- CRAG(검색 품질이 낮으면 웹 검색 등으로 보정)와 Adaptive RAG(질문 유형에 따라 경로 선택)는 같은 그래프·워크플로 구조를 다시 쓴다.
- 판정 LLM 호출은 문서 수만큼 늘어난다. 실무에서는 판정을 배치로 묶거나 작은 판정 모델을 따로 둔다.
- 구조화 출력 파싱 실패에 대한 예외 처리가 두 구현 모두 없다. 작은 모델에서는 재시도 또는 기본값(no)으로 처리하는 방법을 생각해 본다.
- LangGraph checkpointer를 붙이면 중간 상태를 저장하고 이어서 실행할 수 있다. Workflow에서는 Context 직렬화가 같은 역할을 한다.
