# 04_workflow_graph — 정해진 흐름을 그래프/워크플로로 짜기

> 상태: **실행 미검증**. 사용자 결정으로 실행하지 않았고 py_compile·import·설치본 소스 확인(langgraph 1.2.25, llama-index-workflows 2.26.1)만 했다. 결과 수치는 없다.

## 개념
에이전트는 LLM이 다음 행동을 고른다. 반대로 순서가 이미 정해진 일(문서 검토, ETL, 보고서 생성)은 개발자가 흐름을 그래프로 고정하는 편이 예측 가능하고 디버깅하기 쉽다. 이 주제는 그런 "워크플로"의 다섯 가지 요소를 한 예제에 담는다.
- **상태 전달**: 노드(step) 사이에 공유하는 값
- **병렬 분기(fan-out)**: 문서 3개 × 작업 2개(요약, 키워드) = 6개 작업을 동시에 실행
- **합류(fan-in)**: 6개 결과가 모두 모인 뒤 한 번만 문서별로 합침
- **조건 분기와 루프**: 요약이 200자(strip 후)를 넘는 문서가 있으면 shorten → check로 되돌아감. 문서마다 shorten은 최대 1회라 루프가 반드시 끝난다
- **스트리밍**: 실행 중 노드/step이 끝날 때마다 진행 상황을 출력

```mermaid
flowchart LR
  S([시작]) --> load
  load -- "fan-out ×6" --> summarize
  load -- "fan-out ×6" --> keywords
  summarize --> merge
  keywords --> merge
  merge --> check
  check -- "200자 초과 & shorten 0회 문서 있음" --> shorten
  shorten --> check
  check -- "그 외" --> report
  report --> E([끝])
```

LLM 호출 수는 `6 + shorten 횟수 합계`가 되어야 하며, 두 구현 모두 마지막에 `LLM 호출 수: {n} (기대: 6 + shorten {k} = {6+k})`로 출력한다.

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 06_agent/04_workflow_graph/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 06_agent/04_workflow_graph/llamaindex/main.py
```
Ollama(`qwen3:8b`)가 떠 있어야 한다. 먼저 그래프 구조를 출력하고, 실행 중 진행 상황을 출력한 뒤, 마크다운 표(`| 문서 | 요약 | 키워드 | shorten 횟수 |`)와 LLM 호출 수를 출력한다.

## 두 라이브러리 비교
| 단계 | LangChain (LangGraph) | LlamaIndex (Workflows) |
| --- | --- | --- |
| 흐름 정의 | `StateGraph(ReviewState)` + `add_node` / `add_edge` | `Workflow` 하위 클래스 + `@step` 메서드 |
| 상태 | TypedDict `ReviewState`, 노드가 바뀐 필드만 dict로 반환 | `ctx.store.get` / `set` / `edit_state()` |
| 병렬 결과 쌓기 | `Annotated[list[dict], operator.add]` reducer | `collect_events`가 이벤트를 버퍼에 모음 |
| fan-out | 조건부 엣지 함수가 `Send("summarize"/"keywords", DocTask)` 6개 반환 | `ctx.send_event(...)` 6번 + `@step(num_workers=3)` |
| fan-in | `summarize`·`keywords` → `merge` 엣지. 같은 superstep이 끝난 뒤 merge 한 번 실행 | `ctx.collect_events(ev, [SummaryDone, KeywordsDone] * n)`, 덜 모이면 `None` |
| 조건 분기 | `add_conditional_edges("check", route_after_check, ["shorten", "report"])` | check가 `ShortenEvent` 또는 `ReportEvent`를 반환 |
| 루프 | `add_edge("shorten", "check")` | shorten이 `CheckEvent`를 반환 |
| 스트리밍 | `app.stream(init, stream_mode="updates")` → `{노드: 반환 dict}` | `ctx.write_event_to_stream(ProgressEvent)` + `handler.stream_events()` |
| 구조 출력 | `app.get_graph().draw_mermaid()` | `get_steps_from_instance` + 각 step의 `_step_config`(내부 속성) |
| LLM 호출 | `ChatOllama(reasoning=False).invoke(str)` | `Ollama(thinking=False).acomplete(str)` |
| 호출 수 세기 | `threading.Lock`으로 보호한 카운터 | `ctx.store.edit_state()` 안에서 `llm_calls += 1` |

### 설계 차이
- **엣지를 어디에 적나.** LangGraph는 노드(함수)와 엣지를 따로 선언한다. 흐름이 `add_edge`/`add_conditional_edges` 목록에 모여 있어 그래프 전체를 한눈에 본다. Workflows에는 엣지 선언이 없다. step의 **입력 이벤트 타입과 반환 타입 힌트가 곧 엣지**이고, 어떤 이벤트를 반환하느냐가 분기다. 흐름이 각 step 안에 흩어져 있는 대신 step 하나만 봐도 무엇을 받고 무엇을 내보내는지 안다.
- **실행 모델: superstep vs 이벤트 큐.** LangGraph(Pregel)는 superstep 단위로 돈다. 한 superstep의 노드들이 모두 끝나야 다음 superstep이 시작되므로, Send로 띄운 6개 작업이 끝나면 merge가 자연히 한 번만 실행된다(트리거 채널 `branch:to:merge`가 `EphemeralValue(guard=False)`라 여러 번 써도 한 번만 트리거된다). Workflows는 이벤트가 오는 대로 step을 깨운다. merge는 결과 이벤트가 올 때마다 6번 호출되고, `collect_events`가 다 모일 때까지 `None`을 돌려 "기다림"을 코드로 직접 표현한다. 이 예제는 merge를 `num_workers=1`로 두어 흐름을 단순하게 했다. 설치본 2.26.1 런타임은 기본 worker 수에서도 스냅샷이 낡으면 step을 다시 실행해 합류를 맞춘다.
- **상태 모델.** LangGraph 상태는 스키마(TypedDict)가 있고 필드마다 병합 규칙(reducer)을 붙인다. 노드는 상태를 직접 고치지 않고 "바뀐 값"을 반환한다. Workflows의 `ctx.store`는 dict 같은 저장소라 step이 직접 읽고 쓴다. 동시 쓰기는 `edit_state()` 잠금으로 보호한다. 병렬 결과는 상태가 아니라 이벤트로 흘려 보내고 `collect_events`로 모은다.
- **병렬 입력.** `Send`로 띄운 노드는 전체 상태 대신 Send에 담은 `DocTask`만 받는다. Workflows에서는 이벤트 자체(`SummarizeEvent(name, text)`)가 입력이다. 두 쪽 모두 "작업 단위 = 작은 메시지"라는 점은 같다.
- **스트리밍의 출처.** LangGraph `updates`는 노드가 반환한 값을 프레임워크가 자동으로 내보낸다. Workflows는 step이 `write_event_to_stream`으로 내보낸 이벤트만 바깥에서 받는다. 무엇을 보여 줄지 개발자가 고른다.
- **구조 보기.** LangGraph는 공개 API `draw_mermaid()`로 Mermaid 문자열을 만든다. Workflows의 시각화(`draw_all_possible_flows`)는 별도 패키지(llama-index-utils-workflow, 미설치)라서 이 구현은 내부 속성 `_step_config`로 step별 입력/출력 타입과 num_workers를 출력한다. 엣지만 필요하면 공개 함수 `workflows.representation.get_workflow_representation`도 쓸 수 있다(num_workers는 없다). 내부 속성은 버전이 바뀌면 깨질 수 있다.

### 두 구현을 맞춘 세부 규칙
- 노드/step 이름: load, summarize, keywords, merge, check, shorten, report
- LLM 출력은 모두 `.strip()`. 초과 판정은 `len(summary) > 200`
- shorten 대상은 "초과이고 shorten 0회"인 문서. shorten 노드/step 하나가 MAIN_CORPUS 순서로 차례로 줄인다(병렬 아님). 줄인 뒤에도 200자를 넘으면 다음 check에서 통과
- 표: 행 순서는 MAIN_CORPUS 순서(병렬 완료 순서와 무관), 칸 안의 줄바꿈은 공백, `|`는 `\|`
- 문서 이름은 파일 이름(확장자 포함)
- 표 출력 위치만 다르다. LangGraph는 report 노드 안에서, LlamaIndex는 실행이 끝난 뒤 `StopEvent` 결과에서 출력한다

### 실행 결과 비교
실행 미검증이라 두 출력을 비교하지 못했다. 위 "실행" 명령으로 돌린 뒤 다음을 보면 된다.
- 스트리밍에서 summarize/keywords 6개가 섞인 순서로 끝나는지(병렬 실행 확인), 그런데도 표의 행 순서는 MAIN_CORPUS 순서인지
- merge가 한 번만 출력되는지
- check가 출력한 요약 글자 수와 shorten 대상, 루프가 최대 한 번 돌고 끝나는지
- LLM 호출 수가 기대값(6 + shorten 합계)과 같은지
- 두 구현의 shorten 횟수가 같은지(temperature=0이라도 요약 길이가 달라 다를 수 있다)

## 더 공부할 것
- LangGraph checkpointer와 `interrupt`로 중간에 멈추고 사람 확인을 받는 워크플로(human-in-the-loop), Workflows의 `ctx.wait_for_event`
- Workflows의 새 fan-out/fan-in 방식: step이 `list[E]`를 반환하고 `list[E]` 인자로 받는 방법(설치본 `StepConfig.is_fan_out`)
- 실무 주의: 루프에는 반드시 종료 조건(최대 횟수, LangGraph `recursion_limit`, Workflow `timeout`)을 둔다. 병렬 LLM 호출 수는 Ollama 동시 처리 한도에 맞춘다
