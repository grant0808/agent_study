# MCP 개인 비서 (LangChain)

> **실행 미검증.** 사용자 결정으로 실행하지 않았다. MCP 서버 기동, Ollama 호출, 도구 호출을 하지 않았다. 확인한 것은 py_compile, import, FastMCP 도구 등록 inspect, 설치본 소스 읽기까지다. 그래서 아래에 실행 결과는 없다.

## 기능
MCP 서버 세 개의 도구를 에이전트 하나(`create_agent`)에 묶은 개인 비서다.

| 서버 | 파일 | 도구 |
| --- | --- | --- |
| company | `07_mcp/01_mcp_server_basics/shared/server.py` | lookup_org, calculate, days_between |
| docs | `07_mcp/03_rag_as_mcp/langchain/server.py` | search_docs, ask_docs (사내 문서 RAG) |
| notes | `servers/notes_server.py` (이 프로젝트) | add_note, list_notes, search_notes, delete_note |

- **대화 기억**: `InMemorySaver` 체크포인터와 thread_id로 턴을 잇는다. 4번째 데모 질문의 "방금 메모"는 앞 턴의 대화 기록을 보고 푼다.
- **사람 승인**: `add_note`와 `delete_note`는 실행 전에 멈춘다. 콘솔에서 `approve`나 `reject`를 받아 이어 간다. 거부하면 도구는 실행되지 않는다. 모델은 "실행하지 않았다"는 오류 결과를 받고 답한다.
- **출력**: 시작할 때 서버별 도구 목록을 보여 준다. 턴마다 `[도구 호출] 서버.도구(args)`, `[도구 결과]`(앞 150자), `[승인 요청]`, `[결정]`, 최종 답을 출력한다.
- **메모 저장**: `storage/08_projects__03_mcp_assistant/notes.json`(utf-8, 실행 사이에 남음). 메모 하나는 `{id, title, body, created_at}`다. id는 최대값+1이라 지운 id를 다시 쓰지 않는다.

## 구조
```mermaid
graph LR;
	user([사용자 / --demo]) --> main[main.py<br/>run_turn: 턴 실행·승인 루프];
	main --> agent[create_agent<br/>+ HumanInTheLoopMiddleware<br/>+ InMemorySaver];
	agent -->|after_model: add_note·delete_note| hitl{{interrupt<br/>approve / reject}};
	hitl -->|Command resume decisions| agent;
	agent --> s1[company 세션] --> p1[(shared/server.py)];
	agent --> s2[docs 세션] --> p2[(rag server.py<br/>인덱스 1회 구축)];
	agent --> s3[notes 세션] --> p3[(notes_server.py)] --> f[(notes.json)];
```

| 파일 | 역할 |
| --- | --- |
| `servers/notes_server.py` | FastMCP("notes"). 고정 경로 저장(storage 안 검사), 입력 검사(빈 값·길이·제어 문자·없는 id), 임시 파일 + `os.replace` 저장, 손상 파일은 덮어쓰지 않음. stdout에 아무것도 쓰지 않음 |
| `assistant.py` | `SERVERS`, `ASSISTANT_PROMPT`, `INTERRUPT_ON`, `open_assistant()`: 서버별 `client.session(name)`을 `AsyncExitStack`에 붙들고 `load_mcp_tools(session, server_name=...)`로 도구를 만든다. 이름 충돌 검사 뒤 `create_agent` |
| `main.py` | `DEMO_TURNS`·`DEMO_APPROVALS`, `run_turn`(`__interrupt__` → 결정 → `Command(resume={"decisions": [...]})`), CLI 루프(`exit`로 종료), `--demo` |

## 실행
Ollama(`qwen3:8b`, docs 서버용 `bge-m3`)를 띄운 뒤 루트에서 실행한다.
```
PYTHONIOENCODING=utf-8 uv run python 08_projects/03_mcp_assistant/main.py --demo
PYTHONIOENCODING=utf-8 uv run python 08_projects/03_mcp_assistant/main.py
```
`--demo`는 네 질문을 차례로 넣는다. 승인 요청이 나오면 `["approve", "reject"]`를 순서대로 쓰고, 값이 바닥나면 reject로 답한다. 예상 흐름은 2턴 메모 추가 승인, 4턴 메모 삭제 거부다. 이 흐름은 실행으로 확인하지 않았다.

## 승인 방식: HumanInTheLoopMiddleware를 고른 이유
명세는 미들웨어와 도구 래퍼 안 `interrupt()` 중 하나를 고르게 했다. 설치본 langchain 1.5.2 소스를 확인하고 미들웨어를 골랐다.
- MCP 도구 본문은 서버 프로세스에서 실행된다. 06/05처럼 도구 함수 안에서 `interrupt()`를 부를 수 없다. 래퍼를 쓰려면 어댑터가 만든 도구를 하나씩 다시 감싸야 한다.
- 미들웨어는 도구를 고치지 않고 이름(`{"delete_note": True, "add_note": True}`)만으로 승인 대상을 정한다. 모델 응답 직후(`after_model`)에 승인 대상 호출을 모아 interrupt 하나로 멈춘다. 기본값은 `interrupt_mode="batched"`다.
- 재개 값은 `{"decisions": [{"type": "approve"} | {"type": "reject"}, ...]}`다. `action_requests`와 순서·개수가 같아야 하고, 다르면 ValueError가 난다. `run_turn`은 action_request마다 결정을 하나씩 만든다. 그래서 한 응답에 승인 대상이 여러 개여도 개수가 맞는다.
- 거부하면 미들웨어가 `ToolMessage(status="error", "...The tool was not executed. Do not retry...")`를 직접 넣는다. 에이전트는 이미 결과가 있는 호출을 다시 실행하지 않고 모델로 돌아간다.
- 재개하면 멈췄던 노드가 다시 실행된다. 그래서 `[승인 요청]` 출력은 그래프 밖(`run_turn`)에서 한 번만 한다.

## 사용한 이전 주제
- `07_mcp/01_mcp_server_basics` — company 서버(shared/server.py)를 그대로 띄우고, FastMCP 도구 등록 방식을 따랐다.
- `07_mcp/03_rag_as_mcp` — docs 서버(langchain/server.py, lifespan에서 인덱스 구축)를 그대로 쓴다.
- `07_mcp/02_mcp_client`, `07_mcp/04_mcp_agent` — `MultiServerMCPClient` 사용, 서버별 세션 유지(`client.session` + `load_mcp_tools`), 도구 이름 충돌 문제, 결과 미리보기 형식을 가져왔다.
- `06_agent/03_memory` — 체크포인터 + thread_id 단기 기억.
- `06_agent/05_human_in_the_loop` — interrupt/`Command(resume=...)`로 승인받고 재개하는 흐름, 승인 요청 출력을 그래프 밖에 두는 이유.

## 한계와 확장 아이디어
- **실행 미검증.** qwen3:8b가 "방금 메모"에서 올바른 note_id를 고르는지, 거부 뒤 다시 시도하지 않는지는 확인하지 않았다. 다시 시도하면 데모는 계속 reject로 답하고, recursion limit(기본 25)에 걸릴 수 있다.
- **데모와 기존 메모가 섞인다.** 저장 파일이 하나이고 데모는 기존 메모를 지우지 않는다(사용자 데이터 보호). 그래서 3턴 목록에 이전 실행의 메모가 함께 나온다. 4턴 삭제는 거부되므로 데모를 돌릴 때마다 "보안 사고 신고" 메모가 하나씩 쌓인다. 확장: notes 서버가 환경 변수로 storage 안의 파일 이름만 바꾸게 하고, `--demo`일 때 데모 전용 파일을 쓴다.
- 대화 기억은 `InMemorySaver`라 프로그램을 끝내면 사라진다. 메모만 파일에 남는다. 확장: `SqliteSaver`로 대화도 남긴다.
- CLI는 approve/reject만 받는다. 미들웨어는 edit(인자 고쳐 실행)과 respond(사람이 결과를 대신 줌)도 지원한다. 확장: edit을 받아 메모 제목을 고친 뒤 저장한다.
- company 서버의 문서는 MCP resource라 도구 목록에 없다. 에이전트는 문서를 docs 서버의 검색·답변 도구로만 본다.
- 도구 이름이 서버 사이에 겹치면 시작할 때 멈춘다. 확장: `tool_name_prefix=True`로 `서버_도구` 이름을 쓴다.
- CLI의 `input()`은 이벤트 루프를 막는다. 기다리는 동안 MCP 요청이 없으므로 문제없을 것으로 보지만 확인하지 않았다. 모델 호출 실패나 Ctrl+Z/Ctrl+D 입력 같은 예외가 나면 CLI 전체가 끝난다.
- notes 서버의 제어 문자 검사는 0~31만 막는다. 메모는 저장·표시만 하므로 위험은 낮다.
