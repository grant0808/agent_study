# 여러 MCP 서버를 쓰는 에이전트

> 실행 미검증: 사용자 결정으로 main.py·서버 기동, MCP 접속, Ollama 호출을 하지 않았다. 문법 검사, import(main 미호출), 상수 비교, 설치본 소스(langchain-mcp-adapters 0.3.2, llama-index-tools-mcp 0.4.8, mcp 1.30.0, llama-index-core 0.14.26, langgraph prebuilt, langchain-ollama) 확인만 했다. 아래 동작 설명은 소스를 읽고 정리한 것이고, 결과 수치는 없다.

## 개념
실무 에이전트는 MCP 서버 하나만 쓰지 않는다. 조직·계산 같은 업무 도구 서버, 문서 검색(RAG) 서버, 사내 시스템 서버를 함께 붙인다. 이 주제에서는 에이전트 하나에 서버 두 개를 붙인다.

- `company`: `07_mcp/01_mcp_server_basics/shared/server.py`. 도구는 `calculate`, `lookup_org`, `days_between`이다.
- `rag`: `07_mcp/03_rag_as_mcp/{langchain|llamaindex}/server.py`. 도구는 `search_docs`, `ask_docs`이다.

질문 하나("보안팀장은 누구이고, 보안 사고는 몇 시간 안에 신고해야 해?")에 두 서버를 넘나들어야 답할 수 있다. 모델은 도구가 어느 서버에서 왔는지 모르고 이름과 설명만 보고 고른다. 그래서 여러 서버를 묶을 때는 세 가지를 정해야 한다.

1. **세션 수명**: 서버 프로세스를 언제 띄우고 언제 닫을지.
2. **출처 표시**: 사람이 로그에서 도구의 서버를 알아보는 방법.
3. **이름 충돌**: 두 서버에 같은 이름 도구가 있을 때 어떻게 되는지.

```mermaid
sequenceDiagram
    participant M as main.py (에이전트)
    participant C as company 서버
    participant R as rag 서버
    participant O as Ollama
    M->>C: 기동 + initialize + tools/list (세션 유지)
    M->>R: 기동 + initialize(lifespan에서 인덱스 1회 구축) + tools/list (세션 유지)
    Note over M: 두 서버 도구를 합쳐 에이전트 하나에
    M->>O: 질문 + 도구 5개 스펙
    O-->>M: lookup_org 호출
    M->>C: tools/call lookup_org (열린 세션)
    O-->>M: search_docs 호출
    M->>R: tools/call search_docs (열린 세션, 인덱스 재사용)
    M->>O: 도구 결과(텍스트)
    O-->>M: 최종 답
    Note over M,R: main이 끝날 때 AsyncExitStack이 두 세션·프로세스를 닫는다
```

### 왜 세션을 열어 두는가
두 라이브러리의 "간단한" 경로는 모두 요청마다 stdio 서버를 새로 띄운다.
- LangChain `MultiServerMCPClient.get_tools()`로 받은 도구는 세션 없이 만들어진다. 그래서 호출할 때마다 `create_session` → `initialize` → `call_tool` → 종료를 거친다. docstring에도 "A new session will be created for each tool call"이라고 적혀 있다.
- LlamaIndex `BasicMCPClient`는 `list_tools`, `call_tool` 모두 `_run_session()`으로 서버를 새로 띄운다. 세션을 열어 두는 공개 API가 없다.

rag 서버는 lifespan에서 말뭉치 전체를 임베딩한 뒤에야 initialize에 응답한다. 그래서 위 경로를 쓰면 `search_docs`/`ask_docs`를 한 번 부를 때마다 인덱스를 다시 만든다. 두 구현은 서버별 세션을 `AsyncExitStack`으로 main 동안 열어 두고, 그 세션으로 도구를 만든다. 그러면 인덱스 구축은 처음 한 번뿐이다. 출력의 "서버 시작" 시간은 두 구현 모두 같은 구간이다. 세션 진입(프로세스 기동)부터 initialize, list_tools가 끝날 때까지다.

## 실행
```bash
PYTHONIOENCODING=utf-8 uv run python 07_mcp/04_mcp_agent/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 07_mcp/04_mcp_agent/llamaindex/main.py
```
- Ollama가 떠 있고 `qwen3:8b`, `bge-m3`가 받아져 있어야 한다. PowerShell에서는 먼저 `$env:PYTHONIOENCODING="utf-8"`을 실행한다.
- 서버 두 개는 main이 `sys.executable`로 자식 프로세스로 띄운다. 따로 켤 필요가 없다. 서버 경로는 파일 위치 기준이라 작업 폴더와 상관없다.
- LangChain 구현은 `03_rag_as_mcp/langchain/server.py`에, LlamaIndex 구현은 `03_rag_as_mcp/llamaindex/server.py`에 붙는다. 두 서버의 도구 이름·설명·inputSchema는 같다.
- 출력 순서는 두 구현이 같다.
  1. 서버별 도구 목록(`서버.도구: 설명`, 인자·필수, 서버 시작 시간)
  2. 합친 도구 목록(이름이 겹치면 경고)
  3. 질문마다 `[도구 호출] 서버.도구(인자)`, `[도구 결과] 서버.도구 → 앞 100자`, `[최종 답]`

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 서버 연결 설정 | `MultiServerMCPClient({"company": {...}, "rag": {...}})` (서버 이름 → stdio 설정 사전) | 없음. 서버마다 `StdioServerParameters(command=sys.executable, args=[...])` |
| 세션 열기(유지) | `AsyncExitStack` + `client.session(name)` (initialize 포함) | `AsyncExitStack` + `stdio_client(...)` + `ClientSession(read, write)` + `await session.initialize()` |
| MCP 도구 → 라이브러리 도구 | `load_mcp_tools(session, server_name=name)` → `StructuredTool` | `TextMcpToolSpec(client=session).to_tool_list_async()` → `FunctionTool` (`McpToolSpec` 하위 클래스) |
| 출처 표시 | 서버별로 받은 목록에서 `{도구 이름: 서버}` 직접 매핑 | 같음(`merge_tools`) |
| 에이전트 | `create_agent(llm, tools, system_prompt=MCP_AGENT_PROMPT)` | `FunctionAgent(tools=tools, llm=llm, system_prompt=MCP_AGENT_PROMPT)` |
| 실행·로그 | `await agent.ainvoke(...)` 후 메시지 목록(`AIMessage.tool_calls`, `ToolMessage`)을 훑음 | `agent.run(...)`의 `stream_events()`에서 `ToolCall`/`ToolCallResult` 이벤트 |
| LLM | `ChatOllama(reasoning=False, temperature=0)` | `Ollama(thinking=False, temperature=0, request_timeout=120.0)` |

### 설계 차이
**여러 서버를 묶는 단위.**
- LangChain에는 `MultiServerMCPClient`라는 "서버 묶음" 객체가 있다. 이름 붙은 연결 설정을 한곳에 두고, `get_tools()` 한 번으로 모든 서버 도구를 받거나 `session(name)`으로 서버 하나의 세션을 연다.
- LlamaIndex에는 이런 묶음 객체가 없다. `McpToolSpec`은 "ClientSession 하나 → FunctionTool 목록" 변환기다. 여러 서버는 사용자가 목록을 이어 붙여 다룬다.

이 차이 때문에 LlamaIndex 구현은 명세의 `BasicMCPClient`를 쓰지 않는다. `BasicMCPClient`는 `ClientSession`을 상속하지만 모든 요청이 서버를 새로 띄우고, `McpToolSpec`이 실제로 요구하는 것은 `list_tools`·`call_tool`이 있는 `ClientSession`뿐이다. 그래서 mcp SDK의 세션을 직접 넘긴다. LangChain은 묶음 객체를 연결 설정으로 그대로 쓰고, `get_tools()` 대신 `session()` + `load_mcp_tools()`를 쓴다.

**도구 객체에 서버 정보가 남는가.**
- 두 라이브러리 모두 남지 않는다. LangChain `StructuredTool.metadata`에는 MCP annotations만 들어간다. `server_name`은 도구 호출 인터셉터 요청(`MCPToolCallRequest.server_name`)에만 쓰인다. LlamaIndex `FunctionTool.metadata`에는 이름·설명·스키마만 있다.
- 그래서 두 구현 모두 서버별 목록을 따로 받아 `{도구 이름: 서버}` 표를 만들고, 로그에 `서버.도구`로 찍는다. 실제 도구 이름은 바꾸지 않는다.

**이름이 겹치면 (지금 구성은 겹치지 않는다).** 두 라이브러리 모두 오류 없이 넘어간다. 다만 넘어가는 방식이 다르다.

| | LangChain (`create_agent`) | LlamaIndex (`FunctionAgent`) |
| --- | --- | --- |
| 등록 | `ToolNode`가 `_tools_by_name[tool.name] = tool`로 차례로 넣는다. 뒤 도구가 앞 도구를 덮는다 | 넘긴 목록을 그대로 둔다 |
| 모델이 보는 도구 | `tool_node.tools_by_name.values()`를 바인딩한다. 같은 이름은 **하나만**(마지막 서버) 보인다 | 목록 전체를 `achat_with_tools`에 넘긴다. 같은 이름 스펙이 **두 번** 보인다 |
| 실행되는 도구 | 마지막 서버 도구 | `tools_by_name = {tool.metadata.name: tool ...}`(base_agent.py)이라 목록 뒤쪽 서버 도구 |
| 해결책 | `MultiServerMCPClient(..., tool_name_prefix=True)` 또는 `load_mcp_tools(..., tool_name_prefix=True)` → `rag_search_docs` | 접두사 옵션 없음. `allowed_tools`로 한쪽을 빼거나, 이름을 바꾼 `FunctionTool`을 직접 만든다 |

두 구현은 합치기 전에 이름을 검사해 `[경고] 도구 이름 충돌: ...`을 찍는다. 경고 뒤 문구는 위 동작 차이대로 다르다.

**모델이 보는 도구 결과.** 두 구현 모두 텍스트만 넘긴다.
- LangChain 어댑터는 MCP `CallToolResult`를 `[{"type":"text","text":...}]` 블록 목록으로 바꾼다. `structuredContent`는 artifact로 빠진다. `ChatOllama`가 text 블록을 줄바꿈으로 이어 보낸다.
- LlamaIndex `McpToolSpec`의 기본 함수는 `CallToolResult`를 그대로 돌려준다. 그러면 모델이 객체 repr(텍스트와 structuredContent가 두 번)을 본다. 그래서 `_create_tool_fn`을 덮어써 text만 줄바꿈으로 잇는다. 내부 메서드를 덮어쓴 것이라 패키지가 바뀌면 손봐야 한다.
- 오류(`isError=True`) 처리가 조금 다르다. LangChain은 `ToolMessage(status="error")`를 만들지만 Ollama에는 본문만 간다. LlamaIndex 구현은 앞에 `[도구 오류] `를 붙인다.

**로그를 얻는 방식.**
- LangChain은 실행이 끝난 뒤 상태의 메시지 목록을 훑는다. 그래서 도구 호출 줄이 AI 메시지 단위로 모여 나온다.
- LlamaIndex는 워크플로 이벤트를 스트리밍으로 받는다. 그래서 호출과 결과가 일어나는 순서대로 찍힌다.

### 실행 결과 비교
실행 미검증이라 결과가 없다. 위 "실행"의 명령으로 돌리면 다음을 비교해 볼 만하다.
- 두 질문에서 모델이 company 도구(`lookup_org`)와 rag 도구(`search_docs` 또는 `ask_docs`)를 모두 부르는지, 어느 쪽을 먼저 부르는지.
- rag 서버 시작 시간(인덱스 구축 포함)이 company보다 얼마나 긴지. 세션을 유지하므로 이 비용이 질문 처리 중에 다시 들지 않는지.
- `ask_docs`(서버 안에서 LLM 1회)와 `search_docs`(청크만 받아 에이전트 LLM이 정리) 가운데 어느 쪽을 고르는지와 답의 차이.

### 한계
- 클라이언트 read timeout을 두지 않는다. LangChain(`session_kwargs` 없음)과 LlamaIndex(`ClientSession` 기본값)가 같다. 세션을 유지하면 인덱스 구축은 처음 한 번이고, `ask_docs`는 LlamaIndex 서버에서는 Ollama `request_timeout=120.0`이 막는다. LangChain 서버의 `ChatOllama`에는 타임아웃을 주지 않았다. 그래도 서버 프로세스 자체가 멈추면 클라이언트는 **무한 대기**한다. 실무에서는 `ClientSession(read_timeout_seconds=timedelta(...))`(LangChain은 연결 설정의 `session_kwargs`)로 상한을 둔다.
- 세션을 하나만 쓰므로 한 서버에 동시 요청이 몰리면 그 세션 안에서 처리된다. 이 예제는 질문을 차례로 처리해 문제가 없다.

## 더 공부할 것
- 실제로 이름이 겹치는 서버 두 개를 붙여 보고, LangChain `tool_name_prefix=True`와 LlamaIndex에서 직접 이름을 바꾼 `FunctionTool`을 비교한다.
- 서버가 많아지면 모델이 보는 도구 수가 늘어 고르기가 어려워진다. 서버별 `allowed_tools`(LlamaIndex)나 도구 필터, 라우팅 에이전트(06_agent/07_multi_agent)로 줄이는 방법.
- stdio 대신 streamable HTTP 서버로 바꾸면 서버를 따로 오래 띄워 둘 수 있어, 클라이언트 세션 수명 문제가 달라진다.
- LangChain `tool_interceptors`(호출 전후 가로채기, `server_name` 접근 가능)로 서버별 로깅·권한 검사를 넣는 법.
