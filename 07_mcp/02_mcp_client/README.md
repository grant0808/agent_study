# MCP 클라이언트 (LangChain vs LlamaIndex)

> 실행 미검증: 사용자 결정으로 main.py 실행, MCP 서버 기동·접속, Ollama 접속을 하지 않았다. 문법 검사, import(main 미호출), 설치본 소스 확인만 했다(langchain-mcp-adapters 0.3.2, llama-index-tools-mcp 0.4.8, mcp 1.30.0, llama-index-core 0.14.26, langchain 1.5.2, langgraph 1.2.25). 아래 동작 설명은 소스를 읽고 판단한 것이며 결과 수치는 없다.

## 개념
01에서 만든 MCP 서버(`../01_mcp_server_basics/shared/server.py`)를 두 라이브러리의 에이전트에 붙인다. 핵심은 도구 코드를 클라이언트에 다시 쓰지 않는다는 점이다. 클라이언트는 서버가 알려 주는 도구 이름, 설명, inputSchema(JSON Schema)를 받아 자기 라이브러리의 도구 객체로 바꾼다. 실행 요청은 `call_tool`로 서버에 넘긴다.

도구 말고 서버의 다른 두 기능도 클라이언트에서 꺼내 쓴다.
- resource(`docs://list`): 앱이 읽는 데이터다.
- prompt(`summarize_doc`): 서버가 관리하는 프롬프트 템플릿이다. 받은 메시지를 그대로 LLM에 넣는다(6단계).

전송은 stdio다. 클라이언트가 `sys.executable server.py`를 자식 프로세스로 띄운다. 서버 경로는 두 구현 모두 `Path(__file__)` 기준 절대 경로로 만들어, 어느 폴더에서 실행해도 서버를 찾는다.

```mermaid
sequenceDiagram
    participant A as 에이전트(create_agent / FunctionAgent)
    participant T as 변환된 도구(StructuredTool / FunctionTool)
    participant S as server.py (자식 프로세스, 요청마다 새로 뜸)
    Note over T,S: 2) list_tools → 도구 객체로 변환
    A->>T: 도구 호출(이름, 인자)
    T->>S: 새 세션: initialize → tools/call → 종료
    S-->>T: CallToolResult(content, structuredContent, isError)
    T-->>A: 텍스트 결과
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 07_mcp/02_mcp_client/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 07_mcp/02_mcp_client/llamaindex/main.py
```
Ollama(`qwen3:8b`)가 떠 있어야 5)·6)이 동작한다. 1)~4)는 MCP 서버만 있으면 된다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 1) 서버 연결 | `MultiServerMCPClient({"company": {"command", "args", "transport": "stdio"}})` | `BasicMCPClient(sys.executable, args=[...])` |
| 2) 도구 불러오기 | `await client.get_tools()` → `StructuredTool` | `McpToolSpec(client=...).to_tool_list_async()` → `FunctionTool` |
| 도구 인자 스키마 | `args_schema` = 서버 inputSchema dict 그대로 | `fn_schema` = inputSchema로 만든 pydantic 모델 |
| 3) resource 읽기 | `client.get_resources("company", uris="docs://list")` → `Blob` | `client.read_resource(AnyUrl("docs://list"))` → SDK `ReadResourceResult` |
| 4) prompt 가져오기 | `client.get_prompt("company", "summarize_doc", arguments=...)` → `HumanMessage` 목록 | `client.get_prompt("summarize_doc", {...})` → `ChatMessage` 목록 |
| 5) 에이전트 | `create_agent(llm, tools, system_prompt=...)` + `ainvoke` | `FunctionAgent(tools=..., llm=..., system_prompt=...)` + `run`/`stream_events` |
| 6) prompt → LLM | `llm.ainvoke(prompt_messages)` | `llm.achat(prompt_messages)` |

### 설계 차이
- **변환 계층의 두께**
  - LangChain 어댑터는 MCP 결과를 LangChain 타입으로 끝까지 바꾼다. 도구 결과는 content 블록이 되고, resource는 `Blob`, prompt는 메시지가 된다.
  - LlamaIndex `BasicMCPClient`는 MCP SDK의 `ClientSession`을 상속한 얇은 래퍼다. resource는 SDK 타입 그대로 돌려주고, prompt만 `ChatMessage`로 바꾼다.
- **모델이 보는 도구 결과**
  - LangChain은 `TextContent`의 글자만 모델에 넘긴다. `structuredContent`는 artifact로 따로 두어 모델에 가지 않는다. `isError=True`면 `ToolMessage(status="error")`가 된다(`handle_tool_errors=True` 기본값).
  - LlamaIndex `McpToolSpec`은 도구 함수가 `CallToolResult` 객체를 그대로 돌려준다. 그래서 기본 동작에서는 `FunctionTool`이 그 repr 전체(`meta=None content=[TextContent(...)] structuredContent=... isError=False`)를 모델에 넘긴다.
  - 그래서 LlamaIndex 구현은 `async_callback=mcp_text`로 텍스트만 꺼내 LangChain과 조건을 맞췄다. `isError`면 예외를 내고, `FunctionAgent`가 잡아 오류 결과로 모델에 돌려준다. LlamaIndex로 MCP를 붙일 때 기억해 둘 차이다.
- **서버 묶음 단위**: LangChain은 서버 이름을 키로 하는 사전 하나에 여러 서버를 묶는다. resource와 prompt를 꺼낼 때는 서버 이름을 지정한다. LlamaIndex는 클라이언트 하나가 서버 하나를 맡는다. 서버가 여럿이면 클라이언트와 `McpToolSpec`을 서버마다 만든다.
- **호출마다 서버 재기동**: 두 라이브러리 모두 기본 사용법에서는 연결을 열어 두지 않는다. 도구 목록 조회, 도구 호출 한 번, resource 읽기, prompt 요청마다 "서버 프로세스 실행 → initialize → 요청 → 종료"를 새로 한다.
  - LangChain: `get_tools()`로 만든 도구는 세션 없이 연결 설정만 들고 있다가, 호출할 때마다 `create_session`을 한다.
  - LlamaIndex: `BasicMCPClient`의 메서드가 모두 `_run_session()`을 연다.
  - 이 서버는 상태가 없어 결과는 같지만, 프로세스 기동 비용이 매번 든다. 상태를 가진 서버(로그인, 대화 기록)에는 맞지 않는다.
  - 세션 유지 대안: LangChain은 `async with client.session("company") as s: tools = await load_mcp_tools(s)`, LlamaIndex는 `mcp.ClientSession`을 직접 열어 `McpToolSpec(client=session)`에 넘긴다.
- **리소스 템플릿 처리**: 두 구현은 `docs://list`만 URI로 직접 읽으므로 이 차이가 드러나지 않는다.
  - LangChain `get_resources(uris=None)`은 `list_resources`의 정적 리소스만 읽고 `docs://{name}` 같은 템플릿은 건너뛴다.
  - LlamaIndex `McpToolSpec(include_resources=True)`는 정적 리소스와 템플릿을 모두 "인자 없는 도구"로 붙인다. 템플릿은 `docs://{name}` 문자열 그대로 읽으려 해서 서버 허용 목록에서 거부될 것으로 보인다(소스로 추론, 미검증).
  - 템플릿은 양쪽 모두 URI를 직접 채워(`docs://onboarding_guide.md`) 읽는 것이 안전하다.
- **반복 한도 기본값**: LangChain `create_agent`는 `recursion_limit=9_999`(그래프 단계 단위)를 넣는다. LlamaIndex `FunctionAgent`는 `max_iterations=20`(LLM 호출 단위)이다. 명세에 한도가 없어 두 구현 모두 기본값을 쓴다. 도구를 잘못 부르는 루프에 빠지면 LlamaIndex가 훨씬 먼저 멈춘다.
- **async 전용**: MCP 도구는 코루틴만 있다. LangChain은 `invoke` 대신 `ainvoke`를 써야 하고, LlamaIndex도 `to_tool_list_async`와 `run`(이벤트 스트림)을 쓴다. 그래서 main은 `asyncio.run(main())`이다.

### 실행 결과 비교
실행 미검증이라 결과를 비교하지 않았다. 위 실행 명령으로 돌리면 다음을 대조하면 된다.
- 2) 도구 3개의 이름, 설명, 인자 타입이 양쪽에서 같은지
- 5) 질문 1에서 `lookup_org`를 부르는지, 질문 2에서 `days_between`을 부르는지. 도구 결과 줄은 양쪽 모두 텍스트 앞 150자다.
- 6) 같은 prompt 메시지로 만든 요약 비교

## 더 공부할 것
- 세션 유지 방식으로 바꿔, 도구 호출마다 서버가 뜨는 비용을 없애 보기(`client.session` / `ClientSession`)
- stdio 대신 streamable HTTP 전송으로 서버를 띄워 여러 클라이언트가 공유하게 하기
- LangChain `tool_name_prefix`, LlamaIndex `allowed_tools`로 여러 서버의 도구 이름 충돌과 노출 범위 다루기
- 도구 결과의 `structuredContent`(LangChain artifact)를 앱에서 활용하기
