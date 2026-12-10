# MCP 서버 기초 (FastMCP)

> 실행 미검증: 사용자 결정으로 서버 기동과 클라이언트 접속을 하지 않았다. 문법 검사, import, 등록 내용 확인(inspect), 설치된 `mcp` 1.30.0 소스 확인만 했다. 아래 출력 설명은 소스를 읽고 예상한 것이다.

## 개념
MCP(Model Context Protocol)는 LLM 앱(클라이언트)과 도구·데이터 제공자(서버)를 잇는 표준 프로토콜이다. 서버를 한 번 만들면 LangChain이든 LlamaIndex든 같은 서버를 붙여 쓸 수 있다. 그래서 이 주제는 라이브러리와 무관한 `shared` 구현 하나만 둔다.

서버가 내놓는 원시 기능은 세 가지다. 누가 쓰는지가 다르다.

| 원시 기능 | 누가 쓰나 | 이 서버의 항목 | 클라이언트 API | 돌려받는 것 |
| --- | --- | --- | --- | --- |
| tools | 모델이 골라 부른다 | `calculate(expression)`, `lookup_org(keyword)`, `days_between(start_date, end_date)` | `list_tools` / `call_tool` | `content` 목록(TextContent)과 `isError` |
| resources | 앱이 읽어 문맥에 넣는다(읽기 전용, URI로 식별) | 고정 `docs://list`, 템플릿 `docs://{name}` | `list_resources`, `list_resource_templates` / `read_resource` | `contents` 목록(TextResourceContents, text/plain) |
| prompts | 사용자가 고르는 템플릿 | `summarize_doc(name)` | `list_prompts` / `get_prompt` | `messages` 목록(이 서버는 user 메시지 하나) |

- 도구 설명은 06 `agent_tools.TOOL_DESCRIPTIONS`를 그대로 쓴다. inputSchema는 FastMCP가 함수 시그니처에서 만든다(세 도구 모두 string 인자, 모두 필수).
- `docs://list`는 문서 파일 이름 3개를 줄바꿈으로 이어 돌려준다(it_security_handbook.md, remote_work_policy.txt, onboarding_guide.md). `docs://{name}`은 그 파일 원문을 돌려준다.
- `summarize_doc`는 `"다음 문서를 한국어 세 문장으로 요약하라.\n\n{문서 원문}"`을 만든다. 모델 호출은 하지 않는다. 받은 메시지를 모델에 보내는 것은 클라이언트가 한다.
- 전송은 stdio다. 클라이언트가 `server.py`를 자식 프로세스로 띄우고 stdin/stdout으로 JSON-RPC를 주고받는다. stdout이 프로토콜 통로이므로 서버 코드에서는 `print`를 쓰지 않는다(로그는 stderr).

```mermaid
sequenceDiagram
    participant C as inspect_client.py (ClientSession)
    participant S as server.py (FastMCP, 자식 프로세스)
    C->>S: initialize
    S-->>C: serverInfo(company-tools), capabilities
    C->>S: tools/list, tools/call
    C->>S: resources/list, resources/templates/list, resources/read
    C->>S: prompts/list, prompts/get
```

### 신뢰 경계: 경로 조작 요청은 어디서 막히나
`docs://{name}`의 `name`은 외부에서 들어오는 값이다. 서버는 이 값으로 경로를 만들지 않고 허용 목록 `ALLOWED_DOCS`(파일 이름 → 경로)에서만 꺼낸다. 목록에 없으면 `ValueError("허용되지 않은 문서: {name}")`를 던진다. 다만 요청에 따라 막히는 위치가 다르다(소스 확인 기준, 실행 미검증).

| 요청 URI | 무슨 일이 일어나나 | 클라이언트가 볼 것으로 예상되는 오류 |
| --- | --- | --- |
| `docs://../../.env` (inspect_client 6단계) | 클라이언트의 pydantic `AnyUrl`이 `docs://../.env`로 정규화한다. 이 URI에는 `/`가 들어 있어 템플릿 정규식(`{name}` → `[^/]+`)과 맞지 않는다. 그래서 함수 본문까지 가지 않는다. | `McpError: Unknown resource: docs://../.env` |
| `docs://.env`처럼 템플릿과 맞는 이름 | 템플릿과 맞아서 `read_doc(".env")`가 불린다. 허용 목록 검사에서 막힌다. | `McpError: Error creating resource from template: 허용되지 않은 문서: .env` |
| `summarize_doc`에 허용 밖 name | prompt도 같은 허용 목록 검사를 쓴다. | `McpError`, 메시지에 `허용되지 않은 문서: ...` |

정리하면 6단계 출력에는 "허용되지 않은 문서" 문구가 나오지 않고 `Unknown resource`가 나올 것이다. 템플릿 매칭은 우연히 함께 막아 주는 것일 뿐이다. `docs://..%2F..%2F.env`처럼 `/`를 인코딩한 이름은 템플릿과 맞으므로, 실제로 신뢰 경계를 지키는 것은 허용 목록이다. 서버 안의 예외는 SDK가 JSON-RPC 오류(`code=0`, 메시지는 예외 문자열)로 바꾸고, 클라이언트에서는 `McpError`로 올라온다.

## 실행
```bash
uv run python 07_mcp/01_mcp_server_basics/shared/inspect_client.py
```
- 한글이 깨지면 UTF-8 출력을 켠다. bash에서는 `PYTHONIOENCODING=utf-8 uv run python ...`, PowerShell에서는 `$env:PYTHONIOENCODING="utf-8"`을 먼저 실행한다.
- `inspect_client.py`가 `sys.executable`로 `server.py`를 직접 띄우므로 서버를 따로 켤 필요가 없다. LLM과 Ollama도 쓰지 않는다.
- 출력 순서: 1) 서버 이름 2) list_tools(이름·설명·inputSchema) 3) `calculate("(3+4)*2")`, `lookup_org("보안팀")` 호출 결과 4) resource·템플릿 목록, `docs://list`, `docs://remote_work_policy.txt` 앞 200자 5) prompt 목록, `summarize_doc("onboarding_guide.md")` 메시지 앞 200자 6) `docs://../../.env` 거부 결과.
- 서버만 직접 띄우는 명령은 `uv run python 07_mcp/01_mcp_server_basics/shared/server.py`이다. stdio로 입력을 기다리며 화면에는 아무것도 나오지 않는다.

### MCP Inspector로 보기
설치된 `mcp` 패키지에는 CLI가 들어 있다(`mcp.cli`, `mcp` 실행 파일).
```bash
uv run mcp dev 07_mcp/01_mcp_server_basics/shared/server.py
```
- `mcp dev`는 내부에서 `npx @modelcontextprotocol/inspector`를 부른다. 그래서 **Node.js(npx)가 설치되어 PATH에 있어야 한다**. 없으면 "npx not found"를 출력하고 끝난다.
- CLI를 거치지 않고 Inspector를 바로 띄울 수도 있다.
  ```bash
  npx @modelcontextprotocol/inspector uv run python 07_mcp/01_mcp_server_basics/shared/server.py
  ```
- 브라우저 화면의 Tools / Resources / Prompts 탭에서 위 표의 항목을 보고 직접 호출할 수 있다. (실행 미검증)

## 구현 구성 (shared)
| 단계 | 사용한 API |
| --- | --- |
| 서버 생성 | `mcp.server.fastmcp.FastMCP("company-tools")` |
| 도구 등록 | `mcp.tool(name=..., description=...)(fn)` — 06 함수를 다시 정의하지 않고 그대로 등록 |
| 리소스 | `@mcp.resource("docs://list", description=...)`, `@mcp.resource("docs://{name}", description=...)` |
| 프롬프트 | `@mcp.prompt(name="summarize_doc", description=...)` |
| 서버 실행 | `mcp.run()` (기본 stdio) |
| 클라이언트 | `StdioServerParameters(command=sys.executable, args=[server.py])`, `mcp.client.stdio.stdio_client`, `mcp.ClientSession` |

### 설계 메모
- 이 주제는 라이브러리 비교를 하지 않는다. LangChain(`langchain-mcp-adapters`)과 LlamaIndex(`llama-index-tools-mcp`)는 이 서버를 각자의 도구 객체로 바꾸는 어댑터만 다르다. 두 어댑터의 비교는 07_mcp 다음 주제에서 다룬다. 어댑터가 속에서 하는 일은 결국 `inspect_client.py`의 `list_tools` / `call_tool` 호출이다.
- 리소스 템플릿 인자 이름(`{name}`)과 함수 인자 이름(`name`)이 같아야 FastMCP가 값을 넘긴다.
- 서버는 경로를 모두 `Path(__file__)` 기준으로 잡는다. 클라이언트가 어느 작업 폴더에서 띄워도 같은 파일을 읽는다.

### 실행 결과
실행 미검증. 위 "실행" 명령으로 직접 돌려 6단계 출력에서 거부 메시지가 무엇인지 확인해 보면 좋다.

## 더 공부할 것
- 다음 주제: 이 서버를 LangChain `MultiServerMCPClient`와 LlamaIndex `BasicMCPClient`/`McpToolSpec`으로 에이전트에 붙이기.
- stdio 말고 Streamable HTTP 전송으로 띄우면 여러 클라이언트가 같은 서버를 쓸 수 있다. 대신 인증을 따로 붙여야 한다.
- 신뢰 경계: 도구·리소스 인자는 모두 외부 입력이다. 허용 목록, 경로 정규화 뒤 루트 안인지 확인하기, 읽기 전용 권한을 기본으로 둔다. 06 `calculate`처럼 `eval` 대신 AST 화이트리스트를 쓰는 것도 같은 생각에서 나왔다.
- 도구 오류는 `isError=True` 결과로 돌아오고(모델이 보고 다시 시도할 수 있음), 리소스·프롬프트 오류는 JSON-RPC 오류(`McpError`)로 온다. 이 차이를 알아 둔다.
