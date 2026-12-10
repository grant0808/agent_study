"""
[07_mcp 01] MCP 서버 기초 — SDK 클라이언트로 서버 들여다보기(LLM 없음)

학습 목표
- 클라이언트가 서버의 tools·resources·prompts를 어떻게 "나열"하고 "호출/읽기/가져오기" 하는지 본다.
- 에이전트 프레임워크(LangChain·LlamaIndex) 어댑터가 속에서 하는 일이 바로 이 호출들이다.

핵심 개념
- stdio_client: 서버 파일을 자식 프로세스로 띄우고 (읽기, 쓰기) 스트림 쌍을 돌려준다.
- ClientSession: 그 스트림 위에서 JSON-RPC 요청을 보내는 세션. 먼저 initialize로 서로의 기능을 교환한다.
- 나열 API: list_tools / list_resources / list_resource_templates / list_prompts
  사용 API: call_tool / read_resource / get_prompt
- MCP 클라이언트 API는 async라서 main을 asyncio.run으로 돌린다.

실행: PYTHONIOENCODING=utf-8 uv run python 07_mcp/01_mcp_server_basics/shared/inspect_client.py  (실행 미검증)
서버: ./server.py
"""
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_PATH = Path(__file__).resolve().parent / "server.py"


def _text(contents) -> str:
    """TextContent·TextResourceContents 목록에서 텍스트만 이어 붙인다(이미지 등 다른 종류는 건너뜀)."""
    return "\n".join(c.text for c in contents if hasattr(c, "text"))


async def main() -> None:
    # 서버를 지금 쓰는 파이썬(가상환경)으로 띄운다. 그래야 서버도 같은 패키지를 본다.
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_PATH)])
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        # 1) initialize: 서버 정보와 지원 기능(capabilities)을 받는다.
        init = await session.initialize()
        print(f"== 1) 서버 이름: {init.serverInfo.name}")

        # 2) tools: 이름·설명·inputSchema. 모델에게 넘어가는 정보가 바로 이것이다.
        print("\n== 2) list_tools")
        for tool in (await session.list_tools()).tools:
            print(f"- {tool.name}: {tool.description}")
            print(f"  inputSchema: {tool.inputSchema}")

        # 3) call_tool: 결과는 content 목록(TextContent 등)과 isError로 온다.
        print("\n== 3) call_tool")
        for name, args in [("calculate", {"expression": "(3+4)*2"}), ("lookup_org", {"keyword": "보안팀"})]:
            result = await session.call_tool(name, args)
            print(f"- {name}({args}) isError={result.isError}\n{_text(result.content)}")

        # 4) resources: 고정 URI 리소스와 URI 템플릿은 따로 나열된다.
        print("\n== 4) resources")
        for res in (await session.list_resources()).resources:
            print(f"- resource: {res.uri} ({res.name})")
        for tpl in (await session.list_resource_templates()).resourceTemplates:
            print(f"- template: {tpl.uriTemplate} ({tpl.name})")
        listed = await session.read_resource("docs://list")
        print(f"read docs://list:\n{_text(listed.contents)}")
        doc = await session.read_resource("docs://remote_work_policy.txt")
        print(f"read docs://remote_work_policy.txt 앞 200자:\n{_text(doc.contents)[:200]}")

        # 5) prompts: 인자를 채우면 messages(역할+내용) 목록이 돌아온다. 모델 호출은 클라이언트 몫이다.
        print("\n== 5) prompts")
        for prompt in (await session.list_prompts()).prompts:
            arg_names = [a.name for a in prompt.arguments or []]
            print(f"- {prompt.name}{arg_names}: {prompt.description}")
        got = await session.get_prompt("summarize_doc", {"name": "onboarding_guide.md"})
        for msg in got.messages:
            print(f"[{msg.role}] 앞 200자:\n{_text([msg.content])[:200]}")

        # 6) 신뢰 경계: 허용 목록 밖 이름은 오류로 거부되어야 한다.
        print("\n== 6) 허용 밖 리소스 읽기")
        try:
            bad = await session.read_resource("docs://../../.env")
            print(f"거부되지 않음(문제): {_text(bad.contents)[:80]}")
        except Exception as e:  # 서버 오류는 McpError로 올라온다.
            print(f"거부됨: {type(e).__name__}: {e}")


if __name__ == "__main__":
    asyncio.run(main())
