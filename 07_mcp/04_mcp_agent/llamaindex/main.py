"""
[07_mcp/04_mcp_agent] 에이전트 하나에 MCP 서버 여러 개(회사 도구 + RAG) 붙이기 — LlamaIndex

학습 목표
- 서버 두 개(company: 01 shared/server.py, rag: 03 llamaindex/server.py)의 도구를 한 FunctionAgent에 합쳐 준다.
- 질문 하나에 회사 도구와 RAG 도구를 넘나들며 고르는 모습을 본다.
- 도구가 어느 서버에서 왔는지 표시하고, 이름이 겹치면 어떻게 되는지 확인한다.

핵심 개념
- LlamaIndex에는 LangChain MultiServerMCPClient 같은 "여러 서버 묶음" 클라이언트가 없다.
  서버마다 mcp SDK ClientSession을 열고 McpToolSpec(client=session).to_tool_list_async()로 받은 FunctionTool 목록을 합친다.
  FunctionTool에는 서버 정보가 남지 않으므로, 출처는 서버별 목록에서 {도구 이름: 서버 이름}으로 직접 매핑한다.
- 이름 충돌: 설치본 llama-index-core 0.14.26 base_agent.py는 도구 실행 시
  tools_by_name = {tool.metadata.name: tool for tool in tools} 로 찾는다 → 겹치면 모델에는 둘 다 보이고 실행은 목록 뒤쪽 도구.
  McpToolSpec(0.4.8)에는 이름 접두사 옵션도 없다. 그래서 합치기 전에 직접 검사해 경고를 낸다.
- 세션 유지: llama-index의 BasicMCPClient(stdio)는 요청마다 "서버 실행 → initialize → 요청 → 종료"를 새로 하고,
  연결을 열어 두는 공개 API가 없다. rag 서버는 lifespan에서 인덱스를 만들므로 그대로 쓰면 도구 호출마다 재임베딩한다.
  McpToolSpec은 ClientSession(list_tools·call_tool)만 있으면 되므로, mcp SDK의 stdio_client + ClientSession을
  AsyncExitStack으로 main 동안 열어 두고 그 세션을 넘긴다. 그래서 서버 시작 시간(rag는 인덱스 구축)은 처음 한 번만 든다.
- 도구 결과: McpToolSpec 기본 함수는 CallToolResult 객체를 그대로 돌려줘 모델이 repr 덤프를 본다.
  여기서는 content의 텍스트만 꺼내 넘기도록 함수 하나를 바꾼다(TextMcpToolSpec).

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 설치본 소스 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 07_mcp/04_mcp_agent/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent, ToolCall, ToolCallResult
from llama_index.core.tools import FunctionTool
from llama_index.llms.ollama import Ollama
from llama_index.tools.mcp import McpToolSpec
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 임베딩은 rag 서버가 쓴다(템플릿 통일용).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MCP_AGENT_PROMPT = "너는 사내 업무 도우미다. 조직·계산·날짜는 회사 도구로, 사내 규정은 search_docs나 ask_docs로 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."

# 서버 이름 → 스크립트 경로. 어느 cwd에서 실행해도 되도록 이 파일 위치 기준 절대 경로로 만든다.
SERVERS = {
    "company": ROOT / "07_mcp" / "01_mcp_server_basics" / "shared" / "server.py",
    "rag": ROOT / "07_mcp" / "03_rag_as_mcp" / "llamaindex" / "server.py",
}

MA_QUESTIONS = [
    "보안팀장은 누구이고, 보안 사고는 발견 후 몇 시간 안에 신고해야 해?",
    "정하은이 속한 팀의 팀장은 누구이고, 재택근무는 일주일에 몇 번까지 가능해?",
]


def preview(text: str, n: int = 100) -> str:
    return text[:n].replace("\n", " / ")


class TextMcpToolSpec(McpToolSpec):
    """McpToolSpec에서 도구 함수만 바꾼다: CallToolResult 대신 텍스트 내용만 돌려준다."""

    def _create_tool_fn(self, tool_name: str):
        # shortcut: 설치본(0.4.8)의 내부 메서드를 덮어쓴다. 패키지가 이 이름을 바꾸면 to_tool_list_async 뒤에 감싸는 방식으로 옮긴다.
        async def async_tool_fn(**kwargs):
            result = await self.client.call_tool(tool_name, kwargs)  # ClientSession.call_tool(name, arguments)
            text = "\n".join(c.text if c.type == "text" else f"[{c.type} 콘텐츠]" for c in result.content)
            return f"[도구 오류] {text}" if result.isError else text

        return async_tool_fn


async def load_server_tools(stack: AsyncExitStack, name: str, path: Path) -> list[FunctionTool]:
    """서버 하나를 띄워 세션을 stack에 걸어 두고(main 끝까지 유지) 도구를 받는다. 걸린 시간 = 서버 시작 시간."""
    start = time.perf_counter()
    read, write = await stack.enter_async_context(
        stdio_client(StdioServerParameters(command=sys.executable, args=[str(path)])))
    # read timeout은 ClientSession 기본값(없음)을 쓴다(LangChain과 같음). ask_docs는 서버 쪽 Ollama request_timeout=120이 막는다.
    session = await stack.enter_async_context(ClientSession(read, write))
    await session.initialize()  # rag는 여기까지가 인덱스 구축(lifespan)
    tools = await TextMcpToolSpec(client=session).to_tool_list_async()  # list_tools
    elapsed = time.perf_counter() - start
    print(f"\n[{name}] {path.relative_to(ROOT).as_posix()} — 도구 {len(tools)}개, "
          f"서버 시작(기동+initialize+list_tools) {elapsed:.2f}s")
    for t in tools:
        schema = t.metadata.fn_schema.model_json_schema() if t.metadata.fn_schema else {}
        args = {k: v.get("type") for k, v in schema.get("properties", {}).items()}
        print(f"- {name}.{t.metadata.name}: {t.metadata.description}")
        print(f"  인자: {json.dumps(args, ensure_ascii=False)}  필수: {schema.get('required', [])}")
    return tools


def merge_tools(tools_by_server: dict[str, list[FunctionTool]]) -> tuple[list[FunctionTool], dict[str, str]]:
    """서버별 목록을 하나로 합치고 {도구 이름: 서버 이름}을 만든다. 이름이 겹치면 경고한다."""
    merged, origin = [], {}
    for server, tools in tools_by_server.items():
        for t in tools:
            name = t.metadata.name
            if name in origin:
                # FunctionAgent는 이름→도구 dict로 실행하므로 뒤에 온 도구가 앞 도구를 덮는다(모듈 docstring 참고).
                print(f"[경고] 도구 이름 충돌: {name} ({origin[name]} vs {server}) → 모델에는 둘 다 보이고 실행은 {server} 쪽")
            origin[name] = server
            merged.append(t)
    return merged, origin


async def run_agent(agent: FunctionAgent, question: str, origin: dict[str, str]) -> str:
    """질문 하나. 도구 호출마다 어느 서버로 갔는지 함께 찍는다."""
    handler = agent.run(user_msg=question)  # run()마다 새 Context → 질문끼리 기록이 섞이지 않는다.
    async for ev in handler.stream_events():
        if isinstance(ev, ToolCallResult):
            print(f"[도구 결과] {origin.get(ev.tool_name, '?')}.{ev.tool_name} → {preview(str(ev.tool_output.content))}")
        elif isinstance(ev, ToolCall):
            print(f"[도구 호출] {origin.get(ev.tool_name, '?')}.{ev.tool_name}"
                  f"({json.dumps(ev.tool_kwargs, ensure_ascii=False)})")
    response = await handler
    return str(response.response.content or "")


async def main() -> None:
    async with AsyncExitStack() as stack:  # 블록이 끝날 때 두 세션과 서버 프로세스를 닫는다.
        print("=== 1) 서버별 MCP 도구 (stdio, 세션 유지) ===")
        tools_by_server = {name: await load_server_tools(stack, name, path) for name, path in SERVERS.items()}

        print("\n=== 2) 도구 합치기 ===")
        tools, origin = merge_tools(tools_by_server)
        print(f"합친 도구 {len(tools)}개: {', '.join(f'{s}.{n}' for n, s in origin.items())}")

        # thinking=False: qwen3의 <think> 추론을 끈다(LangChain reasoning=False).
        llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, thinking=False, request_timeout=120.0)
        agent = FunctionAgent(tools=tools, llm=llm, system_prompt=MCP_AGENT_PROMPT)

        print(f"\n=== 3) FunctionAgent + 두 서버의 MCP 도구 (LLM={LLM_MODEL}) ===")
        for i, question in enumerate(MA_QUESTIONS, 1):
            print(f"\n--- 질문 {i}: {question} ---")
            print(f"[최종 답] {await run_agent(agent, question, origin)}")


if __name__ == "__main__":
    asyncio.run(main())
