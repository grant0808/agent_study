"""
[07_mcp/02_mcp_client] MCP 서버의 도구·resource·prompt를 LlamaIndex 에이전트에 붙이기 — LlamaIndex

학습 목표
- 01에서 만든 MCP 서버(shared/server.py)를 stdio 자식 프로세스로 띄워 연결한다.
- MCP 도구를 LlamaIndex FunctionTool로 바꿔 FunctionAgent에 그대로 붙인다(도구 코드를 다시 쓰지 않는다).
- 도구 말고 resource(읽기 전용 데이터)와 prompt(서버가 주는 프롬프트 템플릿)도 클라이언트에서 꺼내 본다.

핵심 개념
- BasicMCPClient: MCP 클라이언트(mcp ClientSession을 상속). 첫 인자가 http(s) URL이 아니면 명령어로 보고
  stdio로 서버를 띄운다. 설치본(llama-index-tools-mcp 0.4.8)은 list_tools·call_tool·read_resource·get_prompt
  등 메서드를 부를 때마다 _run_session()으로 "서버 실행 → initialize → 요청 → 종료"를 새로 한다.
  즉 연결을 열어 두지 않는다(도구 호출 한 번 = 서버 프로세스 한 번). 단순하지만 상태를 가진 서버에는 맞지 않는다.
- McpToolSpec: list_tools 결과(이름·설명·inputSchema)를 FunctionTool로 바꾼다. inputSchema(JSON 스키마)로
  pydantic 모델을 만들어 fn_schema에 넣으므로, 모델이 보는 인자 스키마는 서버가 준 그대로다.
  다만 도구 결과는 CallToolResult 객체 그대로라, async_callback(mcp_text)으로 텍스트만 꺼내 모델에 넘긴다.
- resource: client.read_resource(uri), prompt: client.get_prompt(name, args) → llama-index ChatMessage 목록.
  (McpToolSpec(include_resources=True)로 resource를 "인자 없는 도구"로 붙이는 길도 있지만 여기서는 직접 읽는다.)

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 설치본 소스 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 07_mcp/02_mcp_client/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent, ToolCall, ToolCallResult
from llama_index.core.tools import FunctionTool
from llama_index.llms.ollama import Ollama
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec
from pydantic import AnyUrl

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 이 주제는 임베딩을 쓰지 않는다(템플릿 통일용).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

AGENT_SYSTEM_PROMPT = "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."

# 명세의 루트 기준 경로. 어느 폴더에서 실행해도 찾도록 이 파일 위치(루트 = parents[3])에 붙여 절대 경로로 만든다.
SERVER_PATH = "07_mcp/01_mcp_server_basics/shared/server.py"
SERVER_ABS = str(Path(__file__).resolve().parents[3] / SERVER_PATH)

MC_QUESTIONS = [
    "한빛DB를 개발하는 팀의 팀장은 누구야?",
    "2026-12-24부터 2027-01-02까지 며칠이야?",
]


def preview(text: str, n: int = 150) -> str:
    return text[:n].replace("\n", " / ")


async def mcp_text(result) -> str:
    """CallToolResult → 텍스트만. 라이브러리 기본은 결과 객체의 repr 전체(content·structuredContent·isError)를
    모델에게 넘기므로, LangChain 어댑터처럼 TextContent의 text만 꺼내 준다."""
    text = "\n".join(c.text for c in result.content if c.type == "text")
    if result.isError:
        raise RuntimeError(text)  # FunctionAgent._call_tool이 잡아 오류 ToolOutput으로 모델에 돌려준다
    return text


async def load_tools(client: BasicMCPClient) -> list[FunctionTool]:
    """2) MCP 도구 → FunctionTool. 서버에 list_tools를 한 번 보내고 결과를 변환한다."""
    raw_tools = await McpToolSpec(client=client).to_tool_list_async()
    # 같은 함수·메타데이터로 다시 감싸고 async_callback만 붙인다. 콜백이 str을 돌려주면 acall이 그 문자열로 ToolOutput을 만든다.
    tools = [
        FunctionTool.from_defaults(async_fn=t.async_fn, tool_metadata=t.metadata, async_callback=mcp_text)
        for t in raw_tools
    ]
    print(f"=== 2) MCP 도구 {len(tools)}개 (LlamaIndex 도구 객체로 변환됨) ===")
    for t in tools:
        # fn_schema는 서버 inputSchema로 만든 pydantic 모델이다. 모델에게는 이 JSON 스키마가 넘어간다.
        schema = t.metadata.fn_schema.model_json_schema() if t.metadata.fn_schema else {}
        args = {k: v.get("type") for k, v in schema.get("properties", {}).items()}
        print(f"- {t.metadata.name} [{type(t).__name__}]: {t.metadata.description}")
        print(f"  인자: {json.dumps(args, ensure_ascii=False)}  필수: {schema.get('required', [])}")
    return tools


async def read_docs_list(client: BasicMCPClient) -> None:
    """3) resource 읽기. LlamaIndex는 MCP SDK의 read_resource를 그대로 노출한다(반환도 SDK 타입 ReadResourceResult)."""
    print("\n=== 3) resource 읽기: docs://list ===")
    result = await client.read_resource(AnyUrl("docs://list"))
    for c in result.contents:  # TextResourceContents(uri, mimeType, text) 목록
        print(f"[{c.uri}] mimeType={c.mimeType}")
        print(getattr(c, "text", "(바이너리 resource)"))


async def get_summary_prompt(client: BasicMCPClient):
    """4) prompt 가져오기. get_prompt는 SDK 결과를 llama-index ChatMessage 목록으로 바꿔 준다(LLM에 바로 넣을 수 있다)."""
    print("\n=== 4) prompt 가져오기: summarize_doc(name='onboarding_guide.md') ===")
    messages = await client.get_prompt("summarize_doc", {"name": "onboarding_guide.md"})
    for m in messages:
        print(f"[{m.role.value}] {preview(m.content or '', 300)}")
    return messages


async def run_agent(agent: FunctionAgent, question: str) -> str:
    """5) FunctionAgent로 질문 하나. 도구 호출은 McpToolSpec이 만든 async 함수 → client.call_tool → MCP 서버로 간다."""
    handler = agent.run(user_msg=question)  # run()마다 새 Context → 질문끼리 기록이 섞이지 않는다.
    async for ev in handler.stream_events():
        if isinstance(ev, ToolCallResult):
            # 라이브러리 기본은 CallToolResult의 repr을 넘기므로 mcp_text 콜백으로 텍스트만 꺼내 준다 → 모델이 보는 결과가 아래 출력 그대로다.
            print(f"[도구 결과] {ev.tool_name} → {preview(str(ev.tool_output.content))}")
        elif isinstance(ev, ToolCall):
            print(f"[도구 호출] {ev.tool_name}({json.dumps(ev.tool_kwargs, ensure_ascii=False)})")
    response = await handler
    return str(response.response.content or "")


async def main() -> None:
    # 1) 서버 연결 정보만 만든다. 실제 서버 프로세스는 아래 요청마다 새로 뜬다(모듈 docstring 참고).
    client = BasicMCPClient(sys.executable, args=[SERVER_ABS])
    print(f"=== 1) MCP 서버(stdio): {sys.executable} {SERVER_ABS} ===\n")

    tools = await load_tools(client)
    await read_docs_list(client)
    prompt_messages = await get_summary_prompt(client)

    # thinking=False: qwen3의 <think> 추론을 끈다(LangChain reasoning=False).
    llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, thinking=False, request_timeout=120.0)
    agent = FunctionAgent(tools=tools, llm=llm, system_prompt=AGENT_SYSTEM_PROMPT)

    print("\n=== 5) FunctionAgent + MCP 도구 ===")
    for i, question in enumerate(MC_QUESTIONS, 1):
        print(f"\n--- 질문 {i}: {question} ---")
        print(f"[답] {await run_agent(agent, question)}")

    # 6) (보너스) 서버가 준 prompt 메시지를 그대로 LLM에 보낸다. 프롬프트 문구는 서버가 관리하고 클라이언트는 쓰기만 한다.
    print("\n=== 6) (보너스) summarize_doc prompt → LLM 요약 ===")
    summary = await llm.achat(prompt_messages)
    print(summary.message.content)


if __name__ == "__main__":
    asyncio.run(main())
