"""
[07_mcp 04] 여러 MCP 서버를 쓰는 에이전트 — LangChain

학습 목표
- 에이전트 하나가 MCP 서버 두 개(company: 회사 도구, rag: 사내 문서 RAG)의 도구를 한꺼번에 받아,
  질문 하나 안에서 서버를 넘나들며 도구를 고르는 모습을 본다.
- 도구가 어느 서버에서 왔는지 표시하는 법과, 이름이 겹치면 어떻게 되는지 확인한다.

핵심 개념
- MultiServerMCPClient({"company": {...}, "rag": {...}}): 서버 이름 → 연결 설정 사전.
  변환된 도구 객체에는 서버 이름이 남지 않는다(StructuredTool.metadata에는 MCP annotations만 들어간다.
  설치본 langchain-mcp-adapters 0.3.2 tools.py). 그래서 서버별로 도구를 받아 "도구 이름 → 서버" 표를 직접 만든다.
- 이름 충돌: create_agent 안의 ToolNode는 {tool.name: tool} 사전에 차례로 넣는다(langgraph prebuilt
  tool_node.py). 이름이 같으면 뒤에 온 도구가 앞의 것을 경고 없이 덮어쓰고, 모델에게도 그 하나만 보인다.
  어댑터의 해결책은 tool_name_prefix=True → "rag_search_docs"처럼 서버 이름을 붙인다.
- 세션: client.get_tools()로 받은 도구는 세션이 없어서 호출할 때마다 서버 프로세스를 새로 띄운다(stdio).
  rag 서버는 시작할 때(lifespan) 인덱스를 만들므로 rag 도구를 부를 때마다 인덱스를 다시 만든다.
  그래서 client.session(name)으로 서버별 세션을 main 동안 열어 두고, load_mcp_tools(session, ...)로
  그 세션을 쓰는 도구를 만든다. 서버 시작(인덱스 구축)은 처음 한 번만 든다.

실행: PYTHONIOENCODING=utf-8 uv run python 07_mcp/04_mcp_agent/langchain/main.py 
대응 구현: ../llamaindex/main.py
서버: ../../01_mcp_server_basics/shared/server.py, ../../03_rag_as_mcp/langchain/server.py
상태: 실행 미검증(사용자 결정으로 실행하지 않음)
"""
import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# 서버 경로는 이 파일 위치 기준(07_mcp 폴더)으로 잡아 작업 폴더와 무관하게 찾는다.
MCP_DIR = Path(__file__).resolve().parents[2]
SERVERS = {
    "company": MCP_DIR / "01_mcp_server_basics" / "shared" / "server.py",
    "rag": MCP_DIR / "03_rag_as_mcp" / "langchain" / "server.py",
}
MCP_AGENT_PROMPT = (
    "너는 사내 업무 도우미다. 조직·계산·날짜는 회사 도구로, 사내 규정은 search_docs나 ask_docs로 확인하고, "
    "도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."
)
MA_QUESTIONS = [
    "보안팀장은 누구이고, 보안 사고는 발견 후 몇 시간 안에 신고해야 해?",
    "정하은이 속한 팀의 팀장은 누구이고, 재택근무는 일주일에 몇 번까지 가능해?",
]


def preview(text: str, n: int = 100) -> str:
    """앞 n자를 한 줄로 보여 준다."""
    return str(text)[:n].replace("\n", " / ")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


async def main() -> None:
    # MultiServerMCPClient는 연결 설정 묶음으로만 쓴다. 이 시점에는 아직 프로세스가 뜨지 않는다.
    client = MultiServerMCPClient(
        {name: {"command": sys.executable, "args": [str(path)], "transport": "stdio"} for name, path in SERVERS.items()}
    )

    # AsyncExitStack: 세션 컨텍스트 여러 개를 한 블록에서 열어 두고, 블록이 끝날 때 한꺼번에 닫는다.
    # main 끝까지 두 서버 프로세스를 유지하므로 에이전트 실행도 이 블록 안에서 한다.
    async with AsyncExitStack() as stack:
        # 1) 서버별 세션을 열고 그 세션으로 도구를 만든다.
        #    시간 = 프로세스 기동 + initialize(rag는 lifespan 인덱스 구축 포함) + list_tools.
        section("1) 서버별 MCP 도구 (stdio, 세션 유지)")
        tools, server_of, warnings = [], {}, []
        for name, path in SERVERS.items():
            start = time.perf_counter()
            session = await stack.enter_async_context(client.session(name))
            server_tools = await load_mcp_tools(session, server_name=name)
            elapsed = time.perf_counter() - start
            rel = path.relative_to(MCP_DIR.parent).as_posix()
            print(f"\n[{name}] {rel} — 도구 {len(server_tools)}개, 서버 시작(기동+initialize+list_tools) {elapsed:.2f}s")
            for t in server_tools:
                # args_schema는 pydantic 모델이 아니라 서버가 보낸 JSON Schema dict 그대로다.
                props = {k: v.get("type") for k, v in t.args_schema.get("properties", {}).items()}
                print(f"- {name}.{t.name}: {t.description}")
                print(f"  인자: {json.dumps(props, ensure_ascii=False)}  필수: {t.args_schema.get('required', [])}")
                if t.name in server_of:
                    warnings.append(f"{t.name} ({server_of[t.name]} vs {name})")
                server_of[t.name] = name  # 겹치면 ToolNode처럼 마지막 서버가 이긴다
            tools.extend(server_tools)

        # 2) 합치기. 이름이 겹치면 ToolNode 사전에서 뒤의 도구가 앞의 것을 조용히 덮어쓴다(위 docstring 참고).
        section("2) 도구 합치기")
        for w in warnings:
            print(f"[경고] 도구 이름 충돌: {w} → 마지막 서버 도구만 모델에 보이고 실행된다 (tool_name_prefix=True로 해결)")
        print(f"합친 도구 {len(tools)}개: " + ", ".join(f"{server_of[t.name]}.{t.name}" for t in tools))

        # 3) 두 서버의 도구를 에이전트 하나에 넘긴다. 모델은 서버 구분 없이 이름·설명만 보고 고른다.
        llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
        agent = create_agent(llm, tools, system_prompt=MCP_AGENT_PROMPT)
        section(f"3) create_agent + 두 서버의 MCP 도구 (LLM={LLM_MODEL})")
        for i, question in enumerate(MA_QUESTIONS, 1):
            print(f"\n--- 질문 {i}: {question} ---")
            # MCP 도구는 coroutine만 있으므로 ainvoke로 부른다.
            state = await agent.ainvoke({"messages": [HumanMessage(question)]})
            final = ""
            for msg in state["messages"]:
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for call in msg.tool_calls:
                        server = server_of.get(call["name"], "?")
                        print(f"[도구 호출] {server}.{call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
                elif isinstance(msg, ToolMessage):
                    # MCP 결과는 content 블록 목록([{"type":"text","text":...}])이라 .text로 글자만 꺼낸다.
                    print(f"[도구 결과] {server_of.get(msg.name, '?')}.{msg.name} → {preview(msg.text)}")
                elif isinstance(msg, AIMessage):
                    final = msg.text
            print(f"[최종 답] {final}")


if __name__ == "__main__":
    asyncio.run(main())
