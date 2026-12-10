"""
[07_mcp 02] MCP 클라이언트 — 01의 회사 도구 서버를 LangChain 에이전트에 붙이기

학습 목표
- MCP 서버(01 shared/server.py)를 자식 프로세스로 띄우고, 서버의 tools를 LangChain 도구 객체로 바꿔
  create_agent에 그대로 넘긴다. 도구 코드를 이 파일에 한 줄도 다시 쓰지 않는다는 점이 핵심이다.
- 도구 말고 resources·prompts도 어댑터로 꺼내 쓸 수 있는지 확인한다.

핵심 개념
- langchain-mcp-adapters: MCP ↔ LangChain 변환 계층.
  - tools  → StructuredTool (args_schema = 서버가 준 inputSchema dict 그대로, 실행은 async 전용)
  - resources → langchain_core Blob (as_string()으로 본문, metadata["uri"]로 출처)
  - prompts → HumanMessage/AIMessage 목록 (모델에 바로 넣을 수 있는 형태)
- MultiServerMCPClient: 서버 이름 → 연결 설정 사전. 여러 서버를 한 클라이언트로 묶을 수 있다.
  get_tools/get_resources/get_prompt는 호출마다 세션을 새로 연다. stdio에서는 "호출마다 서버 프로세스를
  새로 띄운다"는 뜻이다(도구 호출 한 번에도 새 세션). 상태를 가진 서버라면 client.session(...)으로 세션을 유지해야 한다.
- MCP 도구는 async 함수로만 실행된다. 그래서 에이전트도 invoke 대신 ainvoke로 부른다.

실행: PYTHONIOENCODING=utf-8 uv run python 07_mcp/02_mcp_client/langchain/main.py
대응 구현: ../llamaindex/main.py
서버: ../../01_mcp_server_basics/shared/server.py
상태: 실행 미검증(사용자 결정으로 실행하지 않음)
"""
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

SERVER_PATH = "07_mcp/01_mcp_server_basics/shared/server.py"
# 자식 프로세스는 현재 작업 폴더를 물려받으므로, 어디서 실행해도 서버를 찾도록 이 파일 위치 기준 절대 경로로 넘긴다.
SERVER_ABS = str(Path(__file__).resolve().parents[3] / SERVER_PATH)
SERVER_NAME = "company"
AGENT_SYSTEM_PROMPT = (
    "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. "
    "계산은 반드시 calculate 도구로 한다."
)
MC_QUESTIONS = [
    "한빛DB를 개발하는 팀의 팀장은 누구야?",
    "2026-12-24부터 2027-01-02까지 며칠이야?",
]


def preview(text: str, n: int = 150) -> str:
    """앞 n자를 한 줄로 보여 준다."""
    return str(text)[:n].replace("\n", " / ")


async def main() -> None:
    # 1) 서버 연결 설정. 이 시점에는 아직 아무 프로세스도 뜨지 않는다(호출할 때 세션을 연다).
    #    command에 sys.executable을 쓰는 이유: 지금 가상환경의 파이썬(mcp 설치됨)으로 서버를 띄우기 위해서다.
    client = MultiServerMCPClient(
        {SERVER_NAME: {"command": sys.executable, "args": [SERVER_ABS], "transport": "stdio"}}
    )
    print(f"=== 1) MCP 서버(stdio): {SERVER_NAME} → {sys.executable} {SERVER_ABS} ===\n")

    # 2) 도구 불러오기: 서버의 tools/list 결과가 LangChain StructuredTool 목록이 된다.
    tools = await client.get_tools()
    print(f"=== 2) MCP 도구 {len(tools)}개 (StructuredTool로 변환됨) ===")
    for t in tools:
        # args_schema는 pydantic 모델이 아니라 서버가 보낸 JSON Schema dict 그대로다.
        schema = t.args_schema
        props = ", ".join(f"{k}:{v.get('type')}" for k, v in schema.get("properties", {}).items())
        print(f"- {t.name} ({type(t).__name__})\n    설명: {t.description}\n    입력: {props} / required={schema.get('required', [])}")

    # 3) resource 읽기: 어댑터의 get_resources(uris=...)가 MCP read_resource 결과를 Blob으로 바꿔 준다.
    #    uris를 빼면 list_resources에 나온 정적 리소스만 읽고, docs://{name} 같은 템플릿은 건너뛴다.
    print("\n=== 3) resource 읽기: docs://list ===")
    blobs = await client.get_resources(SERVER_NAME, uris="docs://list")
    for blob in blobs:
        print(f"- uri={blob.metadata['uri']}, mime={blob.mimetype}")
        print(blob.as_string())

    # 4) prompt 가져오기: 서버 템플릿에 인자를 채워 받은 메시지가 LangChain 메시지로 온다.
    print("\n=== 4) prompt 가져오기: summarize_doc(name='onboarding_guide.md') ===")
    prompt_messages = await client.get_prompt(SERVER_NAME, "summarize_doc", arguments={"name": "onboarding_guide.md"})
    for m in prompt_messages:
        print(f"- {type(m).__name__} ({len(m.text)}자): {preview(m.text, 300)}")

    # 5) 에이전트: MCP 도구 목록을 보통 LangChain 도구처럼 그대로 넘긴다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    agent = create_agent(llm, tools, system_prompt=AGENT_SYSTEM_PROMPT)
    print(f"\n=== 5) create_agent + MCP 도구 (LLM={LLM_MODEL}) ===")
    for i, question in enumerate(MC_QUESTIONS, 1):
        print(f"\n--- 질문 {i}: {question} ---")
        # MCP 도구는 coroutine만 있으므로 동기 invoke를 쓰면 도구 실행에서 오류가 난다.
        state = await agent.ainvoke({"messages": [HumanMessage(question)]})
        final = ""
        for msg in state["messages"]:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for call in msg.tool_calls:
                    print(f"  도구 호출: {call['name']}({call['args']})")
            elif isinstance(msg, ToolMessage):
                # MCP 결과는 content 블록 목록([{"type":"text","text":...}])이라 .text로 글자만 꺼낸다.
                print(f"  결과: {preview(msg.text)}")
            elif isinstance(msg, AIMessage):
                final = msg.text
        print(f"  [최종 답] {final}")

    # 6) (보너스) 4)에서 받은 prompt 메시지를 고치지 않고 LLM에 그대로 보낸다.
    #    prompt는 "사용자가 고르는 템플릿"이므로 에이전트·도구 없이 바로 모델 입력이 된다.
    print("\n=== 6) (보너스) summarize_doc prompt → LLM 요약 ===")
    summary = await llm.ainvoke(prompt_messages)
    print(summary.text)


if __name__ == "__main__":
    asyncio.run(main())
