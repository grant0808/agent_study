"""
[08_projects/03] MCP 개인 비서 — MCP 클라이언트·에이전트 구성 (LangChain)

학습 목표
- MCP 서버 세 개(company: 회사 도구, docs: 사내 문서 RAG, notes: 개인 메모)의 도구를 에이전트 하나에 묶는다(07_mcp).
- checkpointer + thread_id로 턴 사이 대화를 기억한다(06_agent/03_memory 단기 기억).
- 메모 추가·삭제(add_note, delete_note)는 실행 전에 사람 승인을 받는다(06_agent/05_human_in_the_loop).

핵심 개념
- 세션 유지: MultiServerMCPClient.get_tools()로 받은 도구는 호출할 때마다 stdio 서버 프로세스를 새로 띄운다
  (설치본 langchain-mcp-adapters 0.3.2 tools.py, session=None이면 호출마다 create_session). docs 서버는 시작할 때
  인덱스를 만드므로 그러면 호출마다 인덱스를 다시 만든다. 그래서 `client.session(name)`으로 서버별 세션을 열어
  AsyncExitStack에 실행 내내 붙들어 두고, `load_mcp_tools(session)`으로 그 세션을 쓰는 도구를 만든다.
- HumanInTheLoopMiddleware(설치본 langchain 1.5.2): create_agent의 "모델 응답 직후(after_model)" 단계에서
  interrupt_on에 있는 도구 호출을 모아 interrupt 하나로 멈춘다(기본 interrupt_mode="batched").
  MCP 도구는 서버 쪽 함수라 06/05처럼 도구 안에서 interrupt()를 부를 수 없다. 도구를 감싸는 래퍼를 쓰는 대신
  미들웨어를 고른 이유: 도구를 고치지 않고 이름만으로 승인 대상을 정하고, 거부 시 "실행하지 않았다"는
  ToolMessage(status="error")까지 만들어 모델에 돌려준다.
  재개 값: Command(resume={"decisions": [{"type": "approve"} 또는 {"type": "reject"}, ...]}),
  decisions는 interrupt 값의 action_requests와 같은 순서·개수여야 한다.

실행: 단독 실행 파일이 아니다. main.py가 import한다.
서버: ../../07_mcp/01_mcp_server_basics/shared/server.py, ../../07_mcp/03_rag_as_mcp/langchain/server.py, servers/notes_server.py
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# 서버 경로는 이 파일 위치 기준으로 잡아 작업 폴더와 무관하게 찾는다.
PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parents[1]
SERVERS = {
    "company": ROOT / "07_mcp" / "01_mcp_server_basics" / "shared" / "server.py",
    "docs": ROOT / "07_mcp" / "03_rag_as_mcp" / "langchain" / "server.py",
    "notes": PROJECT_DIR / "servers" / "notes_server.py",
}
# True = approve·edit·reject·respond 모두 허용. 이 프로젝트의 CLI는 approve·reject만 보낸다.
INTERRUPT_ON = {"delete_note": True, "add_note": True}

ASSISTANT_PROMPT = (
    "너는 개인 업무 비서다. 조직·계산·날짜는 lookup_org·calculate·days_between으로, "
    "사내 규정은 search_docs나 ask_docs로, 메모는 add_note·list_notes·search_notes·delete_note로 처리한다. "
    "도구 결과만 근거로 답하고, 도구 결과에 없는 내용은 지어내지 마라. "
    "메모를 추가하거나 삭제할 때는 실행 전에 사용자 승인 단계가 있음을 안내하고, 승인이 거부되면 다시 시도하지 마라. "
    "메모를 지울 때는 list_notes나 search_notes로 note_id를 먼저 확인한다. "
    "한국어로 짧게 답하라."
)


@asynccontextmanager
async def open_assistant():
    """세 MCP 서버 세션을 열어 둔 채 (agent, {서버 이름: 도구 목록})을 넘긴다. 블록을 나가면 세션·서버가 닫힌다."""
    client = MultiServerMCPClient(
        {name: {"command": sys.executable, "args": [str(path)], "transport": "stdio"} for name, path in SERVERS.items()}
    )
    async with AsyncExitStack() as stack:
        tools_by_server = {}
        for name in SERVERS:
            # 여기서 서버 프로세스가 뜨고 initialize까지 끝난다. docs 서버는 이때 인덱스를 한 번 만든다.
            session = await stack.enter_async_context(client.session(name))
            tools_by_server[name] = await load_mcp_tools(session, server_name=name)
        tools = [t for server_tools in tools_by_server.values() for t in server_tools]
        # 이름이 겹치면 ToolNode 사전에서 뒤 서버 도구가 앞의 것을 조용히 덮어쓰므로(07_mcp/04) 시작 전에 막는다.
        names = [t.name for t in tools]
        if len(names) != len(set(names)):
            raise RuntimeError(f"서버 사이에 도구 이름이 겹친다: {names}")

        llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
        agent = create_agent(
            llm,
            tools,
            system_prompt=ASSISTANT_PROMPT,
            middleware=[HumanInTheLoopMiddleware(interrupt_on=INTERRUPT_ON)],
            # checkpointer: thread_id별로 대화(메시지 목록)와 멈춘 위치를 저장한다. 기억과 승인 재개 둘 다 이것에 기댄다.
            checkpointer=InMemorySaver(),
        )
        yield agent, tools_by_server
