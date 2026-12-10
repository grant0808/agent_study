"""
[06_agent/03_memory] 단기 메모리 vs 장기 메모리 — LlamaIndex

학습 목표
- 단기 메모리(한 세션 안의 대화 기록)와 장기 메모리(세션을 넘어 남는 사실 저장소)의 차이를 본다.
- 새 세션(session-B)에서는 단기 메모리가 비어 있어, 장기 메모리 도구(recall)로만 기억을 꺼낼 수 있음을 체감한다.
  MEM_SCRIPT 2번("내가 어느 팀이라고 했지?")은 같은 세션 대화 기록(단기)만으로 답할 수 있고,
  3·4번은 세션이 바뀌어 기록이 없으므로 recall(장기)이 필요하다. 4번은 recall로 팀을 찾은 뒤 lookup_org까지 이어야 한다.

핵심 개념
- Memory: LlamaIndex의 단기 메모리. session_id별로 채팅 메시지를 저장하고(기본은 인메모리 SQLite),
  token_limit을 넘으면 오래된 메시지를 LLM 입력에서 밀어낸다. agent.run(..., memory=memory)로 넘기면
  에이전트가 사용자 메시지·도구 호출·답을 그 객체에 쌓는다. 같은 Memory를 다시 넘기면 대화가 이어진다.
  LangChain의 checkpointer(InMemorySaver) + thread_id에 해당.
- 장기 메모리: LlamaIndex에는 LangGraph InMemoryStore 같은 "에이전트 전용 장기 저장소"가 없다. 그래서 세션과
  무관하게 하나만 만드는 VectorStoreIndex([])에 사실을 Document로 insert하고, retriever로 찾는 도구를 직접 만든다.
  (Memory의 memory_blocks(VectorMemoryBlock 등)도 있지만, 명세대로 "에이전트가 도구로 저장·조회"하는 방식을 맞췄다.)

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/03_memory/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent, ToolCall, ToolCallResult
from llama_index.core.memory import Memory
from llama_index.core.tools import FunctionTool
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# 01_tool_calling의 shared 도구 원본 함수를 파일 위치 기준으로 넣는다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

USER_ID = "user-1"
TOKEN_LIMIT = 4000
RECALL_TOP_K = 3

AGENT_SYSTEM_PROMPT = "너는 사내 업무 도우미다. 필요하면 도구로 사실을 확인하고, 도구 결과만 근거로 한국어로 짧게 답하라. 계산은 반드시 calculate 도구로 한다."
MEMORY_SYSTEM_PROMPT = AGENT_SYSTEM_PROMPT + " 사용자가 자기 정보를 알려 주면 remember로 저장하고, 사용자에 대해 모르는 것을 물으면 먼저 recall로 찾아본다."

REMEMBER_DESC = "사용자에 대해 오래 기억할 사실 한 문장을 저장한다. 사용자가 자기 정보를 알려 주면 저장한다."
RECALL_DESC = "저장해 둔 사용자 사실 중 query와 관련된 것을 찾는다."

MEM_SCRIPT = [
    ("session-A", "내 이름은 민지고 플랫폼팀에서 일해. 기억해 줘."),
    ("session-A", "내가 어느 팀이라고 했지?"),
    ("session-B", "내 이름과 팀이 뭐였지?"),
    ("session-B", "우리 팀 팀장은 누구야?"),
]


# ---------------------------------------------------------------- 1) 장기 메모리(세션 공유 저장소 + 도구)
def make_memory_tools(index: VectorStoreIndex) -> list[FunctionTool]:
    """장기 메모리 인덱스에 쓰고 읽는 remember·recall 도구를 만든다.

    LlamaIndex에는 "장기 기억 저장 도구"가 기본으로 없어 index.insert와 retriever를 감싸 직접 만들었다.
    인덱스는 세션과 무관하게 하나라서, session-A에서 저장한 사실을 session-B에서 찾을 수 있다.
    """
    # LangChain의 namespace ("memories", USER_ID)에 해당: 이 사용자의 사실만 검색 대상으로 거른다.
    retriever = index.as_retriever(
        similarity_top_k=RECALL_TOP_K,
        filters=MetadataFilters(filters=[ExactMatchFilter(key="user_id", value=USER_ID)]),
    )

    def remember(fact: str) -> str:
        # user_id는 거르기용이다. 본문만 임베딩해야 LangChain(본문만 임베딩)과 검색 점수가 같아진다.
        index.insert(
            Document(
                text=fact,
                metadata={"user_id": USER_ID},
                excluded_embed_metadata_keys=["user_id"],
                excluded_llm_metadata_keys=["user_id"],
            )
        )
        return f"저장함: {fact}"

    def recall(query: str) -> str:
        results = retriever.retrieve(query)
        return "\n".join(r.node.get_content() for r in results) if results else "기억 없음"

    return [
        FunctionTool.from_defaults(fn=remember, name="remember", description=REMEMBER_DESC),
        FunctionTool.from_defaults(fn=recall, name="recall", description=RECALL_DESC),
    ]


# ---------------------------------------------------------------- 2) 한 턴 실행
async def run_turn(agent: FunctionAgent, memory: Memory, session_id: str, user_msg: str) -> str:
    """한 발화를 에이전트로 돌린다. memory는 세션의 단기 메모리라 같은 세션이면 이전 대화가 함께 들어간다."""
    print("\n" + "=" * 80)
    print(f"[세션 {session_id}] 사용자: {user_msg}")
    print("=" * 80)
    handler = agent.run(user_msg=user_msg, memory=memory)
    async for ev in handler.stream_events():
        if isinstance(ev, ToolCallResult):
            print(f"[도구 결과] {ev.tool_name} → {str(ev.tool_output.content)[:100]!r}")
        elif isinstance(ev, ToolCall):
            print(f"[도구 호출] {ev.tool_name}({ev.tool_kwargs})")
    response = await handler
    answer = str(response.response.content)
    print(f"[답] {answer}")
    return answer


async def main() -> None:
    # thinking=False: qwen3의 <think> 출력을 끈다.
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,
        request_timeout=120.0,
    )
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 빈 인덱스로 시작한다. 기본 저장소는 SimpleVectorStore(인메모리, 코사인 유사도).
    long_term = VectorStoreIndex([])
    tools = make_memory_tools(long_term) + [
        FunctionTool.from_defaults(fn=lookup_org, name="lookup_org", description=TOOL_DESCRIPTIONS["lookup_org"]),
    ]
    agent = FunctionAgent(tools=tools, llm=Settings.llm, system_prompt=MEMORY_SYSTEM_PROMPT)

    # 세션마다 Memory 하나. 같은 세션의 다음 발화에는 같은 객체를 다시 넘겨 대화를 잇는다.
    memories: dict[str, Memory] = {}
    results = []
    for session_id, user_msg in MEM_SCRIPT:
        if session_id not in memories:
            memories[session_id] = Memory.from_defaults(session_id=session_id, token_limit=TOKEN_LIMIT)
        answer = await run_turn(agent, memories[session_id], session_id, user_msg)
        results.append((session_id, user_msg, answer))

    print("\n=== 발화별 최종 답 ===")
    for session_id, user_msg, answer in results:
        print(f"[{session_id}] Q: {user_msg}\n  A: {answer}")

    print("\n=== (1) 세션별 단기 메모리 메시지 수 ===")
    for session_id, memory in memories.items():
        # aget_all(status=None): token_limit으로 밀려난(archived) 메시지까지 모두 센다.
        # 실행 중인 이벤트 루프 안이라 동기 get_all(내부에서 asyncio_run) 대신 비동기 버전을 쓴다.
        messages = await memory.aget_all(status=None)
        print(f"{session_id}: {len(messages)}개")

    print("\n=== (2) 장기 저장소에 저장된 사실 전체 ===")
    # SimpleVectorStore는 본문을 저장하지 않으므로 본문은 index의 docstore에 있다.
    facts = [n for n in long_term.docstore.docs.values() if n.metadata.get("user_id") == USER_ID]
    for node in facts:
        print(f"- {node.get_content()}")
    if not facts:
        print("(없음)")


if __name__ == "__main__":
    asyncio.run(main())
