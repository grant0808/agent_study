"""
[04_rag/06_react_rag] ReAct RAG — LlamaIndex

학습 목표
- ReAct(Thought → Action → Observation 반복) 루프에서 LLM이 검색 도구를 언제·무엇으로 부르는지 텍스트로 본다.
- 검색 도구를 둘(정보보안 / 인사)로 나눠 어느 문서를 검색할지 LLM이 고르게 한다.
- 텍스트 기반 ReAct는 LLM이 정해진 형식(Thought/Action/Action Input)을 어기면 파싱 오류가 난다는 위험을 본다.

핵심 개념
- ReActAgent: 도구 호출 API(function calling)를 쓰지 않고, 프롬프트에 형식을 적어 LLM이 글로
  "Action: search_security / Action Input: {...}"를 쓰게 한 뒤 그 글을 파싱해 도구를 부른다.
- FunctionTool: 파이썬 함수를 에이전트 도구로 감싼다. 이름·설명이 LLM이 도구를 고르는 유일한 단서다.
- 이벤트 스트림: AgentStream(LLM 토큰), ToolCall(도구 호출), ToolCallResult(관찰 결과)를 받아 루프를 눈으로 본다.

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/06_react_rag/llamaindex/main.py   (실행 미검증)
대응 구현: ../langchain/main.py
"""
import asyncio
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.agent.react.formatter import ReActChatFormatter
from llama_index.core.agent.workflow import AgentStream, ReActAgent, ToolCall, ToolCallResult
from llama_index.core.schema import TextNode
from llama_index.core.tools import FunctionTool
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

SECURITY_FILES = [Path("data/chunking/it_security_handbook.md")]
HR_FILES = [Path("data/parsing/remote_work_policy.txt"), Path("data/parsing/onboarding_guide.md")]
TOP_K = 3
MAX_ITERATIONS = 6  # LangChain AgentExecutor(max_iterations=6)과 맞춘다.

# 도구 이름·설명은 LangChain 구현과 글자 단위로 같다(명세).
SECURITY_TOOL_NAME = "search_security"
SECURITY_TOOL_DESC = "정보보안 핸드북(비밀번호, MFA, 노트북·휴대폰, 데이터 등급, 보안 사고, VPN)을 검색한다. 입력은 검색할 한국어 문장."
HR_TOOL_NAME = "search_hr"
HR_TOOL_DESC = "인사 문서(재택근무 지침, 신규 입사자 온보딩)를 검색한다. 입력은 검색할 한국어 문장."

# 에이전트 지시문. 최종 답변에 근거 청크 id를 넣으라고 적는다(명세).
INSTRUCTIONS = (
    "너는 사내 문서 도우미다. 반드시 도구로 문서를 검색한 뒤, 검색 결과만 근거로 한국어로 답하라. "
    "질문이 여러 문서에 걸치면 필요한 도구를 각각 부른다. "
    "최종 답변에는 근거로 쓴 청크 id를 [it_security_handbook-03]처럼 대괄호로 적어라. "
    "검색 결과에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
)

QUESTIONS = [
    "SMS 인증을 써도 되나요?",
    "입사 첫날 받는 노트북에서 직원이 끄면 안 되는 보안 설정은 무엇이고, 노트북은 어디서 받나요?",
]

CHUNK_ID_PATTERN = re.compile(r"\[([A-Za-z0-9_]+-\d{2})\]")


def split_file(path: Path) -> list[TextNode]:
    """명세의 청크 규칙으로 직접 분할한다(LangChain 구현과 글자 단위로 같은 청크).

    라이브러리 분할기(SentenceSplitter 등)를 쓰지 않는 이유: 두 구현의 청크가 달라지면
    ReAct 패턴 차이가 아니라 청킹 차이를 비교하게 되기 때문이다.
    """
    nodes: list[TextNode] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            section = lines[0].lstrip("# ").strip()
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        if len(para) < 20:
            continue
        chunk_id = f"{path.stem}-{len(nodes):02d}"
        metadata = {"id": chunk_id, "source": path.name, "section": section}
        nodes.append(
            TextNode(
                id_=chunk_id,
                text=para,
                metadata=metadata,
                # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다.
                # LangChain과 같은 점수를 얻으려고 본문만 임베딩하도록 모든 키를 뺀다.
                excluded_embed_metadata_keys=list(metadata),
                excluded_llm_metadata_keys=list(metadata),
            )
        )
    return nodes


def make_search_tool(name: str, description: str, files: list[Path]) -> FunctionTool:
    """파일 묶음 하나로 인메모리 VectorStoreIndex를 만들고, 그 검색을 FunctionTool로 감싼다.

    도구를 문서 묶음별로 나누면 "어느 저장소를 검색할지"를 LLM이 도구 선택으로 결정한다.
    """
    nodes = [n for f in files for n in split_file(f)]
    print(f"[인덱스] {name}: 청크 {len(nodes)}개 ({', '.join(f.name for f in files)})")
    # VectorStoreIndex 기본 저장소는 SimpleVectorStore(인메모리), 점수는 코사인 유사도다.
    retriever = VectorStoreIndex(nodes).as_retriever(similarity_top_k=TOP_K)

    def search(query: str) -> str:
        """검색할 한국어 문장을 받아 상위 청크를 "[id] text" 줄로 돌려준다."""
        results = retriever.retrieve(query)
        print(f"\n  [검색:{name}] 질의 = {query!r}")
        for r in results:
            preview = r.node.get_content().replace("\n", " ")[:60]
            print(f"    - {r.node.node_id}  score={r.score:.4f} (cosine)  {preview}")
        return "\n".join(f"[{r.node.node_id}] {r.node.get_content()}" for r in results)

    # description을 직접 주면 LlamaIndex가 함수 시그니처를 덧붙이지 않고 이 문장을 그대로 쓴다.
    # 인자 스키마(query: str)는 프롬프트의 "Tool Args"로 따로 들어간다.
    return FunctionTool.from_defaults(fn=search, name=name, description=description)


async def ask(agent: ReActAgent, question: str) -> None:
    """질문 하나를 ReAct 루프로 돌리며 이벤트를 출력한다."""
    print("\n" + "=" * 80)
    print(f"질문: {question}")
    print("=" * 80)

    tool_chunk_ids: list[str] = []
    handler = agent.run(user_msg=question, max_iterations=MAX_ITERATIONS)
    try:
        async for ev in handler.stream_events():
            if isinstance(ev, AgentStream):
                # LLM이 쓰는 Thought/Action/Action Input/Answer 글을 토큰 단위로 그대로 보여 준다.
                print(ev.delta, end="", flush=True)
            elif isinstance(ev, ToolCall):
                print(f"\n[도구 호출] {ev.tool_name}({ev.tool_kwargs})")
            elif isinstance(ev, ToolCallResult):
                text = str(ev.tool_output.content)
                tool_chunk_ids += CHUNK_ID_PATTERN.findall(text)
                print(f"[관찰] {ev.tool_name} → {len(text)}자 반환")
        response = await handler
        answer = str(response.response.content)
    except Exception as e:  # noqa: BLE001
        # 반복 한도 초과(WorkflowRuntimeError) 등. LangChain의 "Agent stopped due to iteration limit"에 해당.
        answer = f"(에이전트 중단: {type(e).__name__}: {e})"

    cited = CHUNK_ID_PATTERN.findall(answer)
    print("\n" + "-" * 80)
    print(f"[최종 답변] {answer}")
    print(f"[답변에 적힌 근거 id] {sorted(set(cited)) or '없음'}")
    print(f"[도구가 돌려준 청크 id] {sorted(set(tool_chunk_ids)) or '없음'}")


async def main() -> None:
    # thinking=False: qwen3의 <think> 출력이 ReAct 형식 파싱을 깨지 않게 끈다.
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,
        request_timeout=120.0,
    )
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    tools = [
        make_search_tool(SECURITY_TOOL_NAME, SECURITY_TOOL_DESC, SECURITY_FILES),
        make_search_tool(HR_TOOL_NAME, HR_TOOL_DESC, HR_FILES),
    ]

    # 주의(llama-index-core 0.14.26): ReActAgent.take_step은 system 메시지를 떼어 버리고
    # 자체 ReAct 헤더만 쓴다. 그래서 system_prompt 대신 formatter의 context 자리에 지시문을 넣는다.
    agent = ReActAgent(
        tools=tools,
        llm=Settings.llm,
        formatter=ReActChatFormatter.from_defaults(context=INSTRUCTIONS),
        streaming=True,
    )

    for question in QUESTIONS:
        await ask(agent, question)


if __name__ == "__main__":
    asyncio.run(main())
