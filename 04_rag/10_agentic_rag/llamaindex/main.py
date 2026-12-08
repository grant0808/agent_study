"""
[04_rag/10_agentic_rag] Agentic RAG (네이티브 도구 호출) — LlamaIndex

학습 목표
- 도구 호출(function calling) API를 쓰는 에이전트가 여러 출처의 도구를 골라 여러 번 부르며 답을 모으는 모습을 본다.
- 06_react_rag(텍스트 ReAct)와 달리 LLM이 글로 "Action:"을 쓰지 않는다. Ollama 채팅 API의 tools 필드로
  도구 스키마를 넘기고, 모델이 구조화된 tool_calls(이름·JSON 인자)를 돌려준다. 파싱 오류 위험이 줄어든다.
- 문서 검색(벡터)과 성격이 다른 도구(조직 정보 문자열 검색)를 섞어, 질문 하나를 여러 도구로 나눠 푸는 흐름을 본다.

핵심 개념
- FunctionAgent: LLM의 네이티브 도구 호출을 쓰는 워크플로 에이전트. "LLM 호출 → tool_calls 실행 → 결과를
  메모리에 넣고 다시 LLM 호출"을 도구 호출이 없을 때까지 반복한다. LangChain create_agent(LangGraph)에 해당.
- FunctionTool: 파이썬 함수를 도구로 감싼다. 함수 시그니처로 인자 JSON 스키마를 만들고, 이름·설명과 함께 LLM에 넘긴다.
- 이벤트 스트림: handler.stream_events()로 ToolCall(호출 이름·인자), ToolCallResult(도구 결과)를 받아 루프를 본다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/10_agentic_rag/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent, ToolCall, ToolCallResult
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
ORG_FILE = Path("data/graph/company_org.txt")
TOP_K = 3

# LangChain recursion_limit=12는 LangGraph 노드 실행 수(model, tools, model, tools, ...)를 센다.
# model 노드는 1·3·5·7·9·11번째 → LLM 호출 최대 6번.
# LlamaIndex max_iterations는 LLM 응답(AgentOutput) 수를 세고, "횟수 >= max_iterations"이면 그 응답을
# 처리하기 전에 오류를 낸다(0.14.26 base_agent.parse_agent_output). 그래서 7로 두어야 LLM 호출 6번까지 허용된다.
MAX_ITERATIONS = 7

# 도구 이름·설명은 LangChain 구현과 글자 단위로 같다(명세).
SECURITY_TOOL_NAME = "search_security"
SECURITY_TOOL_DESC = "정보보안 핸드북을 검색한다. 입력은 검색할 한국어 문장."
HR_TOOL_NAME = "search_hr"
HR_TOOL_DESC = "재택근무 지침과 신규 입사자 온보딩 문서를 검색한다. 입력은 검색할 한국어 문장."
ORG_TOOL_NAME = "lookup_org"
ORG_TOOL_DESC = (
    "회사 조직 정보(사람, 팀, 직책, 담당 업무)에서 이름이나 팀 이름이 들어간 문장을 찾는다. "
    "입력은 사람 이름 또는 팀 이름 하나."
)

SYSTEM_PROMPT = "너는 한빛클라우드 사내 도우미다. 필요한 정보를 도구로 찾아서 한국어로 답하라. 여러 도구를 여러 번 불러도 된다. 도구 결과에 없는 내용은 지어내지 말고, 답변 끝에 근거로 쓴 청크 id나 조직 정보 문장을 적어라."

QUESTIONS = [
    "정보보안 핸드북을 쓴 사람은 누구이고, 그 사람의 팀은 보안 사고 신고를 받으면 몇 분 안에 대응을 시작하나요?",
    "코드 저장소 계정은 어느 팀이 발급하고, 그 팀의 팀장은 누구인가요?",
    "사내 포털에 로그인할 때 문자 인증을 쓸 수 있나요?",
]

ALL_FILES = SECURITY_FILES + HR_FILES


# ---------------------------------------------------------------- 1) 청크
def split_file(path: Path) -> list[TextNode]:
    """명세의 청크 규칙으로 직접 분할한다(LangChain 구현과 글자 단위로 같은 청크).

    라이브러리 분할기를 쓰지 않는 이유: 청크가 달라지면 에이전트 차이가 아니라 청킹 차이를 비교하게 된다.
    """
    nodes: list[TextNode] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        first, _, rest = para.partition("\n")
        if first.startswith("#"):
            section = first.lstrip("#").strip()  # "## 1. 비밀번호 정책" → "1. 비밀번호 정책"
            para = rest.strip()
            if not para:  # 제목만 있는 문단은 청크가 아니다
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


# ---------------------------------------------------------------- 2) 도구
def make_search_tool(name: str, description: str, files: list[Path]) -> FunctionTool:
    """파일 묶음 하나로 인메모리 VectorStoreIndex를 만들고, 그 검색을 FunctionTool로 감싼다.

    출처별로 도구를 나누면 "어느 저장소를 검색할지"를 LLM이 도구 선택으로 정한다.
    """
    nodes = [n for f in files for n in split_file(f)]
    print(f"[인덱스] {name}: 청크 {len(nodes)}개 ({', '.join(f.name for f in files)})")
    # VectorStoreIndex 기본 저장소는 SimpleVectorStore(인메모리), 점수는 코사인 유사도다.
    retriever = VectorStoreIndex(nodes).as_retriever(similarity_top_k=TOP_K)

    def search(query: str) -> str:
        """검색할 한국어 문장을 받아 상위 청크를 "[id] text" 줄로 돌려준다."""
        results = retriever.retrieve(query)
        print(f"  [검색:{name}] 질의 = {query!r}")
        for r in results:
            preview = r.node.get_content().replace("\n", " ")[:60]
            print(f"    - {r.node.node_id}  score={r.score:.4f} (cosine)  {preview}")
        return "\n".join(f"[{r.node.node_id}] {r.node.get_content()}" for r in results)

    # description을 직접 주면 그 문장이 그대로 도구 설명이 된다. 인자 스키마(query: str)는
    # 함수 시그니처에서 만들어져 Ollama tools 필드의 parameters로 따로 들어간다.
    return FunctionTool.from_defaults(fn=search, name=name, description=description)


def lookup_org(keyword: str) -> str:
    """조직 정보 파일을 줄 단위로 읽어 입력 문자열이 들어간 줄을 모두 돌려준다(임베딩 없는 문자열 검색).

    LlamaIndex에 "부분 문자열 일치 줄 찾기" 기본 기능은 없어 직접 썼다. 벡터 검색과 성격이 다른 도구를
    섞어도 에이전트 입장에서는 똑같이 "이름·설명·인자 스키마를 가진 함수"일 뿐이라는 점이 학습 포인트다.
    """
    keyword = keyword.strip()
    lines = [line for line in ORG_FILE.read_text(encoding="utf-8").splitlines() if keyword and keyword in line]
    print(f"  [조직 검색] 입력 = {keyword!r} → {len(lines)}줄")
    return "\n".join(lines) if lines else "결과 없음"


# ---------------------------------------------------------------- 3) 에이전트 실행
def find_ids(text: str, known_ids: list[str]) -> list[str]:
    """글자 안에 들어 있는 알려진 청크 id를 찾는다. LangChain 구현과 같은 규칙(정규식 대신 id 목록 대조)."""
    return [cid for cid in known_ids if cid in text]


async def ask(agent: FunctionAgent, question: str, known_ids: list[str]) -> tuple[str, list[str]]:
    """질문 하나를 에이전트 루프로 돌리며 도구 호출·결과 이벤트를 출력한다."""
    print("\n" + "=" * 80)
    print(f"질문: {question}")
    print("=" * 80)

    tool_chunk_ids: list[str] = []
    # run()은 매번 새 Context(메모리)를 만든다 → 질문끼리 대화 기록이 섞이지 않는다.
    handler = agent.run(user_msg=question, max_iterations=MAX_ITERATIONS)
    try:
        async for ev in handler.stream_events():
            if isinstance(ev, ToolCallResult):
                text = str(ev.tool_output.content)
                tool_chunk_ids += find_ids(text, known_ids)
                print(f"[도구 결과] {ev.tool_name} → {text[:80]!r}")
            elif isinstance(ev, ToolCall):
                print(f"[도구 호출] {ev.tool_name}({ev.tool_kwargs})")
        response = await handler
        answer = str(response.response.content)
    except Exception as e:  # noqa: BLE001
        # 반복 한도 초과(WorkflowRuntimeError) 등. LangChain의 GraphRecursionError에 해당.
        answer = f"(에이전트 중단: {type(e).__name__}: {e})"

    print("-" * 80)
    print(f"[최종 답변] {answer}")
    return answer, sorted(set(tool_chunk_ids))


async def main() -> None:
    # thinking=False: qwen3의 <think> 추론 출력을 끈다. Ollama 클래스는 is_function_calling_model=True라
    # FunctionAgent가 프롬프트 흉내가 아닌 네이티브 tool_calls를 쓴다.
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
        FunctionTool.from_defaults(fn=lookup_org, name=ORG_TOOL_NAME, description=ORG_TOOL_DESC),
    ]

    # 06_react_rag의 ReActAgent와 달리 FunctionAgent는 system_prompt를 system 메시지로 그대로 넣는다.
    agent = FunctionAgent(tools=tools, llm=Settings.llm, system_prompt=SYSTEM_PROMPT)

    # 근거 id 대조용 전체 청크 id 목록(도구 안의 인덱스와 같은 규칙으로 만든다).
    known_ids = [n.id_ for f in ALL_FILES for n in split_file(f)]

    results = []
    for question in QUESTIONS:
        answer, tool_ids = await ask(agent, question, known_ids)
        results.append((question, answer, tool_ids))

    print("\n=== 질문별 답변과 근거 ===")
    for question, answer, tool_ids in results:
        cited = find_ids(answer, known_ids)
        print(f"Q: {question}\nA: {answer}")
        print(f"답변에 적힌 청크 id: {cited or '없음'} | 도구가 돌려준 청크 id: {tool_ids or '없음'}\n")


if __name__ == "__main__":
    asyncio.run(main())
