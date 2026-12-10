"""
[06_agent/07_multi_agent] 멀티 에이전트: 핸드오프(handoff) — LlamaIndex

학습 목표
- 전문 에이전트 여럿을 AgentWorkflow로 묶고, "지금 일하는 에이전트가 직접 다른 에이전트에게 제어를 넘기는"
  핸드오프 패턴을 본다.
- LangChain 구현(감독자 패턴)과 비교한다. 감독자는 중앙 LLM이 매번 다음 작업자를 고르고 결과를 모아 답한다.
  핸드오프에는 중앙 조정자가 없다. triage가 처음 받지만, 이후 누가 일할지는 현재 에이전트의 도구 호출이 정한다.

핵심 개념
- FunctionAgent: 네이티브 도구 호출(tool_calls)을 쓰는 워크플로 에이전트. name·description이 핸드오프 대상 목록에 쓰인다.
- AgentWorkflow: 여러 에이전트가 메모리(대화 기록) 하나를 함께 쓰는 워크플로. 에이전트마다 `handoff` 도구를
  자동으로 붙인다(can_handoff_to에 적힌 에이전트만 대상). handoff(to_agent, reason)가 호출되면
  다음 차례부터 그 에이전트의 system_prompt·도구로 LLM을 부른다.
- 종료 조건: 현재 에이전트가 도구를 부르지 않고 글로 답하면 그 답이 곧 최종 답이다.
  즉 작업자가 triage에게 돌려주지 않고 바로 답해도 워크플로는 끝난다(감독자 패턴과 가장 다른 점).
- 이벤트: AgentInput(이번 LLM 호출의 담당 에이전트), AgentOutput(LLM 응답 1회), ToolCall/ToolCallResult(도구 호출·결과).

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 06_agent/07_multi_agent/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.agent.workflow import (
    AgentInput,
    AgentOutput,
    AgentWorkflow,
    FunctionAgent,
    ToolCall,
    ToolCallResult,
)
from llama_index.core.schema import TextNode
from llama_index.core.tools import FunctionTool
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# 도구 원본 함수는 06_agent 공통 shared 하나에 있다(파일 위치 기준으로 경로를 넣는다).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, calculate, lookup_org  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
TOP_K = 3

# AgentWorkflow의 max_iterations는 "LLM 응답(AgentOutput) 수"를 세고, 횟수 >= max_iterations가 되면 멈춘다
# (0.14.26 parse_agent_output). 에이전트가 바뀌어도 횟수는 초기화되지 않는다(질문 하나 전체에 걸친 한도).
# LangChain 감독자의 MAX_HANDOFFS=4(작업자 호출 4회)와 단위가 달라 직접 대응되지 않는다.
# 작업자 왕복 1회 ≈ LLM 3~4회(넘김 1 + 도구 호출 1 + 답/되넘김 1~2) → 12회 ≈ 왕복 2~3회 + triage 최종 답.
# LangChain MAX_HANDOFFS=4(작업자 4회)보다 작업자 호출 여유가 적다.
# parse_agent_output이 tool_calls를 보기 전에 한도를 먼저 검사하므로, 12번째 응답은 최종 답이어도 버려지고
# early stopping 응답(LLM 1회 더)으로 바뀐다 → 최대 LLM 호출 13회.
MAX_ITERATIONS = 12

# ---------------------------------------------------------------- 명세 상수(LangChain 구현과 글자 그대로)
ORG_AGENT_DESC = "회사 조직(사람, 팀, 본부, 프로젝트)과 계산을 담당한다."
DOCS_AGENT_DESC = "사내 보안·재택근무·온보딩 문서를 검색해 규정을 답한다."
TRIAGE_DESC = "질문을 보고 알맞은 담당 에이전트에게 넘기고, 받은 결과로 최종 답을 한다."

SEARCH_DOCS_DESC = "사내 보안·재택근무·온보딩 문서에서 query와 관련된 내용을 찾는다."

ORG_PROMPT = "너는 조직 정보 담당이다. lookup_org와 calculate로 확인한 사실만 한국어로 짧게 답하라."
DOCS_PROMPT = "너는 사내 규정 담당이다. search_docs로 찾은 내용만 근거로 한국어로 짧게 답하고 근거 청크 id를 [id]로 적어라."
TRIAGE_PROMPT = "너는 안내 담당이다. 조직·계산 질문은 org_agent에게, 사내 규정 질문은 docs_agent에게 넘겨라. 두 가지가 섞이면 하나씩 차례로 넘기고, 모든 답이 모이면 한국어로 최종 답을 하라."

MA_QUESTIONS = [
    "보안팀장은 누구이고, 보안 사고는 발견 후 몇 시간 안에 신고해야 해?",
    "재택근무는 일주일에 몇 번까지 할 수 있어?",
]


# ---------------------------------------------------------------- 1) 문서 청크(04_rag 공통 규칙)
def split_file(path: Path) -> list[TextNode]:
    """명세의 청크 규칙으로 직접 분할한다(LangChain 구현과 글자 단위로 같은 청크).

    라이브러리 분할기를 쓰지 않는 이유: 청크가 달라지면 멀티 에이전트 차이가 아니라 청킹 차이를 비교하게 된다.
    """
    nodes: list[TextNode] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        first, _, rest = para.partition("\n")
        if first.startswith("#"):
            section = first.lstrip("#").strip()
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
                # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다. 본문만 임베딩하도록 모든 키를 뺀다.
                excluded_embed_metadata_keys=list(metadata),
                excluded_llm_metadata_keys=list(metadata),
            )
        )
    return nodes


# ---------------------------------------------------------------- 2) 도구
def make_tools() -> tuple[list[FunctionTool], list[FunctionTool]]:
    """org_agent용 도구(lookup_org, calculate)와 docs_agent용 도구(search_docs)를 만든다."""
    org_tools = [
        # 인자 이름(keyword, expression)은 shared 원본 함수 그대로 스키마가 된다.
        FunctionTool.from_defaults(fn=lookup_org, name="lookup_org", description=TOOL_DESCRIPTIONS["lookup_org"]),
        FunctionTool.from_defaults(fn=calculate, name="calculate", description=TOOL_DESCRIPTIONS["calculate"]),
    ]

    nodes = [n for f in MAIN_CORPUS for n in split_file(f)]
    print(f"[인덱스] MAIN_CORPUS 청크 {len(nodes)}개")
    # VectorStoreIndex 기본 저장소는 SimpleVectorStore(인메모리), 점수는 코사인 유사도다.
    retriever = VectorStoreIndex(nodes).as_retriever(similarity_top_k=TOP_K)

    def search_docs(query: str) -> str:
        """query와 가까운 청크 top 3을 "[id] text" 줄로 이어 돌려준다."""
        results = retriever.retrieve(query)
        return "\n".join(f"[{r.node.node_id}] {r.node.get_content()}" for r in results)

    docs_tools = [FunctionTool.from_defaults(fn=search_docs, name="search_docs", description=SEARCH_DOCS_DESC)]
    return org_tools, docs_tools


# ---------------------------------------------------------------- 3) 에이전트 묶기
def build_workflow(llm: Ollama) -> AgentWorkflow:
    """triage(도구 없음) → org_agent / docs_agent로 핸드오프하는 AgentWorkflow를 만든다."""
    org_tools, docs_tools = make_tools()
    triage = FunctionAgent(
        name="triage",
        description=TRIAGE_DESC,
        system_prompt=TRIAGE_PROMPT,
        tools=[],  # 자기 도구는 없다. AgentWorkflow가 handoff 도구만 붙여 준다.
        can_handoff_to=["org_agent", "docs_agent"],
        llm=llm,
    )
    org_agent = FunctionAgent(
        name="org_agent",
        description=ORG_AGENT_DESC,
        system_prompt=ORG_PROMPT,
        tools=org_tools,
        can_handoff_to=["docs_agent", "triage"],
        llm=llm,
    )
    docs_agent = FunctionAgent(
        name="docs_agent",
        description=DOCS_AGENT_DESC,
        system_prompt=DOCS_PROMPT,
        tools=docs_tools,
        can_handoff_to=["org_agent", "triage"],
        llm=llm,
    )
    return AgentWorkflow(
        agents=[triage, org_agent, docs_agent],
        root_agent="triage",
        # AgentWorkflow 기본값도 None이지만(상위 Workflow 기본 45초를 덮어씀) 로컬 모델은 오래 걸리니 명시한다.
        # LLM 호출마다 request_timeout=120초는 따로 걸려 있다.
        timeout=None,
        # 한도에 닿으면 오류 대신 현재 에이전트가 지금까지의 기록으로 답을 한 번 더 만든다.
        # LangChain 감독자가 MAX_HANDOFFS에 닿으면 final 노드로 가서 답을 만드는 것과 같은 역할이다.
        early_stopping_method="generate",
    )


# ---------------------------------------------------------------- 4) 실행·이벤트 출력
async def ask(workflow: AgentWorkflow, question: str) -> dict:
    """질문 하나를 돌리며 에이전트 전환·도구 호출을 print하고, 요약(전환 순서, 답, LLM 호출 수)을 돌려준다."""
    print("\n" + "=" * 80)
    print(f"질문: {question}")
    print("=" * 80)

    agent_order: list[str] = []  # 에이전트가 바뀐 순서(같은 에이전트 연속 호출은 한 번만)
    llm_calls = 0
    # run()마다 새 Context(메모리·상태)가 만들어진다 → 질문끼리 대화가 섞이지 않는다.
    handler = workflow.run(user_msg=question, max_iterations=MAX_ITERATIONS)
    try:
        async for ev in handler.stream_events():
            if isinstance(ev, AgentInput):
                # AgentInput = 이번 LLM 호출의 담당 에이전트. 바뀔 때만 출력한다.
                if not agent_order or agent_order[-1] != ev.current_agent_name:
                    agent_order.append(ev.current_agent_name)
                    print(f"[현재 에이전트] {ev.current_agent_name}")
            elif isinstance(ev, AgentOutput):
                # take_step 한 번(LLM 응답 한 번)마다 AgentOutput이 하나 나온다. early stopping 응답도 포함.
                llm_calls += 1
            elif isinstance(ev, ToolCallResult):
                print(f"  [도구 결과] {ev.tool_name} → {str(ev.tool_output.content)[:100]!r}")
            elif isinstance(ev, ToolCall):
                # handoff도 평범한 도구 호출(ToolCall)로 나온다. 이름으로 구분한다.
                if ev.tool_name == "handoff":
                    print(f"  [핸드오프] {agent_order[-1]} → {ev.tool_kwargs.get('to_agent')} "
                          f"(이유: {ev.tool_kwargs.get('reason')})")
                else:
                    print(f"  [도구 호출] {agent_order[-1]}: {ev.tool_name}({ev.tool_kwargs})")
        response = await handler
        answer = str(response.response.content)
        answered_by = response.current_agent_name
    except Exception as e:  # noqa: BLE001
        answer, answered_by = f"(워크플로 중단: {type(e).__name__}: {e})", "-"

    print("-" * 80)
    print(f"[최종 답변 — {answered_by}] {answer}")
    return {"question": question, "order": agent_order, "answer": answer, "by": answered_by, "llm_calls": llm_calls}


async def main() -> None:
    # thinking=False: qwen3의 <think> 출력을 끈다. Ollama는 is_function_calling_model=True라 네이티브 tool_calls를 쓴다.
    llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, thinking=False, request_timeout=120.0)
    Settings.llm = llm
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    workflow = build_workflow(llm)
    summaries = [await ask(workflow, q) for q in MA_QUESTIONS]

    print("\n=== 질문별 요약 ===")
    for s in summaries:
        print(f"Q: {s['question']}")
        print(f"  에이전트 전환: {' → '.join(s['order'])}")
        print(f"  LLM 호출 수: {s['llm_calls']}")
        print(f"  최종 답({s['by']}): {s['answer']}\n")


if __name__ == "__main__":
    asyncio.run(main())
