"""
[주제] Agentic RAG(도구 호출 에이전트) — LangChain

학습 목표
- 모델의 네이티브 도구 호출(function calling) API로, 에이전트가 여러 출처의 검색 도구를 골라
  여러 번 부르며 답을 모으는 구조를 본다.
- 06_react_rag(텍스트 ReAct)와 달리 "Action:" 같은 텍스트 형식을 파싱하지 않는다.
  모델이 AIMessage.tool_calls에 도구 이름과 JSON 인자를 구조화해서 돌려준다.
- 문서 검색(벡터)과 성격이 다른 도구(조직 정보 문자열 검색)를 섞어, 질문 하나에 두 도구가 이어서 쓰이는 것을 본다.

핵심 개념
- @tool: 파이썬 함수를 BaseTool로 바꾼다. 이름·설명·인자 스키마(타입 힌트에서 추론)가 모델에 그대로 전달된다.
- create_agent: langchain 1.x의 에이전트 생성 함수. 내부는 LangGraph 그래프로,
  "model" 노드(LLM 호출) ↔ "tools" 노드(도구 실행)를 tool_calls가 없을 때까지 반복한다.
- stream(stream_mode="updates"): 노드가 끝날 때마다 {노드 이름: 추가된 상태}를 내보낸다.
  여기서 도구 호출(이름·인자)과 도구 결과를 단계별로 꺼내 print한다.
- recursion_limit: LangGraph가 노드를 실행할 수 있는 최대 횟수(초과하면 GraphRecursionError).
  model·tools 노드가 번갈아 돌므로 12면 도구 호출 라운드는 대략 5번까지다.

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/10_agentic_rag/langchain/main.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 실행하지 않음)
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.errors import GraphRecursionError

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

SECURITY_FILES = [Path("data/chunking/it_security_handbook.md")]
HR_FILES = [Path("data/parsing/remote_work_policy.txt"), Path("data/parsing/onboarding_guide.md")]
ORG_FILE = Path("data/graph/company_org.txt")
TOP_K = 3
MIN_CHUNK_CHARS = 20
RECURSION_LIMIT = 12

SYSTEM_PROMPT = (
    "너는 한빛클라우드 사내 도우미다. 필요한 정보를 도구로 찾아서 한국어로 답하라. "
    "여러 도구를 여러 번 불러도 된다. 도구 결과에 없는 내용은 지어내지 말고, "
    "답변 끝에 근거로 쓴 청크 id나 조직 정보 문장을 적어라."
)

QUESTIONS = [
    "정보보안 핸드북을 쓴 사람은 누구이고, 그 사람의 팀은 보안 사고 신고를 받으면 몇 분 안에 대응을 시작하나요?",
    "코드 저장소 계정은 어느 팀이 발급하고, 그 팀의 팀장은 누구인가요?",
    "사내 포털에 로그인할 때 문자 인증을 쓸 수 있나요?",
]


def preview(text: str, n: int = 60) -> str:
    """본문 앞 n자를 한 줄로 보여 준다."""
    return text[:n].replace("\n", "⏎")


def split_file(path: Path) -> list[Document]:
    """명세의 청크 규칙으로 파일 하나를 Document 목록으로 나눈다.

    라이브러리 분할기를 쓰지 않는 이유: LlamaIndex 구현과 글자 단위로 같은 청크를 만들어
    RAG 패턴의 차이만 비교하기 위해서다(01_vector_rag와 같은 규칙).
    """
    docs: list[Document] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            # 제목 줄은 section으로만 쓰고 본문에서 뺀다.
            section = lines[0].lstrip("#").strip()
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        if len(para) < MIN_CHUNK_CHARS:
            continue
        chunk_id = f"{path.stem}-{len(docs):02d}"
        docs.append(Document(page_content=para, metadata={"id": chunk_id, "source": path.name, "section": section}))
    return docs


def build_store(name: str, files: list[Path], embeddings: OllamaEmbeddings) -> InMemoryVectorStore:
    """파일 묶음 하나 → 벡터 저장소 하나. 저장소를 나눠야 '어느 출처를 검색할지' 고르는 일이 에이전트 몫이 된다."""
    docs = [d for f in files for d in split_file(f)]
    store = InMemoryVectorStore(embedding=embeddings)  # page_content만 임베딩, 점수는 코사인 유사도
    store.add_documents(docs, ids=[d.metadata["id"] for d in docs])
    print(f"[인덱스] {name}: 청크 {len(docs)}개")
    return store


def vector_search(tool_name: str, store: InMemoryVectorStore, query: str) -> str:
    """top_k 검색 결과를 print하고, 모델에 돌려줄 "[id] text" 줄 묶음을 만든다."""
    hits = store.similarity_search_with_score(query, k=TOP_K)
    print(f"    [{tool_name} 검색] query={query!r}")
    for doc, score in hits:
        print(f"      - {doc.metadata['id']} | score={score:.4f} (cosine) | {preview(doc.page_content)}")
    return "\n".join(f"[{doc.metadata['id']}] {doc.page_content}" for doc, _ in hits)


def main() -> None:
    print("=== 1) 인덱스 만들기 ===")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    security_store = build_store("search_security", SECURITY_FILES, embeddings)
    hr_store = build_store("search_hr", HR_FILES, embeddings)
    org_lines = [line.strip() for line in ORG_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[조직 정보] {ORG_FILE.name}: {len(org_lines)}줄")
    all_chunk_ids = [d.metadata["id"] for f in SECURITY_FILES + HR_FILES for d in split_file(f)]

    # 2) 도구: 이름과 설명은 LlamaIndex 구현과 글자 그대로 같다. 설명이 곧 모델의 도구 선택 근거다.
    #    저장소를 클로저로 잡아야 하므로 main 안에서 정의한다.
    @tool("search_security", description="정보보안 핸드북을 검색한다. 입력은 검색할 한국어 문장.")
    def search_security(query: str) -> str:
        return vector_search("search_security", security_store, query)

    @tool("search_hr", description="재택근무 지침과 신규 입사자 온보딩 문서를 검색한다. 입력은 검색할 한국어 문장.")
    def search_hr(query: str) -> str:
        return vector_search("search_hr", hr_store, query)

    @tool(
        "lookup_org",
        description="회사 조직 정보(사람, 팀, 직책, 담당 업무)에서 이름이나 팀 이름이 들어간 문장을 찾는다. "
        "입력은 사람 이름 또는 팀 이름 하나.",
    )
    def lookup_org(keyword: str) -> str:
        # 임베딩 없는 단순 부분 문자열 검색: 이름·팀명처럼 정확히 일치해야 하는 조회에는 벡터 검색보다 확실하다.
        found = [line for line in org_lines if keyword.strip() in line]
        return "\n".join(found) if found else "결과 없음"

    tools = [search_security, search_hr, lookup_org]

    # 3) 에이전트: reasoning=False로 qwen3의 thinking 출력을 끈다. 도구 스키마는 bind_tools로 모델에 자동 전달된다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    agent = create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)

    print(f"\n=== 2) 질문별 에이전트 실행(recursion_limit={RECURSION_LIMIT}) ===")
    results = []
    for i, question in enumerate(QUESTIONS, 1):
        print(f"\n{'=' * 80}\n[질문 {i}] {question}\n{'=' * 80}")
        answer, called = "", []
        try:
            for update in agent.stream(
                {"messages": [HumanMessage(question)]},
                config={"recursion_limit": RECURSION_LIMIT},
                stream_mode="updates",
            ):
                # update 예: {"model": {"messages": [AIMessage]}} 또는 {"tools": {"messages": [ToolMessage, ...]}}
                for node, state in update.items():
                    for msg in (state or {}).get("messages", []):
                        if isinstance(msg, AIMessage) and msg.tool_calls:
                            for call in msg.tool_calls:
                                print(f"  [도구 호출] {call['name']}({call['args']})")
                                called.append(call["name"])
                        elif isinstance(msg, AIMessage):
                            answer = msg.content  # tool_calls가 없는 AIMessage = 최종 답변
                        elif isinstance(msg, ToolMessage):
                            print(f"  [도구 결과] {msg.name}: {preview(str(msg.content), 80)}")
        except GraphRecursionError:
            # 도구 호출만 반복하다 한도에 닿은 경우. 텍스트 ReAct의 max_iterations와 같은 안전장치다.
            answer = f"(recursion_limit={RECURSION_LIMIT} 초과로 중단)"
        cited = [cid for cid in all_chunk_ids if cid in answer]
        print(f"\n[답변] {answer}")
        print(f"[근거 청크 id] {cited}")
        results.append((question, answer, called, cited))

    print("\n=== 요약: 질문별 도구 호출·답변·근거 청크 id ===")
    for q, answer, called, cited in results:
        print(f"\nQ: {q}\n도구: {' → '.join(called) or '(없음)'}\nA: {answer}\n근거 청크: {', '.join(cited) or '(없음)'}")


if __name__ == "__main__":
    main()
