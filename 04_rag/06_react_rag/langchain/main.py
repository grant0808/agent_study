"""
[주제] ReAct RAG — LangChain

학습 목표
- ReAct(Thought → Action → Observation 반복) 루프에서 LLM이 검색 도구를 언제·무엇으로 부르는지 텍스트로 본다.
- 검색 도구를 문서 묶음별로 둘(search_security, search_hr)로 나눠, 어느 문서를 검색할지 LLM이 고르게 한다.
- 텍스트 기반 ReAct는 LLM이 정해진 형식("Action:", "Action Input:")을 어기면 파싱 오류가 난다는 위험을 본다.

핵심 개념
- ReAct 프롬프트: 도구 호출 API(function calling)를 쓰지 않고, 프롬프트에 적은 텍스트 형식만으로 도구를 고르게 한다.
  LLM 출력 문자열을 파서가 읽어 "어떤 도구를 어떤 입력으로 부를지"를 알아낸다.
- create_react_agent: 프롬프트 + LLM + ReAct 출력 파서를 묶은 Runnable(LangChain의 실행 단위)을 만든다.
- AgentExecutor: 그 Runnable을 돌리며 도구를 실제로 실행하고, Observation을 scratchpad에 붙여 다시 LLM에 넘기는 루프.
  v1에서는 langchain_classic으로 옮겨졌다(새 코드는 create_agent를 권하지만, 여기서는 텍스트 ReAct를 보려고 일부러 쓴다).

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/06_react_rag/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

SECURITY_FILES = [Path("data/chunking/it_security_handbook.md")]
HR_FILES = [Path("data/parsing/remote_work_policy.txt"), Path("data/parsing/onboarding_guide.md")]
TOP_K = 3
MAX_ITERATIONS = 6

QUESTIONS = [
    "SMS 인증을 써도 되나요?",
    "입사 첫날 받는 노트북에서 직원이 끄면 안 되는 보안 설정은 무엇이고, 노트북은 어디서 받나요?",
]

# 표준 ReAct 형식(hub의 hwchase17/react와 같은 구조)을 코드에 직접 쓴다.
# {tools}·{tool_names}·{input}·{agent_scratchpad}는 create_react_agent가 요구하는 변수다.
# 형식 키워드(Thought/Action/Action Input/Observation/Final Answer)는 파서가 읽으므로 영어 그대로 둔다.
# 지시문은 LlamaIndex 구현의 INSTRUCTIONS와 글자 그대로 같게 둔다(중괄호 없음 → 템플릿 변수 아님).
INSTRUCTIONS = (
    "너는 사내 문서 도우미다. 반드시 도구로 문서를 검색한 뒤, 검색 결과만 근거로 한국어로 답하라. "
    "질문이 여러 문서에 걸치면 필요한 도구를 각각 부른다. "
    "최종 답변에는 근거로 쓴 청크 id를 [it_security_handbook-03]처럼 대괄호로 적어라. "
    "검색 결과에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
)
REACT_PROMPT = INSTRUCTIONS + """

사용할 수 있는 도구:

{tools}

반드시 다음 형식을 지켜라:

Question: 답해야 할 질문
Thought: 무엇을 해야 할지 생각한다
Action: 실행할 도구 이름. [{tool_names}] 중 하나
Action Input: 도구에 넣을 입력
Observation: 도구 실행 결과
... (Thought/Action/Action Input/Observation은 여러 번 반복할 수 있다)
Thought: 이제 최종 답을 안다
Final Answer: 질문에 대한 최종 답변(근거 청크 id 포함)

시작!

Question: {input}
Thought:{agent_scratchpad}"""


def load_chunks(path: Path) -> list[Document]:
    """명세의 청크 규칙대로 직접 분할한다(두 구현이 글자 단위로 같은 청크를 만들기 위해 라이브러리 분할기를 쓰지 않음)."""
    chunks: list[Document] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            section = lines[0].lstrip("# ")
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        if len(para) < 20:
            continue
        cid = f"{path.stem}-{len(chunks):02d}"
        chunks.append(Document(page_content=para, metadata={"id": cid, "source": path.name, "section": section}))
    return chunks


def make_search_tool(name: str, description: str, files: list[Path], embeddings: OllamaEmbeddings) -> Tool:
    """파일 묶음 하나를 담은 벡터 저장소 → 검색 도구 하나. 저장소를 나눠야 LLM이 '어느 문서를 볼지' 고르는 의미가 생긴다."""
    docs = [d for f in files for d in load_chunks(f)]
    # InMemoryVectorStore는 Document 본문(page_content)만 임베딩한다. 점수는 코사인 유사도.
    store = InMemoryVectorStore.from_documents(docs, embeddings)
    print(f"[인덱스] {name}: 청크 {len(docs)}개")

    def search(query: str) -> str:
        # ReAct 파서가 Action Input 뒤의 따옴표·공백을 그대로 넘기는 경우가 있어 정리한다.
        query = query.strip().strip('"').strip()
        print(f"\n  [도구 호출] {name}(query={query!r})")
        hits = store.similarity_search_with_score(query, k=TOP_K)
        for doc, score in hits:
            text = doc.page_content.replace("\n", " ")
            print(f"    - {doc.metadata['id']}  cosine={score:.4f}  {text[:60]}")
        # Observation으로 LLM에 돌아갈 문자열: "[id] text" 줄을 잇는다.
        return "\n".join(f"[{doc.metadata['id']}] {doc.page_content}" for doc, _ in hits)

    # Tool(name, func, description): description이 {tools} 자리에 그대로 들어가 LLM의 도구 선택 근거가 된다.
    return Tool(name=name, func=search, description=description)


def main() -> None:
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    tools = [
        make_search_tool(
            "search_security",
            "정보보안 핸드북(비밀번호, MFA, 노트북·휴대폰, 데이터 등급, 보안 사고, VPN)을 검색한다. 입력은 검색할 한국어 문장.",
            SECURITY_FILES,
            embeddings,
        ),
        make_search_tool(
            "search_hr",
            "인사 문서(재택근무 지침, 신규 입사자 온보딩)를 검색한다. 입력은 검색할 한국어 문장.",
            HR_FILES,
            embeddings,
        ),
    ]
    all_ids = [d.metadata["id"] for f in SECURITY_FILES + HR_FILES for d in load_chunks(f)]

    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    # create_react_agent는 기본으로 stop=["\nObservation"]을 걸어, LLM이 Observation을 지어내지 못하게 한다.
    agent = create_react_agent(llm, tools, PromptTemplate.from_template(REACT_PROMPT))
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=MAX_ITERATIONS,
        # True면 형식 오류(Action 누락 등)를 예외로 끝내지 않고 오류 문구를 Observation으로 돌려줘 LLM이 다시 쓰게 한다.
        handle_parsing_errors=True,
        verbose=True,  # Thought/Action/Observation 텍스트를 콘솔에 그대로 보여 준다.
        return_intermediate_steps=True,
    )

    for i, question in enumerate(QUESTIONS, 1):
        print(f"\n{'=' * 80}\n[질문 {i}] {question}\n{'=' * 80}")
        result = executor.invoke({"input": question})

        print("\n[도구 호출 순서]")
        for action, _ in result["intermediate_steps"]:
            # 파싱 오류가 나면 tool 이름이 "_Exception"으로 기록된다 → 텍스트 ReAct의 형식 오류 위험이 여기서 보인다.
            print(f"  - {action.tool}: {str(action.tool_input).strip()!r}")
        answer = result["output"]
        cited = [cid for cid in all_ids if cid in answer]
        print(f"\n[답변] {answer}")
        print(f"[근거 청크 id] {cited}")


if __name__ == "__main__":
    main()
