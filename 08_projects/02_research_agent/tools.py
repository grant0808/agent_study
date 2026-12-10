"""
[08_projects/02] 리서치 에이전트 — 검색 도구(웹 + 사내 문서)

학습 목표
- 하위 질문 하나에 대해 웹(DuckDuckGo)과 사내 문서(벡터 검색)를 함께 찾는다.
- 웹 검색은 네트워크 상태에 따라 실패할 수 있으므로, 실패를 예외로 터뜨리지 않고
  "웹 검색 실패: {원인}" 문자열로 돌려줘 사내 문서만으로 계속 진행하게 한다.

핵심 개념
- ddgs.DDGS().text(q, max_results=n): API 키 없이 쓰는 웹 검색. 결과는 {"title", "href", "body"} dict 목록.
- InMemoryVectorStore: LangChain의 메모리 벡터 저장소(코사인 유사도). 04_rag/01_vector_rag와 같은 청크 규칙을 쓴다.

실행: 단독 실행 파일이 아니다. main.py가 import한다.
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import os
from pathlib import Path

from ddgs import DDGS
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
MIN_CHUNK_CHARS = 20
WEB_MAX_RESULTS = 3
INTERNAL_TOP_K = 2


def split_file(path: Path) -> list[Document]:
    """04_rag 공통 청크 규칙으로 파일 하나를 Document 목록으로 나눈다(04_rag/07_self_rag와 같은 코드)."""
    docs: list[Document] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            section = lines[0].lstrip("#").strip()
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        if len(para) < MIN_CHUNK_CHARS:
            continue
        chunk_id = f"{path.stem}-{len(docs):02d}"
        docs.append(Document(page_content=para, metadata={"id": chunk_id, "source": path.name, "section": section}))
    return docs


def build_vector_store() -> InMemoryVectorStore:
    """MAIN_CORPUS를 청크로 나눠 임베딩한다(본문만 임베딩, metadata는 함께 저장만 된다)."""
    chunks = [doc for path in MAIN_CORPUS for doc in split_file(path)]
    store = InMemoryVectorStore(embedding=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL))
    store.add_documents(chunks, ids=[d.metadata["id"] for d in chunks])
    print(f"[tools] 사내 문서 청크 {len(chunks)}개 임베딩 (모델: {EMBED_MODEL})")
    return store


def web_search(query: str) -> tuple[list[dict], str | None]:
    """웹 검색 결과와 오류 메시지를 돌려준다. 실패하면 ([], "웹 검색 실패: ...")."""
    try:
        return DDGS().text(query, max_results=WEB_MAX_RESULTS), None
    except Exception as e:  # 네트워크 없음·속도 제한 등 원인이 다양해 모두 잡고 기록만 한다.
        return [], f"웹 검색 실패: {type(e).__name__}: {e}"


def internal_search(store: InMemoryVectorStore, query: str) -> list[tuple[Document, float]]:
    """사내 문서 top 2. 점수를 보여 주려고 as_retriever() 대신 similarity_search_with_score를 쓴다."""
    return store.similarity_search_with_score(query, k=INTERNAL_TOP_K)
