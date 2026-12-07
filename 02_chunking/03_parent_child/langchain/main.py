"""
[주제] 부모-자식 청킹(작게 검색, 크게 반환) — LangChain

학습 목표
- 작은 청크(자식, 200자)는 질문과 의미가 잘 맞아 검색 정확도가 좋고, 큰 청크(부모, 800자)는
  LLM에 줄 문맥이 풍부하다. 이 트레이드오프를 "자식으로 검색하고 부모를 돌려준다"로 푼다.
- LangChain ParentDocumentRetriever는 걸린 자식이 1개만 있어도 그 부모 전체를 돌려준다.
  LlamaIndex AutoMergingRetriever는 같은 부모의 자식이 충분히(비율 기준) 걸려야 부모로 합친다.

핵심 개념
- ParentDocumentRetriever: 자식 청크는 벡터 저장소(vectorstore)에, 부모 청크는 문서 저장소(docstore)에
  따로 넣는다. 자식 metadata["doc_id"]가 부모 키를 가리키는 연결 고리다.
- docstore(InMemoryStore): 임베딩 없이 "id → Document"만 보관하는 key-value 저장소.
- 검색 흐름: 질문 → 자식 top-k 벡터 검색 → 자식의 doc_id로 부모 조회(중복 제거) → 부모 목록 반환.

실행: PYTHONIOENCODING=utf-8 uv run python 02_chunking/03_parent_child/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.stores import InMemoryStore
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/chunking/it_security_handbook.md")
PARENT_SIZE = 800  # 글자 수 (RecursiveCharacterTextSplitter의 기본 length_function=len)
CHILD_SIZE = 200
TOP_K = 3  # a(자식만 검색)와 b(부모 반환)가 같은 자식 3개에서 출발하게 맞춘다
QUESTIONS = [
    "관리자 계정 비밀번호 규칙은?",
    "보안 키를 잃어버리면 어떻게 해야 해?",
    "기밀 파일을 외부에 보내는 방법은?",
]
PROMPT = PromptTemplate.from_template(
    "다음 문서만 보고 한국어로 짧게 답하라.\n\n{context}\n\n질문: {question}"
)


def head(text: str, n: int) -> str:
    return text[:n].replace("\n", "⏎")


def build_retriever() -> ParentDocumentRetriever:
    """부모 분할기와 자식 분할기를 넘기면, add_documents가 부모→자식 2단 분할과 저장을 한 번에 한다."""
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    retriever = ParentDocumentRetriever(
        vectorstore=InMemoryVectorStore(embeddings),  # 자식(임베딩됨)
        docstore=InMemoryStore(),  # 부모(임베딩 안 됨)
        parent_splitter=RecursiveCharacterTextSplitter(chunk_size=PARENT_SIZE, chunk_overlap=0),
        child_splitter=RecursiveCharacterTextSplitter(chunk_size=CHILD_SIZE, chunk_overlap=0),
        search_kwargs={"k": TOP_K},  # 자식을 몇 개 검색할지. 반환되는 부모 수는 중복 제거 후 이보다 적을 수 있다
    )
    docs = TextLoader(str(DATA_PATH), encoding="utf-8").load()
    retriever.add_documents(docs)  # 부모 id는 uuid로 자동 생성된다
    return retriever


def print_split(retriever: ParentDocumentRetriever) -> None:
    """[분할] 부모·자식 수와 자식→부모 연결을 보여 준다."""
    parent_ids = list(retriever.docstore.yield_keys())
    parents = retriever.docstore.mget(parent_ids)
    # InMemoryVectorStore.store: {자식 id: {"text", "metadata", "vector", ...}} — 내부 dict를 들여다본다
    children = list(retriever.vectorstore.store.values())
    parent_no = {pid: i for i, pid in enumerate(parent_ids)}

    print(f"=== [1] 분할: 부모 {len(parents)}개, 자식 {len(children)}개 ===")
    print("-- 부모 청크 --")
    for i, (pid, p) in enumerate(zip(parent_ids, parents)):
        print(f"  P{i} | {len(p.page_content):>4}자 | {head(p.page_content, 60)} | id={pid[:8]}")
    print("-- 자식 → 부모 연결 (앞 5개) --")
    for i, c in enumerate(children[:5]):
        pid = c["metadata"]["doc_id"]
        print(
            f"  C{i} | {len(c['text']):>4}자 | {head(c['text'], 60)} "
            f"| doc_id={pid[:8]} → P{parent_no[pid]}"
        )


def print_docs(title: str, docs: list[Document]) -> None:
    print(f"  {title} ({len(docs)}개)")
    for i, d in enumerate(docs):
        print(f"    {i + 1}. {len(d.page_content):>4}자 | {head(d.page_content, 80)}")


def main() -> None:
    retriever = build_retriever()
    print_split(retriever)

    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    chain = PROMPT | llm | StrOutputParser()

    for q in QUESTIONS:
        print(f"\n=== 질문: {q} ===")
        # a. 자식만: 같은 벡터 저장소를 직접 검색 → 200자 조각이 그대로 나온다
        print_docs(f"[2a] 자식 청크만 top_k={TOP_K}", retriever.vectorstore.similarity_search(q, k=TOP_K))
        # b. 같은 자식 검색 결과를 doc_id로 부모에 매핑해 800자 부모를 돌려준다
        parents = retriever.invoke(q)
        print_docs("[2b] ParentDocumentRetriever (부모 반환)", parents)

        # [3] 답변: 부모 청크를 문맥으로 넘긴다
        context = "\n\n---\n\n".join(d.page_content for d in parents)
        print(f"  [3] 답변: {chain.invoke({'context': context, 'question': q}).strip()}")


if __name__ == "__main__":
    main()
