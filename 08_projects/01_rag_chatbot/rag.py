"""
[프로젝트] 문서 기반 대화형 RAG 챗봇 — 검색·답변 로직 (LangChain)

학습 목표
- 04_rag/01(기본 벡터 RAG)과 04_rag/05(대화 기록으로 질문 재작성)를 UI와 무관한 함수 두 개로 묶는다.
  add_file(path) -> int: 파일을 청크로 나눠 같은 인덱스에 추가
  answer(question, history) -> dict(answer, standalone, sources)
- 사용자가 올린 파일은 신뢰할 수 없는 입력이다. 확장자와 크기를 여기(로직 쪽)에서 검사해
  UI를 바꿔도 검사가 빠지지 않게 한다.

핵심 개념
- InMemoryVectorStore: 파이썬 dict에 벡터를 두는 저장소. 코사인 유사도로 검색하고, 같은 id로 다시 넣으면 덮어쓴다.
- 질문 재작성(condense): 대화 기록이 있을 때만 LLM으로 "독립 질문"을 한 번 만들고,
  그 값 하나를 검색·답변 프롬프트·화면 표시에 모두 쓴다(04_rag/05에서 고친 방식).
- 04_rag/05는 create_history_aware_retriever 체인을 썼지만, 재작성 결과가 체인 밖으로 나오지 않아
  꺼내는 우회가 필요했다. 여기서는 단계가 세 개뿐이라 `prompt | llm | parser`를 직접 불러 값을 손에 쥔다.

실행: PYTHONIOENCODING=utf-8 uv run python 08_projects/01_rag_chatbot/app.py  (이 파일은 app.py가 import한다)
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
TOP_K = 4
ALLOWED_SUFFIXES = {".md", ".txt", ".pdf"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10MB

CONDENSE_PROMPT = "다음 대화 기록과 후속 질문을 보고, 대화 기록 없이도 이해되는 독립된 질문 하나로 바꿔라. 질문만 출력하라.\n\n대화 기록:\n{chat_history}\n\n후속 질문: {question}"
ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"

# 모델 객체는 만들기만 하면 네트워크를 타지 않는다. 실제 호출은 invoke/embed 때 일어난다.
llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

# LCEL 체인: 프롬프트 채우기 → LLM 호출 → 문자열만 꺼내기
condense_chain = PromptTemplate.from_template(CONDENSE_PROMPT) | llm | StrOutputParser()
answer_chain = PromptTemplate.from_template(ANSWER_PROMPT) | llm | StrOutputParser()

# import 시점에 임베딩(=Ollama 호출)이 일어나지 않도록 인덱스는 처음 필요할 때 만든다.
_store: InMemoryVectorStore | None = None


def split_text(text: str, source: str, id_prefix: str) -> list[Document]:
    """04_rag 공통 청크 규칙 1~4. id는 f"{id_prefix}-{n:02d}"(이 호출 안에서 0부터)."""
    chunks: list[Document] = []
    section = ""
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            section = lines[0].lstrip("# ")
            lines = lines[1:]
            if not lines:  # 제목만 있는 문단은 section만 바꾸고 청크는 만들지 않는다
                continue
        body = "\n".join(lines).strip()
        if len(body) < 20:
            continue
        chunk_id = f"{id_prefix}-{len(chunks):02d}"
        chunks.append(Document(id=chunk_id, page_content=body,
                               metadata={"id": chunk_id, "source": source, "section": section}))
    return chunks


def load_chunks(path: Path) -> list[Document]:
    """.md/.txt는 파일 전체에, .pdf는 페이지마다 청크 규칙을 적용한다."""
    if path.suffix.lower() != ".pdf":
        return split_text(path.read_text(encoding="utf-8"), path.name, path.stem)
    chunks: list[Document] = []
    # PyPDFLoader(mode="page")는 페이지마다 Document 하나를 주고, metadata["page"]는 0부터 센다.
    for page in PyPDFLoader(str(path)).load():
        page_no = page.metadata["page"] + 1  # id에는 사람이 읽는 1부터의 쪽 번호를 쓴다
        chunks += split_text(page.page_content, path.name, f"{path.stem}-p{page_no}")
    return chunks


def get_store() -> InMemoryVectorStore:
    """인덱스를 처음 부를 때 MAIN_CORPUS로 만든다. app.py가 서버 기동 직전에 불러 '시작 시 인덱싱'이 된다."""
    global _store
    if _store is None:
        store = InMemoryVectorStore(embedding=embeddings)  # 본문(page_content)만 임베딩한다
        docs = [c for p in MAIN_CORPUS for c in load_chunks(p)]
        store.add_documents(docs)
        print(f"[인덱스] MAIN_CORPUS 청크 {len(docs)}개 저장")
        _store = store
    return _store


def add_file(path: str | Path) -> int:
    """올린 파일을 검사한 뒤 청크로 나눠 같은 인덱스에 추가하고, 추가한 청크 수를 돌려준다.

    신뢰 경계: 허용 확장자 밖이거나 10MB를 넘으면 ValueError. 같은 파일 이름을 다시 올리면
    같은 id는 덮어쓰고, 새 버전에 없는 옛 청크(같은 source)는 지운다.
    """
    path = Path(path)
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(f"허용되지 않는 형식입니다: {path.suffix or '(확장자 없음)'} (허용: .md, .txt, .pdf)")
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ValueError(f"파일이 너무 큽니다: {size / 1024 / 1024:.1f}MB (최대 10MB)")
    chunks = load_chunks(path)
    store = get_store()
    if chunks:
        store.add_documents(chunks)
    # 같은 이름의 파일을 다시 올렸을 때 새 버전에 없는 옛 청크를 지운다.
    # 추가가 끝난 뒤 지우므로 임베딩이 실패해도 옛 청크는 남는다. store.store는 id → {"metadata", ...} dict.
    new_ids = {c.id for c in chunks}
    stale = [i for i, v in store.store.items() if v["metadata"]["source"] == path.name and i not in new_ids]
    store.delete(stale)
    print(f"[업로드] {path.name}: 청크 {len(chunks)}개 추가, 옛 청크 {len(stale)}개 삭제")
    return len(chunks)


def format_history(history: list[dict]) -> str:
    """[{"role": "user"|"assistant", "content": str}, ...] → "사용자: ..."/"도우미: ..." 줄."""
    return "\n".join(f"{'사용자' if m['role'] == 'user' else '도우미'}: {m['content']}" for m in history)


def answer(question: str, history: list[dict]) -> dict:
    """대화 기록을 반영해 답한다.

    history: 이번 질문 이전의 대화. [{"role": "user"|"assistant", "content": str}, ...]
    반환: {"answer": 답변, "standalone": 검색에 쓴 독립 질문, "sources": 검색된 Document 목록}
    """
    # 1) 기록이 있을 때만 재작성. 이 값 하나를 검색·답변·표시에 같이 쓴다.
    if history:
        standalone = condense_chain.invoke(
            {"chat_history": format_history(history), "question": question}).strip()
    else:
        standalone = question
    print(f"[질문] {question!r} → 독립 질문 {standalone!r}")

    # 2) 검색 top 4 — 점수를 보려고 similarity_search_with_score를 쓰고 metadata에 실은 복사본을 만든다.
    sources = [Document(page_content=d.page_content, metadata={**d.metadata, "score": s})
               for d, s in get_store().similarity_search_with_score(standalone, k=TOP_K)]
    for d in sources:
        print(f"  - [{d.metadata['id']}] score={d.metadata['score']:.4f} (cosine)")

    # 3) 답변 — 답변 프롬프트엔 기록이 없으므로 독립 질문을 넣어야 지시어("그럼")가 풀린다.
    context = "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in sources)
    text = answer_chain.invoke({"context": context, "question": standalone})
    return {"answer": text, "standalone": standalone, "sources": sources}
