"""
[주제] 기본 벡터 RAG — LangChain

학습 목표
- RAG 기본 흐름(적재 → 청크 → 임베딩 → 저장 → 검색 → 프롬프트 → 생성)을 한 파일에서 끝까지 본다.
- 검색된 문맥이 답변을 제한한다는 것을 본다. 문서에 없는 질문(주차장)에는
  "문서에서 찾을 수 없습니다"라고 답해야 한다.
- LangChain은 이 흐름을 LCEL 체인 하나로 묶는다. LlamaIndex는 QueryEngine 하나로 묶는다.

핵심 개념
- Document: 본문(page_content)과 metadata를 가진 LangChain의 기본 데이터 단위.
- InMemoryVectorStore: 설치 없는 인메모리 벡터 저장소. 점수는 코사인 유사도(클수록 가깝다).
- Retriever: 질문 → 관련 Document 목록을 돌려주는 Runnable. 기본 retriever는 점수를 버리므로
  여기서는 `@chain`으로 점수를 metadata에 붙이는 retriever를 만든다(공식 문서의 권장 패턴).
- Runnable: `invoke()`로 호출할 수 있는 모든 구성 요소(retriever, prompt, llm, parser).
- LCEL: `prompt | llm | StrOutputParser()`처럼 Runnable을 파이프로 잇는 방식.

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/01_vector_rag/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, chain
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
TOP_K = 3
MIN_CHUNK_CHARS = 20

# 두 구현이 글자 단위로 같아야 하는 프롬프트. {context}·{question}이 LCEL 입력 키다.
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context}\n\n질문: {question}"
)

QUESTIONS = [
    "로그인에 몇 번 연속 실패하면 계정이 잠기나요?",
    "재택근무는 일주일에 몇 번까지 할 수 있나요?",
    "코드 저장소 계정은 발급까지 얼마나 걸리나요?",
    "회사 주차장은 몇 대까지 댈 수 있나요?",  # 문서에 없음 → "문서에서 찾을 수 없습니다" 기대
]


def preview(text: str, n: int = 60) -> str:
    """본문 앞 n자를 한 줄로 보여 준다."""
    return text[:n].replace("\n", "⏎")


def split_file(path: Path) -> list[Document]:
    """명세의 청크 규칙으로 파일 하나를 Document 목록으로 나눈다.

    라이브러리 분할기를 쓰지 않는 이유: LlamaIndex 구현과 글자 단위로 같은 청크를 만들어
    RAG 패턴의 차이만 비교하기 위해서다(분할기 비교는 02_chunking에서 했다).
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
        docs.append(
            Document(
                page_content=para,  # 본문만 임베딩된다(metadata는 임베딩에 섞이지 않음).
                metadata={"id": chunk_id, "source": path.name, "section": section},
            )
        )
    return docs


def format_context(docs: list[Document]) -> str:
    """검색된 청크를 "[id] 본문" 형식으로 빈 줄을 사이에 두고 이어 붙인다."""
    return "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in docs)


def main() -> None:
    # 1) 적재·청크: 파일마다 규칙대로 나눈다.
    print("=== 1) 청크 만들기 ===")
    chunks = [doc for path in MAIN_CORPUS for doc in split_file(path)]
    print(f"청크 개수: {len(chunks)}")
    for d in chunks[:3]:
        print(f"- [{d.metadata['id']}] section={d.metadata['section']!r} | {preview(d.page_content)}")

    # 2) 임베딩·저장: add_documents가 page_content를 임베딩해 메모리에 벡터와 함께 넣는다.
    print("\n=== 2) 임베딩·저장 ===")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    vector_store = InMemoryVectorStore(embedding=embeddings)
    ids = vector_store.add_documents(chunks, ids=[d.metadata["id"] for d in chunks])
    print(f"저장한 벡터 수: {len(ids)} (임베딩 모델: {EMBED_MODEL})")

    # 3) Retriever: 질문 → top_k Document. vector_store.as_retriever()는 점수를 버리므로
    #    similarity_search_with_score를 감싸 점수를 metadata["score"]에 붙인다.
    @chain
    def retriever(question: str) -> list[Document]:
        results = vector_store.similarity_search_with_score(question, k=TOP_K)
        docs = []
        for doc, score in results:
            # 저장소 안의 원본 metadata를 바꾸지 않도록 복사본에 점수를 단다.
            docs.append(Document(page_content=doc.page_content, metadata={**doc.metadata, "score": score}))
        return docs

    # 4) LCEL 체인: 질문 하나가 들어오면
    #    retriever로 docs를 찾고 → context 문자열로 바꾸고 → prompt | llm | parser로 답을 만든다.
    #    docs도 결과에 남겨 두어야 근거 id를 출력할 수 있다.
    # reasoning=False: qwen3의 thinking(<think>…) 출력을 끈다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    prompt = PromptTemplate.from_template(ANSWER_PROMPT)
    answer_chain = prompt | llm | StrOutputParser()

    rag_chain = {"docs": retriever, "question": RunnablePassthrough()} | RunnablePassthrough.assign(
        answer=(lambda x: {"context": format_context(x["docs"]), "question": x["question"]}) | answer_chain
    )

    print(f"\n=== 3)~5) 질문별 검색(top_k={TOP_K}) → 답변 생성 ===")
    results = []
    for q in QUESTIONS:
        out = rag_chain.invoke(q)
        print(f"\n질문: {q}")
        for d in out["docs"]:
            print(f"  - {d.metadata['id']} | score={d.metadata['score']:.4f} (cosine) | {preview(d.page_content)}")
        print(f"  답변: {out['answer']}")
        results.append((q, out["answer"], [d.metadata["id"] for d in out["docs"]]))

    # 5) 정리: 질문별 답변과 근거 청크 id.
    print("\n=== 요약: 질문별 답변과 근거 id ===")
    for q, answer, source_ids in results:
        print(f"\nQ: {q}\nA: {answer}\n근거: {', '.join(source_ids)}")


if __name__ == "__main__":
    main()
