"""
[주제] 대화형 RAG (질문 재작성 후 검색) — LangChain

학습 목표
- 후속 질문("그럼 신청은 언제까지?")을 그대로 검색하면 왜 실패하는지 기준선으로 본다.
- 대화 기록으로 후속 질문을 독립 질문으로 다시 쓰고(condense) 그 질문으로 검색한다.
- LangChain에서는 대화 기록을 "누가, 어디에" 저장하는지 본다: 여기서는 체인이 아니라
  호출하는 쪽(파이썬 리스트)이 HumanMessage/AIMessage를 직접 쌓아서 매 호출마다 넘긴다.

핵심 개념
- create_history_aware_retriever: 기록이 비어 있으면 질문을 그대로 검색하고,
  기록이 있으면 `prompt | llm | StrOutputParser() | retriever`로 재작성 후 검색하는 Runnable.
- create_stuff_documents_chain: 검색된 문서를 하나의 문자열(context)로 "쑤셔 넣어(stuff)" 답변 프롬프트에 채운다.
- create_retrieval_chain: 위 둘을 이어 {"context": 문서들, "answer": 답변}을 입력 dict에 덧붙여 돌려준다.
- Runnable: invoke/batch/stream을 가진 LangChain 실행 단위. 람다도 RunnableLambda로 감싸면 체인에 낄 수 있다.

실행: uv run python 04_rag/05_conversational_rag/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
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

TURNS = [
    "재택근무는 일주일에 몇 번까지 할 수 있나요?",
    "그럼 신청은 언제까지 해야 하나요?",
    "그때 기밀 자료를 보려면 뭐가 필요해요?",
]

CONDENSE_PROMPT = "다음 대화 기록과 후속 질문을 보고, 기록 없이도 이해되는 독립된 한국어 질문 하나로 다시 써라. 질문만 출력하라.\n\n대화 기록:\n{chat_history}\n\n후속 질문: {question}"
ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"


def split_into_chunks(path: Path) -> list[Document]:
    """04_rag 공통 청크 규칙. LlamaIndex 구현과 글자 단위로 같은 청크를 만들려고 직접 분할한다."""
    chunks: list[Document] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            section = lines[0].lstrip("# ")
            lines = lines[1:]
            if not lines:  # 제목만 있는 문단은 section만 바꾸고 청크는 만들지 않는다
                continue
        text = "\n".join(lines).strip()
        if len(text) < 20:
            continue
        chunk_id = f"{path.stem}-{len(chunks):02d}"
        chunks.append(Document(id=chunk_id, page_content=text,
                               metadata={"id": chunk_id, "source": path.name, "section": section}))
    return chunks


def format_history(history: list[BaseMessage]) -> str:
    """명세의 기록 형식("사용자: ..."/"도우미: ...")으로 메시지 리스트를 문자열로 바꾼다."""
    return "\n".join(
        f"{'사용자' if isinstance(m, HumanMessage) else '도우미'}: {m.content}" for m in history
    )


def print_docs(docs: list[Document]) -> None:
    for d in docs:
        preview = d.page_content[:60].replace("\n", " ")
        print(f"  - [{d.metadata['id']}] score={d.metadata['score']:.4f} (cosine) {preview}")


def main() -> None:
    # 1) 청크·벡터 저장 — InMemoryVectorStore는 코사인 유사도로 점수를 매긴다. 본문(page_content)만 임베딩된다.
    docs = [c for p in MAIN_CORPUS for c in split_into_chunks(p)]
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    store = InMemoryVectorStore(embedding=emb)
    store.add_documents(docs)
    print(f"[1] 청크 {len(docs)}개를 InMemoryVectorStore에 저장")

    # as_retriever()는 점수를 버리므로, 점수를 metadata에 실어 주는 검색 함수를 Runnable로 감싼다.
    # 원본 metadata를 건드리지 않도록 새 Document를 만든다.
    # 체인이 실제로 검색에 쓴 질의(재작성 결과)를 queries에 남겨 출력·답변 프롬프트에 그대로 쓴다.
    queries: list[str] = []

    def search(query: str) -> list[Document]:
        queries.append(query)
        return [Document(page_content=d.page_content, metadata={**d.metadata, "score": s})
                for d, s in store.similarity_search_with_score(query, k=TOP_K)]

    retriever = RunnableLambda(search)

    # 2) 기준선: 기록 없이 후속 질문만 검색 — "그럼"이 무엇을 가리키는지 몰라 엉뚱한 청크가 나올 수 있다.
    print(f"\n[2] 기준선: 기록 없이 '{TURNS[1]}' 검색 top {TOP_K}")
    print_docs(search(TURNS[1]))

    # 3) 대화형 RAG 체인 구성
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    # create_history_aware_retriever는 프롬프트에 `input` 변수가 있어야 한다(없으면 ValueError).
    # 그래서 명세 문구의 {question}만 {input}으로 바꾼다. 렌더링되는 글자는 같다.
    condense_prompt = PromptTemplate.from_template(CONDENSE_PROMPT.replace("{question}", "{input}"))
    history_aware_retriever = create_history_aware_retriever(llm, retriever, condense_prompt)

    # document_prompt로 청크마다 "[{id}] {본문}"을 만들고, 빈 줄("\n\n")로 이어 {context}를 채운다.
    answer_chain = create_stuff_documents_chain(
        llm,
        PromptTemplate.from_template(ANSWER_PROMPT),
        document_prompt=PromptTemplate.from_template("[{id}] {page_content}"),
        document_separator="\n\n",
    )
    # 재작성된 질문은 체인 밖으로 나오지 않으므로, search가 기록한 마지막 질의로 ANSWER_PROMPT의 {question}을 채운다.
    # 답변 프롬프트에는 기록이 없으므로 독립 질문을 넣어야 "그럼"이 무엇인지 LLM이 안다. 재작성 LLM 호출은 턴마다 1번.
    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        RunnablePassthrough.assign(question=lambda _: queries[-1].strip()) | answer_chain,
    )

    # 대화 기록 저장소 = 그냥 파이썬 리스트. 체인은 상태가 없어서 매 호출마다 기록을 넘겨야 한다.
    history: list[BaseMessage] = []
    results: list[tuple[str, str, list[str]]] = []
    for i, turn in enumerate(TURNS, 1):
        print(f"\n[3-{i}] 사용자: {turn}")
        chat_history = format_history(history)
        # 첫 턴(기록 없음)은 create_history_aware_retriever가 재작성 없이 원래 질문으로 검색한다.
        out = rag_chain.invoke({"input": turn, "chat_history": chat_history})
        print(f"  재작성된 독립 질문: {queries[-1].strip()}")
        print(f"  검색 top {TOP_K}:")
        print_docs(out["context"])
        print(f"  도우미: {out['answer']}")
        history += [HumanMessage(turn), AIMessage(out["answer"])]
        results.append((turn, out["answer"], [d.metadata["id"] for d in out["context"]]))

    # 4) 저장된 대화 기록 — LangChain은 기록을 체인이 아니라 호출자가 들고 있다.
    print(f"\n[4] 저장된 대화 기록 ({len(history)}개 메시지, 파이썬 리스트)")
    for m in history:
        role = "사용자" if isinstance(m, HumanMessage) else "도우미"
        print(f"  {role}: {m.content[:40]!r}")

    print("\n[요약] 질문별 답변과 근거 청크 id")
    for turn, answer, ids in results:
        print(f"- Q: {turn}\n  A: {answer}\n  근거: {ids}")


if __name__ == "__main__":
    main()
