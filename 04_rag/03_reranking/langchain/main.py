"""
[주제] 재순위화(Reranking) RAG — LangChain

학습 목표
- Bi-encoder(임베딩 벡터 검색)로 후보를 넓게(top 10) 뽑고, Cross-encoder로 다시 순위를 매겨
  상위 3개만 LLM 문맥으로 쓰는 2단계 검색을 RAG에 붙인다.
- 재순위화 전후 순위가 어떻게 바뀌는지, 재순위화가 시간을 얼마나 더 쓰는지 본다.

핵심 개념
- Document: LangChain의 문서 객체. 본문(page_content) + 메타데이터(metadata)
- InMemoryVectorStore: 메모리에 벡터를 두고 코사인 유사도로 검색하는 저장소
- HuggingFaceCrossEncoder: sentence-transformers CrossEncoder 래퍼. (질문, 문서) 쌍마다 점수를 낸다.
- CrossEncoderReranker: 위 점수로 문서를 정렬해 top_n만 남기는 document compressor
- ContextualCompressionRetriever: "기본 retriever 검색 → compressor로 거르기"를 하나의 retriever로 묶은 것

실행: uv run python 04_rag/03_reranking/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder  # 대체 경로가 없어 지원 종료 경고는 감수
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
TOP_K = 10  # 1단계: 벡터 검색 후보 수 (넓게)
TOP_N = 3  # 2단계: 재순위화 후 LLM에 넘길 수 (좁게)

QUESTIONS = [
    "계정이 잠기면 기다리지 않고 바로 풀 수 있나요?",
    "관리자 비밀번호는 얼마나 자주 바꿔야 하나요?",
    "보안 사고를 숨기면 어떻게 되나요?",
]
EXPECT = ["내선 2040", "60일", "징계"]

ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"


def split_file(path: Path) -> list[Document]:
    """공통 청크 규칙: 빈 줄 문단 분할, '#' 첫 줄은 section으로 떼고, 20자 미만 문단은 버린다.
    두 구현이 글자 단위로 같은 청크를 만들도록 라이브러리 분할기 대신 직접 나눈다."""
    docs: list[Document] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            section = lines[0].lstrip("#").strip()
            lines = lines[1:]
            if not lines:
                continue
        text = "\n".join(lines).strip()
        if len(text) < 20:
            continue
        chunk_id = f"{path.stem}-{len(docs):02d}"
        docs.append(
            Document(
                page_content=text,  # 본문만 임베딩된다 (metadata는 임베딩에 들어가지 않음)
                metadata={"id": chunk_id, "source": path.name, "section": section},
            )
        )
    return docs


def format_context(docs: list[Document]) -> str:
    """ANSWER_PROMPT의 {context}: 청크마다 "[id] 본문"을 빈 줄로 잇는다."""
    return "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in docs)


def preview(text: str) -> str:
    return text[:60].replace("\n", " ")


def main() -> None:
    # 1. 청크·벡터 저장 (Bi-encoder 쪽: 문서 임베딩은 질문 전에 한 번만 계산)
    chunks = [doc for path in MAIN_CORPUS for doc in split_file(path)]
    print(f"=== [1] 청크 {len(chunks)}개 생성 → Ollama {EMBED_MODEL} 임베딩, InMemoryVectorStore 저장")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    vector_store = InMemoryVectorStore.from_documents(chunks, embeddings)

    # 모델 로드 시간은 재순위화 시간과 섞이지 않도록 측정 구간 밖에서 한 번만 로드한다.
    cross_encoder = HuggingFaceCrossEncoder(model_name=CROSS_ENCODER_MODEL)
    reranker = CrossEncoderReranker(model=cross_encoder, top_n=TOP_N)
    # 실서비스에서 쓰는 형태: retriever.invoke(q) 한 번이 "벡터 top 10 → 재순위화 top 3"을 한다.
    # 이 스크립트는 전후 비교를 print하고 재순위화 시간만 재려고 두 단계를 나눠 부르고,
    # 아래 assert로 나눠 부른 결과가 이 retriever 결과와 같음을 확인한다.
    retriever = ContextualCompressionRetriever(
        base_retriever=vector_store.as_retriever(search_kwargs={"k": TOP_K}),
        base_compressor=reranker,
    )

    llm = ChatOllama(
        model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False
    )
    answer_chain = PromptTemplate.from_template(ANSWER_PROMPT) | llm | StrOutputParser()

    results = []
    for question, expect in zip(QUESTIONS, EXPECT):
        print(f"\n######## Q: {question}  (기대 키워드: {expect})")

        # 2. 벡터 top 10 (재순위화 전 순위)
        candidates = vector_store.similarity_search_with_score(question, k=TOP_K)
        print(f"=== [2] 벡터 검색 top {TOP_K} (점수=코사인 유사도)")
        before_rank: dict[str, int] = {}
        for rank, (doc, score) in enumerate(candidates, start=1):
            before_rank[doc.metadata["id"]] = rank
            print(f"  {rank:>2}. [{doc.metadata['id']}] {score:.4f}  {preview(doc.page_content)}")

        # 3. 같은 후보 10개에만 Cross-encoder 재순위화 (질문과 문서를 한 입력으로 넣어 쌍마다 점수)
        candidate_docs = [doc for doc, _ in candidates]
        t0 = time.perf_counter()
        reranked = list(reranker.compress_documents(candidate_docs, question))
        rerank_ms = (time.perf_counter() - t0) * 1000

        # CrossEncoderReranker는 점수를 버리고 순서만 돌려주므로, 점수 표시용으로 score()를 따로 부른다.
        ce_scores = cross_encoder.score([(question, d.page_content) for d in reranked])
        print(f"=== [3] Cross-encoder 재순위화 top {TOP_N} (점수=cross-encoder 점수, 이전 순위→새 순위)")
        for new_rank, (doc, score) in enumerate(zip(reranked, ce_scores), start=1):
            old_rank = before_rank[doc.metadata["id"]]
            print(
                f"  {old_rank:>2}위 → {new_rank}위 [{doc.metadata['id']}] {score:+.4f}  "
                f"{preview(doc.page_content)}"
            )

        # 4. 재순위화 시간 (후보 10쌍 점수화 + 정렬, 모델 로드 제외)
        print(f"=== [4] 재순위화 시간: {rerank_ms:.1f} ms ({len(candidate_docs)}쌍)")

        # 나눠 부른 결과 = ContextualCompressionRetriever 한 번 호출 결과 (자기 확인)
        assert [d.metadata["id"] for d in retriever.invoke(question)] == [
            d.metadata["id"] for d in reranked
        ]

        # 5. 재순위화된 top 3만 문맥으로 답변
        answer = answer_chain.invoke(
            {"context": format_context(reranked), "question": question}
        )
        print(f"=== [5] 답변: {answer}")
        results.append((question, expect, answer, [d.metadata["id"] for d in reranked]))

    print("\n######## 요약: 질문별 답변과 근거 청크 id")
    for question, expect, answer, ids in results:
        hit = "O" if expect in answer else "X"
        print(f"Q: {question}\n  근거: {ids}\n  기대 '{expect}' 포함: {hit}\n  A: {answer}")


if __name__ == "__main__":
    main()
