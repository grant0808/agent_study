"""
[주제] 하이브리드 검색 (BM25 + 벡터, RRF) — LangChain

학습 목표
- 키워드 검색(BM25)과 의미 검색(벡터)이 잘 찾는 질문이 다르다는 것을 본다.
  약어·숫자("MDM", "9119")는 글자가 그대로 겹치는 BM25가, 말을 바꾼 질문은 벡터가 유리하다.
- 두 결과를 RRF(Reciprocal Rank Fusion)로 합치는 원리를 본다.
  RRF 점수 = Σ weight / (c + 순위). 점수 크기가 아니라 "순위"만 쓰므로,
  눈금이 전혀 다른 BM25 점수(0~수십)와 코사인 유사도(-1~1)를 정규화 없이 합칠 수 있다.

핵심 개념
- BM25Retriever: rank_bm25의 BM25Okapi를 감싼 키워드 검색기. preprocess_func로 토큰화 방식을 바꾼다.
- EnsembleRetriever: 여러 Retriever 결과를 가중 RRF로 합치는 검색기(langchain_classic). 점수는 돌려주지 않고 순서만 준다.
- Retriever: 질문 문자열 → Document 목록을 돌려주는 Runnable(.invoke로 실행하는 LangChain 공통 인터페이스)

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/02_hybrid_search/langchain/main.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(명세의 실행 금지 규칙에 따라 py_compile·import·inspect까지만 확인)
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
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
CANDIDATE_K = 5  # 각 검색기 후보 수
FINAL_K = 3  # 하이브리드 최종 개수
RRF_C = 60  # RRF 상수 k (논문 기본값). 클수록 1위와 5위의 점수 차가 줄어든다.

QUESTIONS = [
    "MDM이 뭐야?",
    "내선 9119는 언제 걸어?",
    "휴대폰을 분실했을 때 회사 데이터는 어떻게 되나요?",
    "SMS 인증을 써도 되나요?",
]
# 키워드가 본문에 든 청크를 기대 청크로 본다(QUESTIONS와 같은 순서).
EXPECT = ["MDM", "9119", "원격으로 지울", "심 스와핑"]

ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"


def TOKENIZE(text: str) -> list[str]:
    """BM25용 토큰화(두 구현이 같은 함수를 쓴다): 영숫자 덩어리와 한글 덩어리로 자른다.

    한계: 한국어 형태소 분석을 하지 않으므로 조사가 붙은 "인증을"과 "인증은"이
    서로 다른 토큰이 된다. 그래서 질문 "SMS 인증을"의 "인증을"은 본문의 "인증은"과 겹치지 않는다.
    실무에서는 Kiwi·Mecab 같은 형태소 분석기로 조사를 떼어 낸다.
    """
    return re.findall(r"[0-9A-Za-z]+|[가-힣]+", text.lower())


def load_chunks() -> list[Document]:
    """명세의 청크 규칙대로 직접 분할한다(두 구현이 글자 단위로 같은 청크를 만들게 하려고 라이브러리 분할기를 쓰지 않는다)."""
    docs: list[Document] = []
    for path in MAIN_CORPUS:
        section = ""
        n = 0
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
            if len(para) < 20:
                continue
            chunk_id = f"{path.stem}-{n:02d}"
            n += 1
            docs.append(Document(page_content=para, metadata={"id": chunk_id, "source": path.name, "section": section}))
    return docs


def preview(text: str) -> str:
    return text.replace("\n", " ")[:60]


def rrf_scores(doc_lists: list[list[Document]], weights: list[float], c: int) -> dict[str, float]:
    """EnsembleRetriever 내부(weighted_reciprocal_rank)와 같은 식으로 RRF 점수를 다시 계산한다.

    EnsembleRetriever는 합친 순서만 돌려주고 점수는 버리므로, 학습용 출력을 위해 직접 계산한다.
    """
    scores: dict[str, float] = {}
    for docs, w in zip(doc_lists, weights):
        for rank, d in enumerate(docs, start=1):
            scores[d.metadata["id"]] = scores.get(d.metadata["id"], 0.0) + w / (c + rank)
    return scores


def rank_of(ids: list[str], expected: set[str]) -> str:
    """기대 청크가 목록에서 처음 나오는 순위(1부터). 없으면 '-'."""
    for i, cid in enumerate(ids, start=1):
        if cid in expected:
            return str(i)
    return "-"


def main() -> None:
    # 1) 청크
    print("=== 1. 청크 ===")
    docs = load_chunks()
    print(f"청크 {len(docs)}개")
    for d in docs:
        print(f"  {d.metadata['id']:<26} [{d.metadata['section']}] {preview(d.page_content)}")

    # 2) BM25 검색기: 단어(토큰)가 겹칠수록, 그 단어가 드물수록 점수가 높다.
    print("\n=== 2. BM25 검색기 ===")
    bm25 = BM25Retriever.from_documents(docs, preprocess_func=TOKENIZE, k=CANDIDATE_K)
    print(f"예: TOKENIZE('{QUESTIONS[3]}') = {TOKENIZE(QUESTIONS[3])}")

    # 3) 벡터 검색기: 본문만 임베딩해(metadata는 임베딩되지 않음) 코사인 유사도로 찾는다.
    print("\n=== 3. 벡터 검색기 ===")
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    store = InMemoryVectorStore.from_documents(docs, emb)
    vector = store.as_retriever(search_kwargs={"k": CANDIDATE_K})
    print(f"InMemoryVectorStore에 {len(docs)}개 임베딩 완료 (모델 {EMBED_MODEL})")

    # 4) RRF 결합 검색기: 두 검색기의 순위를 가중 RRF로 합친다. id_key로 같은 청크를 묶는다.
    print("\n=== 4. RRF 결합 검색기 (EnsembleRetriever) ===")
    weights = [0.5, 0.5]
    hybrid = EnsembleRetriever(retrievers=[bm25, vector], weights=weights, c=RRF_C, id_key="id")
    print(f"weights={weights}, c={RRF_C}, 최종 상위 {FINAL_K}개 사용")

    rows = []
    hybrid_results: dict[str, list[Document]] = {}
    for q, keyword in zip(QUESTIONS, EXPECT):
        expected = {d.metadata["id"] for d in docs if keyword in d.page_content}
        print(f"\n--- 질문: {q} (기대 청크: {sorted(expected)}) ---")

        # BM25 점수는 Retriever가 돌려주지 않으므로 내부 BM25Okapi(vectorizer)에서 직접 꺼내 보여 준다.
        bm25_docs = bm25.invoke(q)
        all_bm25 = bm25.vectorizer.get_scores(TOKENIZE(q))
        bm25_score = {d.metadata["id"]: s for d, s in zip(bm25.docs, all_bm25)}
        print("[BM25] 점수 종류: BM25 (클수록 관련, 상한 없음)")
        for d in bm25_docs:
            print(f"  {d.metadata['id']:<26} {bm25_score[d.metadata['id']]:8.4f} | {preview(d.page_content)}")

        # Retriever는 점수를 버리므로 출력용으로 같은 검색을 점수와 함께 한 번 더 한다.
        vec_pairs = store.similarity_search_with_score(q, k=CANDIDATE_K)
        vec_docs = [d for d, _ in vec_pairs]
        print("[벡터] 점수 종류: 코사인 유사도")
        for d, s in vec_pairs:
            print(f"  {d.metadata['id']:<26} {s:8.4f} | {preview(d.page_content)}")

        # 하이브리드: EnsembleRetriever가 두 검색기를 다시 호출해 RRF로 합친다. 후보는 최대 10개라 상위 3개만 쓴다.
        hyb_docs = hybrid.invoke(q)[:FINAL_K]
        hybrid_results[q] = hyb_docs
        rrf = rrf_scores([bm25_docs, vec_docs], weights, RRF_C)
        print(f"[하이브리드] 점수 종류: RRF = Σ 0.5/({RRF_C}+순위)")
        for d in hyb_docs:
            print(f"  {d.metadata['id']:<26} {rrf[d.metadata['id']]:8.5f} | {preview(d.page_content)}")

        ids = {
            "BM25": [d.metadata["id"] for d in bm25_docs],
            "벡터": [d.metadata["id"] for d in vec_docs],
            "하이브리드": [d.metadata["id"] for d in hyb_docs],
        }
        rows.append((q, {k: (v[:FINAL_K], rank_of(v, expected)) for k, v in ids.items()}))

    # 5) 비교 표: 기대 청크 순위는 BM25·벡터는 후보 5개 안에서, 하이브리드는 최종 3개 안에서 센다.
    print("\n=== 5. 검색기별 top 3 비교 (괄호: 기대 청크 순위, '-'는 순위 밖) ===")
    for q, cols in rows:
        print(f"\nQ: {q}")
        for name, (top3, rank) in cols.items():
            print(f"  {name:<6} ({rank}) {', '.join(top3)}")

    # 6) 하이브리드 결과를 근거로 답변
    print("\n=== 6. 하이브리드 결과로 답변 ===")
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    chain = ChatPromptTemplate.from_template(ANSWER_PROMPT) | llm | StrOutputParser()
    for q in QUESTIONS:
        hyb_docs = hybrid_results[q]
        context = "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in hyb_docs)
        answer = chain.invoke({"context": context, "question": q})
        print(f"\nQ: {q}\nA: {answer}\n근거: {[d.metadata['id'] for d in hyb_docs]}")


if __name__ == "__main__":
    main()
