"""
[주제] 임베딩과 벡터 저장소 — LangChain

학습 목표
- 임베딩은 문장을 고정 길이 벡터로 바꾸는 것이고, 의미가 비슷하면 코사인 유사도가 높다는 것을 숫자로 확인한다.
- 벡터 저장소가 "문서 임베딩 저장 + 질문과 가까운 top_k 검색"을 대신해 준다는 것을 직접 계산과 비교한다.
- 저장소를 디스크에 저장했다가 다시 불러와 재임베딩 없이 검색한다.

핵심 개념
- Embeddings: 문장 → 벡터. LangChain은 embed_query(질문 1개) / embed_documents(문서 여러 개)로 나눈다.
- Document: page_content(본문) + metadata(dict)를 담는 LangChain의 기본 문서 객체
- InMemoryVectorStore: 벡터를 파이썬 dict에 보관하고 코사인 유사도로 검색하는 가장 단순한 저장소

실행: uv run python 00_basics/03_embeddings_vectorstore/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/embeddings/sentences.txt")
STORAGE_DIR = Path("00_basics/03_embeddings_vectorstore/langchain/storage")
TOP_K = 3
QUESTIONS = [
    "밤에 고양이가 뛰어다니는 이유는?",  # 기대 1위: 3번 줄
    "금리 인상이 주식에 미치는 영향",  # 기대 상위: 5·6번 줄
    "운동하고 뭘 먹어야 해?",  # 기대 1위: 10번 줄
]


def cosine(a: list[float], b: list[float]) -> float:
    """코사인 유사도 = 두 벡터 내적 / (길이 곱). 방향이 같을수록 1에 가깝다."""
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def category_of(line: int) -> str:
    """명세 규칙: 줄 번호로 카테고리를 정한다."""
    if line <= 3:
        return "pet"
    if line <= 6:
        return "finance"
    if line <= 8:
        return "food"
    return "fitness"


def print_results(results: list[tuple[Document, float]]) -> None:
    for doc, score in results:
        m = doc.metadata
        print(f"  {score:.4f} | line {m['line']:>2} | {m['category']:<7} | {doc.page_content}")


def main() -> None:
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    sentences = DATA_PATH.read_text(encoding="utf-8").splitlines()
    sentences = [s.strip() for s in sentences if s.strip()]

    # 1. 임베딩 1개: 문장 길이와 상관없이 항상 같은 차원의 벡터가 나온다.
    print("=== 1. 임베딩 1개 ===")
    base = "고양이는 귀엽다"
    v = emb.embed_query(base)
    print(f"'{base}' → 차원 {len(v)}, 앞 5개 {[round(x, 4) for x in v[:5]]}")

    # 2. 유사도 직접 계산: 단어가 겹치는지가 아니라 의미가 가까운지가 점수를 좌우하는지 본다.
    print("\n=== 2. 코사인 유사도 직접 계산 ===")
    for other, label in [
        ("반려묘는 사랑스럽다", "의미 유사, 단어 다름"),
        ("고양이 사료 가격이 올랐다", "단어 겹침, 의미 다름"),
        ("기준금리가 인상되었다", "무관"),
    ]:
        print(f"  {cosine(v, emb.embed_query(other)):.4f}  '{base}' vs '{other}' ({label})")

    # 3. 수동 검색: 벡터 저장소 없이 "전부 임베딩 → 질문과 유사도 → 정렬"을 손으로 한다.
    print("\n=== 3. 수동 검색 (numpy) ===")
    doc_vecs = emb.embed_documents(sentences)  # 배치 임베딩: 요청 한 번에 여러 문장
    q_vec = emb.embed_query(QUESTIONS[0])
    scores = [cosine(q_vec, dv) for dv in doc_vecs]
    manual_top = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)[:TOP_K]
    print(f"Q: {QUESTIONS[0]}")
    for i in manual_top:
        print(f"  {scores[i]:.4f} | line {i + 1:>2} | {sentences[i]}")
    manual_lines = [i + 1 for i in manual_top]

    # 4. 벡터 저장소: 3단계의 저장·유사도·정렬을 저장소가 대신한다.
    #    from_documents가 내부에서 embed_documents를 호출해 벡터를 만들어 보관한다.
    print("\n=== 4. InMemoryVectorStore 검색 ===")
    docs = [
        Document(page_content=s, metadata={"line": n, "category": category_of(n)})
        for n, s in enumerate(sentences, start=1)
    ]
    store = InMemoryVectorStore.from_documents(docs, emb)
    store_lines = None
    for q in QUESTIONS:
        # InMemoryVectorStore의 점수는 코사인 유사도(클수록 가까움). 저장소마다 거리일 수도 있으니 주의.
        results = store.similarity_search_with_score(q, k=TOP_K)
        print(f"Q: {q}")
        print_results(results)
        if store_lines is None:
            store_lines = [d.metadata["line"] for d, _ in results]
    print(f"질문1 순위 수동 {manual_lines} vs 저장소 {store_lines} → 같음: {manual_lines == store_lines}")

    # 5. 메타데이터 필터: InMemoryVectorStore는 dict 필터 대신 Document → bool 함수를 받는다.
    print("\n=== 5. 메타데이터 필터 (category=finance) ===")
    fq = "돈을 불리는 방법"
    print(f"Q: {fq}")
    print_results(
        store.similarity_search_with_score(
            fq, k=TOP_K, filter=lambda d: d.metadata["category"] == "finance"
        )
    )

    # 6. 저장·로드: 벡터까지 JSON으로 저장하므로 다시 불러올 때 문서를 재임베딩하지 않는다.
    #    (질문은 새로 들어오므로 질문 임베딩 1회는 여전히 필요하다.)
    print("\n=== 6. 저장 후 다시 불러와 검색 ===")
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    path = STORAGE_DIR / "vectorstore.json"
    store.dump(str(path))
    loaded = InMemoryVectorStore.load(str(path), emb)
    print(f"저장 위치: {path}")
    reloaded = loaded.similarity_search_with_score(QUESTIONS[0], k=TOP_K)
    print_results(reloaded)
    reloaded_lines = [d.metadata["line"] for d, _ in reloaded]
    print(f"저장 전 {store_lines} vs 로드 후 {reloaded_lines} → 같음: {store_lines == reloaded_lines}")


if __name__ == "__main__":
    main()
