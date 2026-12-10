"""
[주제] 검색 지표 직접 계산(Hit rate, Recall@k, MRR, nDCG@k) — LangChain

학습 목표
- 같은 질문 세트(EVAL_SET 8개)로 벡터 검색을 평가하고, 지표 정의를 손계산 함수로 익힌다.
- k(1,3,5,10)가 커질 때 지표가 어떻게 변하는지 표로 본다.
  Hit rate·Recall은 k가 커질수록 줄지 않고, MRR@k·nDCG@k는 정답 "순위"까지 반영한다.

핵심 개념
- Document: 본문(page_content)과 metadata를 가진 LangChain의 기본 데이터 단위.
- InMemoryVectorStore: 설치 없는 인메모리 벡터 저장소. 점수는 코사인 유사도(클수록 가깝다).
- 정답(gold) 청크: shared의 gold_ids()가 "정답 구절을 포함한 청크"로 정한다.
- LangChain에는 검색 지표(hit rate, MRR, nDCG)를 계산하는 내장 평가기가 없다.
  그래서 지표는 모두 shared/eval_common.py의 순수 파이썬 함수로 계산한다.
  (LlamaIndex는 RetrieverEvaluator가 내장돼 있어 ../llamaindex/main.py에서 직접 계산과 대조한다.)

실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/01_retrieval_metrics/langchain/main.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

# 같은 주제의 shared 모듈(청크 규칙, 평가셋, 지표 함수)을 파일 위치 기준으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from eval_common import (  # noqa: E402
    EVAL_SET,
    MAIN_CORPUS,
    gold_ids,
    hit_rate,
    mrr,
    ndcg_at_k,
    recall_at_k,
    split_into_chunks,
)

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# LLM은 이 주제에서 쓰지 않는다(검색만 평가). 공통 규칙대로 이름만 읽어 둔다.
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

TOP_K_MAX = 10
KS = [1, 3, 5, 10]


def main() -> None:
    # 1) 청크 → Document, 벡터 인덱스. 청크는 shared가 dict로 만들고, 여기서 Document로 바꾼다.
    print("=== 1) 청크 → Document, 벡터 인덱스(bge-m3) ===")
    chunks = [c for path in MAIN_CORPUS for c in split_into_chunks(path)]
    docs = [
        Document(page_content=c["text"],  # 본문만 임베딩된다(metadata는 임베딩에 섞이지 않음).
                 metadata={"id": c["id"], "source": c["source"], "section": c["section"]})
        for c in chunks
    ]
    vector_store = InMemoryVectorStore(embedding=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL))
    # ids를 청크 id로 지정해 두면 검색 결과의 id가 곧 평가용 id가 된다.
    vector_store.add_documents(docs, ids=[c["id"] for c in chunks])
    print(f"청크 개수: {len(chunks)} (임베딩 모델: {EMBED_MODEL})")

    # 2) 질문마다 top 10 검색. 한 번만 검색해 두고 k=1,3,5,10은 앞에서 잘라 쓴다
    #    (top k는 top 10의 앞 k개와 같으므로 검색을 k마다 다시 할 필요가 없다).
    print(f"\n=== 2) 질문별 검색(top {TOP_K_MAX})과 정답 id ===")
    runs: list[tuple[list[str], list[str]]] = []  # (retrieved ids, gold ids)
    for item in EVAL_SET:
        results = vector_store.similarity_search_with_score(item["question"], k=TOP_K_MAX)
        retrieved = [doc.metadata["id"] for doc, _ in results]
        gold = gold_ids(chunks, item)
        runs.append((retrieved, gold))
        print(f"\n질문: {item['question']}")
        print(f"  정답 id: {gold}")
        for rank, (doc, score) in enumerate(results, start=1):
            mark = "*" if doc.metadata["id"] in gold else " "  # *: 정답 청크
            print(f"  {rank:2d}.{mark} {doc.metadata['id']} | score={score:.4f} (cosine)")

    # 3) k별 지표(질문 평균). MRR 열은 mrr(retrieved[:k], gold), 즉 MRR@k다
    #    (k 밖의 정답은 0으로 친다. 두 구현이 같은 방식을 쓴다).
    print(f"\n=== 3) k별 지표(질문 {len(runs)}개 평균) ===")
    print(f"{'k':>3} | {'HitRate':>7} | {'Recall':>7} | {'MRR@k':>7} | {'nDCG':>7}")
    for k in KS:
        n = len(runs)
        hr = sum(hit_rate(r, g, k) for r, g in runs) / n
        rc = sum(recall_at_k(r, g, k) for r, g in runs) / n
        rr = sum(mrr(r[:k], g) for r, g in runs) / n
        nd = sum(ndcg_at_k(r, g, k) for r, g in runs) / n
        print(f"{k:>3} | {hr:7.3f} | {rc:7.3f} | {rr:7.3f} | {nd:7.3f}")
    # 4) LangChain은 여기서 끝. 내장 평가기와의 대조는 LlamaIndex 구현에서만 한다.


if __name__ == "__main__":
    main()
