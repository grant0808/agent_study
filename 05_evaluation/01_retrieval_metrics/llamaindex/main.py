"""
[주제] 검색 지표 직접 계산 (Hit rate, Recall@k, MRR, nDCG@k) — LlamaIndex

학습 목표
- 질문마다 top 10을 검색하고, 정답 청크 id와 비교해 네 지표를 손으로(shared 함수로) 계산한다.
- k=1,3,5,10으로 늘릴 때 지표가 어떻게 변하는지 본다(Hit·Recall은 k가 커질수록 줄지 않는다).
- LlamaIndex 내장 RetrieverEvaluator의 값이 직접 계산과 같은지 k=5에서 나란히 대조한다.

핵심 개념
- TextNode: LlamaIndex의 청크 단위(본문 + metadata + id). id_를 청크 id로 지정해야
  검색 결과의 node_id를 정답 id(gold_ids)와 바로 비교할 수 있다.
- RetrieverEvaluator: 검색기 하나와 지표 이름 목록을 받아 `evaluate(query, expected_ids)`로
  검색 → 지표 계산을 한 번에 한다. 지표는 검색기가 돌려준 전체 목록(여기서는 top 5)에 대해 계산된다.
  즉 "k"는 지표가 아니라 검색기의 similarity_top_k가 정한다.

설치본(llama-index-core 0.14.26) 지표 정의를 소스로 확인한 결과 — shared와 비교
- hit_rate: 기본(use_granular_hit_rate=False)은 "하나라도 맞으면 1". shared hit_rate와 같다.
- recall: |검색 ∩ 정답| / |정답| (set 기준). shared recall_at_k와 같다.
- mrr: 기본(use_granular_mrr=False)은 첫 정답 순위의 역수. shared mrr와 같다.
  (granular=True면 "맞힌 모든 정답의 역순위 평균"이라 다른 값이 나온다. 여기서는 기본값을 쓴다.)
- ndcg: 이진 관련도, DCG = Σ 1/log2(i+1)(i는 1부터)로 shared와 같다. 다만 IDCG가
  len(expected_ids)개 정답이 맨 앞인 경우라 k로 자르지 않는다(shared는 min(len(gold), k)).
  정답이 k보다 많으면 LlamaIndex 값이 더 작아진다. 이 평가셋은 정답이 최대 2개, k=5라 같은 값이어야 한다.
- 모든 내장 지표는 expected_ids나 retrieved_ids가 비면 ValueError를 낸다(shared는 0을 돌려준다).

실행 미검증(사용자 결정으로 실행하지 않음): py_compile·import 확인까지만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/01_retrieval_metrics/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.evaluation import RetrieverEvaluator
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding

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
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")  # 이 주제는 LLM을 쓰지 않는다(공통 템플릿 유지)
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

TOP_K_MAX = 10
KS = [1, 3, 5, 10]
EVALUATOR_K = 5  # RetrieverEvaluator 대조용 검색기의 top_k
# 설치본 METRIC_REGISTRY에서 shared 네 지표에 대응하는 이름(precision, ap, cohere_rerank_relevancy도 있다)
METRIC_NAMES = ["hit_rate", "recall", "mrr", "ndcg"]


def to_nodes(chunks: list[dict]) -> list[TextNode]:
    """shared 청크(dict)를 TextNode로 바꾼다. id_를 청크 id로 지정해 정답 비교가 가능하게 한다."""
    nodes = []
    for c in chunks:
        metadata = {"id": c["id"], "source": c["source"], "section": c["section"]}
        nodes.append(TextNode(
            id_=c["id"],
            text=c["text"],
            metadata=metadata,
            # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다. LangChain과 같게 본문만 임베딩한다.
            excluded_embed_metadata_keys=list(metadata),
            excluded_llm_metadata_keys=list(metadata),
        ))
    return nodes


def main() -> None:
    Settings.llm = None  # 검색만 평가하므로 LLM 불필요(기본값 OpenAI 키 오류 방지)
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 1) 청크 → TextNode → 인메모리 벡터 인덱스(기본 SimpleVectorStore, 코사인 유사도)
    chunks = [c for path in MAIN_CORPUS for c in split_into_chunks(path)]
    print(f"청크 {len(chunks)}개")
    index = VectorStoreIndex(to_nodes(chunks))
    retriever = index.as_retriever(similarity_top_k=TOP_K_MAX)

    # 2) 질문마다 top 10 검색, 검색 id와 정답 id 출력
    runs = []  # (item, retrieved_ids, gold)
    print("\n=== 질문별 검색 결과 (top 10) ===")
    for item in EVAL_SET:
        gold = gold_ids(chunks, item)
        # 내장 평가기는 정답이 비면 ValueError를 낸다. 평가셋 구절이 문서에서 바뀌었는지 먼저 확인한다.
        assert gold, f"정답 청크 없음: {item['gold_substrings']}"
        retrieved = [n.node.node_id for n in retriever.retrieve(item["question"])]
        runs.append((item, retrieved, gold))
        print(f"\nQ: {item['question']}")
        print(f"  검색: {retrieved}")
        print(f"  정답: {gold}")

    # 3) k별 네 지표(질문 평균). MRR 열은 mrr(retrieved[:k], gold) = MRR@k (두 구현 공통 결정)
    print("\n=== k별 지표 (질문 평균, shared 함수) ===")
    print(f"{'k':>3} | {'Hit':>6} | {'Recall':>6} | {'MRR@k':>6} | {'nDCG':>6}")
    n = len(runs)
    for k in KS:
        hit = sum(hit_rate(r, g, k) for _, r, g in runs) / n
        rec = sum(recall_at_k(r, g, k) for _, r, g in runs) / n
        rr = sum(mrr(r[:k], g) for _, r, g in runs) / n
        nd = sum(ndcg_at_k(r, g, k) for _, r, g in runs) / n
        print(f"{k:>3} | {hit:6.3f} | {rec:6.3f} | {rr:6.3f} | {nd:6.3f}")

    # 4) 내장 RetrieverEvaluator(top 5 검색기) vs shared 계산(top 10의 앞 5개, k=5)
    evaluator = RetrieverEvaluator.from_metric_names(
        METRIC_NAMES, retriever=index.as_retriever(similarity_top_k=EVALUATOR_K)
    )
    print(f"\n=== RetrieverEvaluator 대조 (k={EVALUATOR_K}, 내장 / shared) ===")
    sums = {name: [0.0, 0.0] for name in METRIC_NAMES}
    for item, retrieved, gold in runs:
        result = evaluator.evaluate(query=item["question"], expected_ids=gold)
        k = EVALUATOR_K
        ours = {
            "hit_rate": hit_rate(retrieved, gold, k),
            "recall": recall_at_k(retrieved, gold, k),
            "mrr": mrr(retrieved[:k], gold),
            "ndcg": ndcg_at_k(retrieved, gold, k),
        }
        builtin = result.metric_vals_dict
        # 같은 인덱스·같은 질문이면 top 5는 top 10의 앞 5개와 같아야 한다. 다르면 값 차이의 원인이 검색 쪽이다.
        same = "같음" if result.retrieved_ids == retrieved[:k] else f"다름 {result.retrieved_ids}"
        print(f"\nQ: {item['question']}  (검색 목록 {same})")
        for name in METRIC_NAMES:
            sums[name][0] += builtin[name]
            sums[name][1] += ours[name]
            print(f"  {name:>8}: {builtin[name]:.3f} / {ours[name]:.3f}")

    print("\n--- 평균 (내장 / shared) ---")
    for name, (b, o) in sums.items():
        mark = "" if abs(b - o) < 1e-9 else "  <- 정의 차이 확인"
        print(f"  {name:>8}: {b / n:.3f} / {o / n:.3f}{mark}")


if __name__ == "__main__":
    main()
