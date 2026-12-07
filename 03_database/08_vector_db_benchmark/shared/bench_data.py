"""벤치마크용 합성 벡터와 정답(top-10). shared·langchain·llamaindex 구현이 모두 import해 같은 데이터를 쓴다.

실제 임베딩처럼 군집 구조가 있도록 가우시안 군집에서 뽑고, 정규화해 내적 = 코사인 유사도가 되게 한다.
임베딩 모델 호출이 측정에 섞이지 않도록 Ollama를 쓰지 않는다.
"""
import os

import numpy as np

N = int(os.getenv("N", "20000"))      # 저장할 벡터 수
D = int(os.getenv("D", "128"))        # 차원
N_QUERIES = int(os.getenv("N_QUERIES", "200"))
N_CLUSTERS = 50
SEED = 42
TOP_K = 10


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def make_data(n: int = N, d: int = D, n_queries: int = N_QUERIES):
    """(벡터, 질문 벡터, 정답 top-10 인덱스)를 float32로 돌려준다. 같은 인자면 항상 같은 값."""
    rng = np.random.default_rng(SEED)
    centers = rng.normal(size=(N_CLUSTERS, d))
    labels = rng.integers(0, N_CLUSTERS, size=n + n_queries)
    points = centers[labels] + rng.normal(scale=0.5, size=(n + n_queries, d))
    points = _normalize(points).astype("float32")
    vectors, queries = points[:n], points[n:]
    # 정답: 전수 내적 후 상위 10개. N이 수만 개 수준이라 한 번에 행렬곱해도 메모리에 충분하다.
    scores = queries @ vectors.T
    truth = np.argsort(-scores, axis=1)[:, :TOP_K]
    return vectors, queries, truth


def recall_at_k(found: list[list[int]], truth: np.ndarray, k: int = TOP_K) -> float:
    """근사 결과와 정답 top-k의 교집합 비율 평균."""
    return float(np.mean([len(set(f[:k]) & set(t[:k])) / k for f, t in zip(found, truth)]))


if __name__ == "__main__":
    v, q, t = make_data(n=2000, d=16, n_queries=5)
    assert v.shape == (2000, 16) and q.shape == (5, 16) and t.shape == (5, TOP_K)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert recall_at_k(t.tolist(), t) == 1.0          # 정답끼리는 recall 1
    v2, _, _ = make_data(n=2000, d=16, n_queries=5)
    assert np.array_equal(v, v2)                       # 시드 고정 → 재현
    print("bench_data self-check ok")
