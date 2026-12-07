"""
[주제] 벡터 인덱스 알고리즘 — Flat, IVF, HNSW, PQ (FAISS 직접 사용, shared)

학습 목표
- Flat(전수 비교), IVF(군집 후 일부만 탐색), HNSW(그래프 탐색), PQ(벡터 압축)의 원리를 이해한다.
- 파라미터(nprobe, efSearch, m)를 바꾸며 속도·메모리·recall@10 트레이드오프를 숫자로 본다.

핵심 개념
- Flat: 모든 벡터와 내적을 계산한다. 느리지만 항상 정확하다 → 정답(기준)으로 쓴다.
- IVF(Inverted File): k-means로 공간을 nlist개 칸으로 나누고, 질문과 가까운 nprobe개 칸만 뒤진다.
- HNSW(Hierarchical Navigable Small World): 이웃끼리 잇는 다층 그래프를 만들어 탐욕적으로 따라간다.
  M = 노드당 이웃 수(그래프 밀도), efSearch = 검색 중 유지하는 후보 수(클수록 정확·느림).
- PQ(Product Quantization): 벡터를 m개 조각으로 나눠 조각마다 2^nbits개 대표값 중 하나의 번호로 저장한다.
  d=128 float32(512바이트) → m=16, nbits=8이면 16바이트. 거리는 근사가 된다.

왜 shared인가: LangChain·LlamaIndex의 FAISS 통합은 인덱스 종류를 감싸 둘 뿐 알고리즘 자체는 FAISS가 한다.
그래서 이 주제는 FAISS를 직접 써서 알고리즘만 본다.

데이터: 08_vector_db_benchmark/shared/bench_data.py의 make_data를 재사용한다
(가우시안 군집 50개, 시드 42, 정규화 → 내적 = 코사인). 임베딩 모델(Ollama)은 쓰지 않는다.

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/01_index_algorithms/shared/main.py   (루트에서)
크기 변경: N=10000 D=64 를 앞에 붙인다.
"""
import os
import sys
import time
from pathlib import Path

import faiss
import numpy as np

# 같은 데이터·같은 recall 계산을 쓰려고 벤치마크 주제의 모듈을 가져온다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "08_vector_db_benchmark" / "shared"))
from bench_data import TOP_K, make_data, recall_at_k  # noqa: E402

N = int(os.getenv("N", "50000"))
D = int(os.getenv("D", "128"))
N_QUERIES = 200

NLIST = 256            # IVF 칸(군집) 수. 보통 sqrt(N) ~ 4*sqrt(N)
HNSW_M = 32
PQ_M, PQ_NBITS = 16, 8  # D가 PQ_M으로 나누어떨어져야 한다


def index_bytes_per_vector(index: faiss.Index, n: int) -> float:
    """인덱스를 직렬화한 크기 / 벡터 수. 이론값 대신 실제 저장 크기(ID·그래프 링크·코드북 포함)를 잰다."""
    return faiss.serialize_index(index).size / n


def timed_search(index: faiss.Index, queries: np.ndarray) -> tuple[np.ndarray, float]:
    """top-10 검색 결과와 질문당 평균 ms를 돌려준다. 200개를 한 번에 넣어 배치 검색한다."""
    t0 = time.perf_counter()
    _, ids = index.search(queries, TOP_K)
    ms = (time.perf_counter() - t0) * 1000 / len(queries)
    return ids, ms


def main() -> None:
    print(f"[데이터] N={N}, d={D}, 질문 {N_QUERIES}개 생성 중 ...")
    vectors, queries, _ = make_data(n=N, d=D, n_queries=N_QUERIES)
    rows = []  # (인덱스, 파라미터, 생성 s, 질문당 ms, recall@10, 벡터당 바이트)

    # 1) [정답] Flat — 전수 내적. 이 결과를 recall의 기준으로 삼는다.
    t0 = time.perf_counter()
    flat = faiss.IndexFlatIP(D)   # IP = inner product. 정규화된 벡터라 코사인과 같다.
    flat.add(vectors)
    build = time.perf_counter() - t0
    truth, ms = timed_search(flat, queries)
    flat_bytes = index_bytes_per_vector(flat, N)
    print(f"\n[1. Flat] 생성 {build:.2f}s, 질문당 {ms:.3f}ms, 벡터당 {flat_bytes:.0f}B (이론 4*d={4 * D})")
    rows.append(("Flat", "-", build, ms, 1.0, flat_bytes))

    # 2) [IVF] 먼저 k-means로 NLIST개 중심을 학습(train)한 뒤 각 벡터를 가장 가까운 칸에 넣는다(add).
    #    quantizer는 "질문이 어느 칸에 가까운가"를 고르는 작은 Flat 인덱스다.
    t0 = time.perf_counter()
    quantizer = faiss.IndexFlatIP(D)
    ivf = faiss.IndexIVFFlat(quantizer, D, NLIST, faiss.METRIC_INNER_PRODUCT)
    ivf.train(vectors)
    ivf.add(vectors)
    build = time.perf_counter() - t0
    ivf_bytes = index_bytes_per_vector(ivf, N)
    print(f"\n[2. IVFFlat nlist={NLIST}] 생성(train+add) {build:.2f}s, 벡터당 {ivf_bytes:.0f}B")
    for nprobe in (1, 4, 16, 64):
        ivf.nprobe = nprobe  # 뒤질 칸 수. 늘리면 정답을 놓칠 확률↓, 비교할 벡터 수↑
        ids, ms = timed_search(ivf, queries)
        r = recall_at_k(ids.tolist(), truth)
        print(f"  nprobe={nprobe:>3}: 질문당 {ms:.3f}ms, recall@10={r:.3f}")
        rows.append(("IVFFlat", f"nlist={NLIST},nprobe={nprobe}", build, ms, r, ivf_bytes))

    # 3) [HNSW] 학습(train) 단계가 없고 add하면서 그래프를 만든다. 생성이 IVF보다 느린 대신 검색이 빠르다.
    t0 = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(D, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 40  # FAISS 기본값을 명시. 그래프를 만들 때의 후보 수(명세에 없음)
    hnsw.add(vectors)
    build = time.perf_counter() - t0
    hnsw_bytes = index_bytes_per_vector(hnsw, N)
    print(f"\n[3. HNSWFlat M={HNSW_M}] 생성 {build:.2f}s, 벡터당 {hnsw_bytes:.0f}B (원본 + 이웃 링크)")
    for ef in (16, 64, 256):
        hnsw.hnsw.efSearch = ef
        ids, ms = timed_search(hnsw, queries)
        r = recall_at_k(ids.tolist(), truth)
        print(f"  efSearch={ef:>3}: 질문당 {ms:.3f}ms, recall@10={r:.3f}")
        rows.append(("HNSWFlat", f"M={HNSW_M},efSearch={ef}", build, ms, r, hnsw_bytes))

    # 4) [PQ] IVF로 칸을 고르고, 칸 안의 벡터는 원본 대신 PQ 코드(m바이트)로 저장한다.
    #    train이 k-means(칸) + 조각별 k-means(코드북) 두 가지를 학습한다.
    t0 = time.perf_counter()
    pq_quantizer = faiss.IndexFlatIP(D)
    ivfpq = faiss.IndexIVFPQ(pq_quantizer, D, NLIST, PQ_M, PQ_NBITS, faiss.METRIC_INNER_PRODUCT)
    ivfpq.train(vectors)
    ivfpq.add(vectors)
    build = time.perf_counter() - t0
    ivfpq.nprobe = 16
    ids, ms = timed_search(ivfpq, queries)
    r = recall_at_k(ids.tolist(), truth)
    pq_bytes = index_bytes_per_vector(ivfpq, N)
    print(f"\n[4. IVFPQ nlist={NLIST}, m={PQ_M}, nbits={PQ_NBITS}, nprobe=16] 생성 {build:.2f}s")
    print(f"  질문당 {ms:.3f}ms, recall@10={r:.3f}")
    print(f"  벡터 코드 크기: Flat 4*d={4 * D}B vs PQ m*nbits/8={PQ_M * PQ_NBITS // 8}B "
          f"(실측 벡터당 {pq_bytes:.1f}B, ID 8B·코드북 포함)")
    rows.append(("IVFPQ", f"nlist={NLIST},m={PQ_M},nbits={PQ_NBITS},nprobe=16", build, ms, r, pq_bytes))

    # 5) [요약]
    print("\n[5. 요약]")
    print(f"{'인덱스':<9} {'파라미터':<36} {'생성s':>7} {'ms/질문':>8} {'recall@10':>9} {'B/벡터':>8}")
    for name, param, b, m, rc, by in rows:
        print(f"{name:<9} {param:<36} {b:>7.2f} {m:>8.3f} {rc:>9.3f} {by:>8.1f}")

    # 결과 해석(언제 무엇을 쓰나)
    # - Flat: 수만 개 이하이거나 정확도가 꼭 필요할 때. 다른 인덱스의 recall 기준으로도 쓴다.
    # - IVFFlat: 생성이 빠르고 메모리는 Flat과 비슷. nprobe 하나로 속도↔정확도를 조절한다.
    #   단 train이 필요해 데이터 분포가 바뀌면 다시 학습해야 한다.
    # - HNSW: 같은 recall에서 검색이 가장 빠른 편이라 대부분의 벡터 DB 기본값. 대신 링크 때문에 메모리가 늘고 생성이 느리다.
    # - IVFPQ: 메모리가 수십 배 줄어 수억 개 규모에 쓴다. 근사 거리라 recall이 낮아지므로
    #   실전에서는 PQ로 후보를 넉넉히 뽑고 원본 벡터로 다시 정렬(re-rank)하는 경우가 많다.


if __name__ == "__main__":
    main()
