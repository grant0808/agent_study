"""
[주제] 벡터 DB 벤치마크 — FAISS, Chroma, Qdrant(로컬), LanceDB 원시 클라이언트 (shared)

학습 목표
- 같은 벡터로 DB별 인덱싱 시간, 검색 지연(p50/p95), recall@10을 재는 방법을 익힌다.
- 측정할 때의 주의: 임베딩 시간 분리, 워밍업, 질문 여러 개 반복 후 분위수로 보기.
- 이 결과가 langchain/·llamaindex/ 래퍼 측정의 기준선(래퍼 오버헤드 = 래퍼 결과 - 이 결과)이 된다.

핵심 개념
- 임베딩 분리: 벡터는 bench_data.make_data가 미리 만든다. 임베딩 모델 호출이 끼면 DB 차이가 묻힌다.
- 워밍업: 첫 몇 번의 검색은 파일 로딩·캐시·JIT 때문에 느리다. 10회 버리고 잰다.
- p50/p95: 평균은 튀는 값 하나에 흔들린다. 중앙값(p50)은 보통 속도, p95는 "느릴 때" 속도다.
- recall@10: 근사 검색 top-10 중 정답(전수 내적 top-10)과 겹치는 비율.

DB별 검색 방식(같은 "벡터 DB"라도 알고리즘이 다르다는 점이 결과 해석의 핵심)
- FAISS: IndexHNSWFlat(M=32, efSearch=64). 라이브러리라 저장·ID·필터는 직접 관리해야 한다.
- Chroma: 로컬 persistent, 기본 HNSW(공간만 ip로 지정). 기본값 ef_search=100, max_neighbors=16.
- Qdrant 로컬 모드: QdrantClient(path=...)는 서버 없이 파이썬으로 돌며 HNSW 없이 전수 비교한다.
  그래서 recall은 1.0에 가깝고 지연은 N에 비례한다. 서버 모드와 숫자가 크게 다르다.
- LanceDB: 인덱스를 만들지 않으면 전수 비교(flat scan)한다. 이 스크립트는 인덱스를 만들지 않는다.

서버 DB로 확장: Qdrant 서버는 QdrantClient(url="http://localhost:6333"), Chroma 서버는
chromadb.HttpClient(host="localhost", port=8000)로 클라이언트 생성 한 줄만 바꾸면 같은 측정을 쓸 수 있다.

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/08_vector_db_benchmark/shared/main.py   (루트에서)
크기 변경: N=10000 D=64 를 앞에 붙인다.
대응 구현: ../langchain/main.py, ../llamaindex/main.py
"""
import shutil
import time
from pathlib import Path

import chromadb
import faiss
import lancedb
import numpy as np
import pyarrow as pa
from qdrant_client import QdrantClient, models

# bench_data.py는 이 파일과 같은 폴더라 파이썬이 스크립트 폴더를 sys.path에 넣어 주므로 바로 import된다.
from bench_data import D, N, N_QUERIES, TOP_K, make_data, recall_at_k  # noqa: E402

STORAGE = Path("storage/03_database__08_vector_db_benchmark__shared")
WARMUP = 10
HNSW_M, EF_SEARCH = 32, 64


# 각 build_* 함수는 클라이언트·컬렉션·인덱스 객체를 준비하고 (add, search) 두 함수를 돌려준다.
# - add(): 벡터 전체를 넣는다. 인덱싱 시간은 이 호출만 잰다(준비 단계는 시간 밖, 래퍼 구현과 같은 기준).
# - search(q): 질문 벡터 1개 → top-10 정수 ID 목록.

def build_faiss(vectors: np.ndarray):
    index = faiss.IndexHNSWFlat(D, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efSearch = EF_SEARCH

    def add() -> None:
        index.add(vectors)  # HNSW는 train 없이 add하면서 그래프를 만든다. ID는 add 순서(0..N-1)

    def search(q: np.ndarray) -> list[int]:
        _, ids = index.search(q.reshape(1, -1), TOP_K)
        return ids[0].tolist()
    return add, search


def build_chroma(vectors: np.ndarray):
    client = chromadb.PersistentClient(path=str(STORAGE / "chroma"))
    # embedding_function=None: 벡터를 직접 넣으므로 기본 임베딩 모델(ONNX)을 내려받지 않게 한다.
    col = client.create_collection(
        "bench", configuration={"hnsw": {"space": "ip"}}, embedding_function=None
    )
    # Chroma는 한 번에 넣을 수 있는 개수 제한이 있어 나눠 넣는다.
    step = client.get_max_batch_size()

    def add() -> None:
        for s in range(0, len(vectors), step):
            part = vectors[s:s + step]
            col.add(ids=[str(i) for i in range(s, s + len(part))], embeddings=part)

    def search(q: np.ndarray) -> list[int]:
        # include=[]: 문서·메타데이터를 안 읽어 순수 검색 시간에 가깝게 한다(ID는 항상 돌려준다).
        res = col.query(query_embeddings=[q], n_results=TOP_K, include=[])
        return [int(i) for i in res["ids"][0]]  # Chroma ID는 문자열이라 정수로 되돌린다
    return add, search


def build_qdrant(vectors: np.ndarray):
    client = QdrantClient(path=str(STORAGE / "qdrant"))  # 로컬 모드: 서버 없이 파일에 저장
    client.create_collection(
        "bench", vectors_config=models.VectorParams(size=D, distance=models.Distance.DOT)
    )

    def add() -> None:
        client.upload_collection("bench", vectors=vectors, ids=range(len(vectors)), batch_size=256)

    def search(q: np.ndarray) -> list[int]:
        res = client.query_points("bench", query=q, limit=TOP_K, with_payload=False)
        return [p.id for p in res.points]
    return add, search


def build_lancedb(vectors: np.ndarray):
    db = lancedb.connect(STORAGE / "lancedb")
    # 행 dict 2만 개 대신 Arrow 표로 한 번에 넘긴다. vector 열은 길이 D 고정 리스트여야 벡터 열로 인식된다.
    table = pa.table({
        "id": pa.array(np.arange(len(vectors))),
        "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), D),
    })
    # 빈 표를 스키마로 먼저 만들어 두고, add()에서 데이터만 넣는다(표 생성은 인덱싱 시간 밖).
    tbl = db.create_table("bench", schema=table.schema)

    def add() -> None:
        tbl.add(table)

    def search(q: np.ndarray) -> list[int]:
        rows = tbl.search(q).distance_type("dot").limit(TOP_K).select(["id"]).to_list()
        return [r["id"] for r in rows]
    return add, search


def measure(name: str, build, vectors: np.ndarray, queries: np.ndarray, truth: np.ndarray) -> tuple:
    """인덱싱 시간, 워밍업 후 질문별 지연 p50·p95(ms), recall@10."""
    add, search = build(vectors)  # 준비 단계(클라이언트·컬렉션 생성)는 시간 밖
    t0 = time.perf_counter()
    add()
    build_s = time.perf_counter() - t0

    for q in queries[:WARMUP]:  # 결과는 버린다. 캐시·지연 로딩을 미리 끝내기 위함
        search(q)

    found, lat_ms = [], []
    for q in queries:  # 배치 검색 대신 한 개씩: 실제 서비스에서 질문 하나를 받는 상황의 지연을 잰다
        t = time.perf_counter()
        found.append(search(q))
        lat_ms.append((time.perf_counter() - t) * 1000)

    p50, p95 = np.percentile(lat_ms, [50, 95])
    r = recall_at_k(found, truth)
    print(f"[{name}] 인덱싱 {build_s:.2f}s, p50 {p50:.3f}ms, p95 {p95:.3f}ms, recall@10={r:.3f}")
    return name, build_s, p50, p95, r


def main() -> None:
    print(f"[데이터] N={N}, d={D}, 질문 {N_QUERIES}개 생성 중 ... (임베딩 모델 없이 합성 벡터)")
    vectors, queries, truth = make_data()

    shutil.rmtree(STORAGE, ignore_errors=True)  # 이전 실행 데이터가 섞이지 않게 매번 새로 만든다
    STORAGE.mkdir(parents=True)

    rows = [
        measure("FAISS", build_faiss, vectors, queries, truth),
        measure("Chroma", build_chroma, vectors, queries, truth),
        measure("Qdrant", build_qdrant, vectors, queries, truth),
        measure("LanceDB", build_lancedb, vectors, queries, truth),
    ]

    # langchain/·llamaindex/도 같은 형식으로 출력해 줄 단위로 비교한다.
    print(f"\n[요약] shared(원시 클라이언트), N={N}, d={D}, 질문 {N_QUERIES}개, 워밍업 {WARMUP}회")
    print(f"{'DB':<10} {'인덱싱(s)':>10} {'p50(ms)':>9} {'p95(ms)':>9} {'recall@10':>10}")
    for name, index_s, p50, p95, recall in rows:
        print(f"{name:<10} {index_s:>10.2f} {p50:>9.3f} {p95:>9.3f} {recall:>10.3f}")

    # 결과 해석 포인트
    # - recall이 1.0에 가까운 DB(Qdrant 로컬, LanceDB 무인덱스)는 전수 비교라서다. 빠르다/정확하다를 비교하기 전에
    #   "어떤 알고리즘으로 찾았나"부터 맞춰야 공정하다.
    # - FAISS는 프로세스 안 C++ 호출이라 가장 빠른 편이다. DB들은 ID 변환·직렬화·저장 계층 비용이 더해진다.
    # - 인덱싱 시간(add만)에는 HNSW 그래프 생성과 디스크 기록이 함께 들어 있다. 클라이언트·컬렉션 생성은 빠져 있다.


if __name__ == "__main__":
    main()
