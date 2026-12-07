"""
[주제] 벡터 DB 벤치마크(FAISS, Chroma, Qdrant 로컬, LanceDB) — LlamaIndex 래퍼

학습 목표
- 같은 합성 벡터(shared/bench_data.py)로 DB 4종의 인덱싱 시간, 검색 지연(p50/p95), recall@10을 잰다.
- shared/main.py(원시 클라이언트) 결과와 표를 맞대어, LlamaIndex VectorStore 래퍼가 더하는 오버헤드를 본다.

핵심 개념
- VectorStore: LlamaIndex가 벡터 DB를 감싸는 공통 인터페이스. add(nodes)로 넣고 query(VectorStoreQuery)로 찾는다.
  VectorStoreIndex·Retriever를 거치지 않고 이 층을 직접 부르는 이유: 측정 대상을 "래퍼 한 겹"으로 좁히기 위해서다.
- TextNode: LlamaIndex의 저장 단위. embedding을 미리 채워 넣으면 임베딩 모델을 부르지 않는다.
- VectorStoreQuery(query_embedding=...): 질문 벡터로 바로 검색 → 측정에 임베딩 시간이 섞이지 않는다.
- 측정 주의: 임베딩은 bench_data에서 미리 계산(합성 벡터), 워밍업 10회 후 질문 200개를 1개씩 재서 p50·p95를 낸다.
- DB 설정(shared와 같게, 거리 = 내적): FAISS HNSW(M=32, efSearch=64, 내적), Chroma HNSW(space=ip),
  Qdrant 로컬(Distance.DOT, 전수 탐색), LanceDB(인덱스 없음 → 전수 탐색. 래퍼에 거리 인자가 없어 l2).
  벡터가 정규화돼 있어 전수 탐색이면 l2와 내적의 순위가 같다.
- 인덱싱 시간 = add 호출만. 클라이언트·컬렉션·인덱스 객체 생성은 시간 밖에서 미리 한다.
- 래퍼 오버헤드가 생기는 곳(코드를 읽으며 확인한 것):
  FAISS → 노드를 1개씩 index.add(배치가 아님). Chroma·Qdrant·LanceDB → 노드마다 직렬화한 노드 JSON(_node_content)을
  메타데이터로 함께 저장하고, 검색 결과를 다시 TextNode로 되살린다. Qdrant → 64개씩 끊어 upsert(batch_size 기본값).

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 03_database/08_vector_db_benchmark/llamaindex/main.py
      (크기 바꾸기: N=5000 D=64 를 앞에 붙인다)
대응 구현: ../shared/main.py(원시 클라이언트), ../langchain/main.py
"""
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

import chromadb
import faiss
import numpy as np
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.vector_stores.lancedb import LanceDBVectorStore
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.vector_stores.qdrant.base import DEFAULT_DENSE_VECTOR_NAME
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from bench_data import TOP_K, make_data, recall_at_k  # noqa: E402  (shared와 같은 벡터를 쓰기 위해)

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")  # 이 주제는 LLM을 쓰지 않는다
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 합성 벡터를 쓰므로 호출하지 않는다
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

STORAGE_ROOT = Path("storage/03_database__08_vector_db_benchmark__llamaindex")
COLLECTION = "bench"  # Chroma 컬렉션 / Qdrant 컬렉션 / LanceDB 테이블 이름
HNSW_M = 32
HNSW_EF_SEARCH = 64
WARMUP = 10


# ---------------------------------------------------------------- DB별 VectorStore 만들기
# 각 함수는 (VectorStore, add 한 번에 넣을 노드 수)를 돌려준다. None이면 전부 한 번에 넣는다.
def make_faiss(folder: Path, d: int):
    # 원시 FAISS와 같은 HNSW 설정. 벡터가 정규화돼 있어 내적 = 코사인이다.
    index = faiss.IndexHNSWFlat(d, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efSearch = HNSW_EF_SEARCH
    return FaissVectorStore(faiss_index=index), None


def make_chroma(folder: Path, d: int):
    # 로컬 persistent 모드, HNSW 거리 = 내적(ip, 원시와 같게).
    # embedding_function=None: 벡터를 직접 넣으므로 기본 ONNX 임베딩 객체를 만들지 않는다.
    client = chromadb.PersistentClient(path=str(folder))
    collection = client.get_or_create_collection(
        COLLECTION, configuration={"hnsw": {"space": "ip"}}, embedding_function=None
    )
    # ChromaVectorStore.add는 41,665개 단위로만 끊는데, chromadb는 한 번에 넣을 수 있는 개수
    # (get_max_batch_size, 보통 수천 개)를 따로 제한한다. 래퍼가 맞춰 주지 않아 여기서 끊어 넣는다.
    return ChromaVectorStore(chroma_collection=collection), client.get_max_batch_size()


def make_qdrant(folder: Path, d: int):
    # 로컬 모드: 서버 없이 파일로 저장. 로컬 모드는 HNSW 없이 전수 탐색한다(recall 1.0이 정상).
    # 컬렉션은 원시 클라이언트로 먼저 만든다. 래퍼에 맡기면 첫 add 안에서 Distance.COSINE으로 만들어져
    # (1) 거리가 원시(DOT)와 달라지고 (2) 컬렉션 생성이 인덱싱 시간에 섞인다.
    # 벡터 이름은 래퍼 기본값("text-dense")에 맞춘다. 이름 없는 벡터로 만들면 래퍼가 옛 형식으로 판단한다.
    client = QdrantClient(path=str(folder))
    client.create_collection(
        COLLECTION, vectors_config={DEFAULT_DENSE_VECTOR_NAME: VectorParams(size=d, distance=Distance.DOT)}
    )
    return QdrantVectorStore(collection_name=COLLECTION, client=client), None


def make_lancedb(folder: Path, d: int):
    # 파일 모드. 벡터 인덱스(IVF_PQ 등)를 만들지 않았으므로 전수 탐색이다.
    # 래퍼에 거리 지정 인자가 없어 l2로 검색한다(원시는 dot). 정규화 벡터 + 전수 탐색이라 순위는 같다.
    # 테이블은 래퍼가 첫 add 때 create_table로 만들므로, LanceDB만 테이블 생성이 인덱싱 시간 안에 들어간다.
    return LanceDBVectorStore(uri=str(folder), table_name=COLLECTION, mode="overwrite"), None


DBS = {"FAISS": make_faiss, "Chroma": make_chroma, "Qdrant": make_qdrant, "LanceDB": make_lancedb}


def node_id(i: int) -> str:
    # Qdrant 포인트 id는 정수나 UUID만 받고, 래퍼는 node_id를 그대로 포인트 id로 쓴다.
    # 그래서 모든 DB에서 UUID(int=i)를 쓰고, 결과를 다시 정수 i로 되돌려 정답과 비교한다.
    return str(uuid.UUID(int=i))


def to_index(db: str, result_id: str) -> int:
    # FaissVectorStore는 node_id 대신 FAISS 내부 번호(넣은 순서)를 문자열로 돌려준다.
    return int(result_id) if db == "FAISS" else uuid.UUID(result_id).int


# ---------------------------------------------------------------- 측정
def bench(db: str, nodes: list[TextNode], queries: np.ndarray, truth: np.ndarray, d: int) -> dict:
    folder = STORAGE_ROOT / db.lower()  # 폴더 이름은 소문자(faiss, chroma, ...)
    shutil.rmtree(folder, ignore_errors=True)  # 이전 실행 데이터에 덧붙지 않게 새로 만든다
    folder.mkdir(parents=True, exist_ok=True)
    store, batch = DBS[db](folder, d)

    # 1. 인덱싱: add 전체 시간(노드 만들기는 제외 — 원시 쪽의 배열 준비에 해당)
    batch = batch or len(nodes)
    start = time.perf_counter()
    for i in range(0, len(nodes), batch):
        store.add(nodes[i : i + batch])
    index_sec = time.perf_counter() - start
    if db == "FAISS":
        store.persist(persist_path=str(folder / "faiss.index"))  # FAISS만 메모리 → 파일을 직접 불러야 한다

    q_list = queries.tolist()  # 래퍼는 list[float]를 받는다
    def search(q: list[float]):
        return store.query(VectorStoreQuery(query_embedding=q, similarity_top_k=TOP_K))

    # 2. 워밍업: 첫 검색의 캐시·지연 로딩 비용이 지연 통계에 섞이지 않게 버린다
    for q in q_list[:WARMUP]:
        search(q)

    # 3. 질문별 지연과 결과
    latencies, found = [], []
    for q in q_list:
        start = time.perf_counter()
        result = search(q)
        latencies.append((time.perf_counter() - start) * 1000)
        found.append([to_index(db, x) for x in result.ids])

    return {
        "db": db,
        "index_sec": index_sec,
        "p50": float(np.percentile(latencies, 50)),
        "p95": float(np.percentile(latencies, 95)),
        "recall": recall_at_k(found, truth),
        "first_ids": found[0][:3],
    }


def main() -> None:
    Settings.llm = None  # LLM 불필요. 기본값 OpenAI 키 오류 방지

    vectors, queries, truth = make_data()
    n, d = vectors.shape
    print(f"[데이터] 벡터 {n:,}개 × {d}차원, 질문 {len(queries)}개, 정답 = numpy 전수 내적 top-{TOP_K}")

    # TextNode 만들기는 래퍼를 쓰려면 필요한 준비 단계라 따로 잰다(인덱싱 시간에는 넣지 않음).
    start = time.perf_counter()
    nodes = [TextNode(id_=node_id(i), text=f"v{i}", embedding=v) for i, v in enumerate(vectors.tolist())]
    print(f"[준비] TextNode {len(nodes):,}개 생성: {time.perf_counter() - start:.3f}초 (래퍼 전용 비용)")

    rows = []
    for db in DBS:
        print(f"\n[{db}] add → 워밍업 {WARMUP}회 → 질문 {len(queries)}개 측정 중...")
        row = bench(db, nodes, queries, truth, d)
        print(f"  Q1 상위 3개 = {row['first_ids']}  (정답 {truth[0][:3].tolist()})")
        rows.append(row)

    # 표 형식은 shared·langchain과 같다(제목 줄만 다름) → 같은 DB 줄끼리 빼면 래퍼 오버헤드가 보인다.
    print(f"\n[요약] LlamaIndex 래퍼, N={n:,}, d={d}, top_k={TOP_K}")
    print(f"{'DB':<10} {'인덱싱(s)':>10} {'p50(ms)':>9} {'p95(ms)':>9} {'recall@10':>10}")
    for r in rows:
        print(f"{r['db']:<10} {r['index_sec']:>10.2f} {r['p50']:>9.3f} {r['p95']:>9.3f} {r['recall']:>10.3f}")


if __name__ == "__main__":
    main()
