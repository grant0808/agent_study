"""
[주제] 벡터 DB 벤치마크(FAISS, Chroma, Qdrant 로컬, LanceDB) — LangChain 래퍼

학습 목표
- shared/main.py(원시 클라이언트)와 같은 벡터·같은 측정으로 LangChain 래퍼를 재서,
  래퍼가 인덱싱 시간과 검색 지연에 얼마나 오버헤드를 더하는지 본다.
- 측정 시 주의: 임베딩 시간 분리(합성 벡터 + PrecomputedEmbeddings), 워밍업, 반복(질문 200개의 p50·p95).

핵심 개념
- VectorStore: LangChain이 벡터 DB를 감싸는 공통 인터페이스(add_texts, similarity_search_by_vector ...).
  공통 인터페이스 대가로 Document 객체 생성, 리스트 변환, 배치 처리 같은 일이 매 호출에 붙는다.
- similarity_search_by_vector: 질문 텍스트 대신 질문 벡터로 검색한다. 임베딩 모델 호출이 지연에 끼지 않는다.
- recall@10: 근사 검색 top-10이 numpy 전수 내적 정답 top-10과 얼마나 겹치는지.

데이터: shared/bench_data.py의 make_data()(시드 42, 군집 50개, N=20,000, d=128, 질문 200개, 정규화).
문서 i의 page_content를 "i"로 두어, 검색 결과 Document에서 바로 원래 인덱스를 되찾는다.

DB별 설정
- FAISS : IndexHNSWFlat(M=32, 내적), efSearch=64. from_embeddings는 Flat(전수) 인덱스만 만들므로
          HNSW 인덱스를 직접 만들어 FAISS 생성자에 넘기고 add_embeddings로 벡터를 넣는다. 메모리 전용.
- Chroma: PersistentClient(파일), 기본 HNSW, 공간 ip(내적). client.get_max_batch_size() 단위로 나눠 add.
- Qdrant: 로컬 모드 QdrantClient(path=...), Distance.DOT. 로컬 모드는 HNSW 없이 전수 검색한다(서버 모드에서만 HNSW).
- LanceDB: 파일 모드, 인덱스 없음(전수 검색). 래퍼는 distance 인자를 저장만 하고 검색(_query)에서 쓰지 않아
          항상 l2다. 정규화 벡터 + 전수 검색이라 순위는 내적과 같다.
거리 함수는 원시 구현(shared)과 같게 내적으로 맞췄다(LanceDB 래퍼만 예외).

실행 미검증: 사용자 결정으로 실행하지 않았다(py_compile·import만 확인).
실행: PYTHONIOENCODING=utf-8 uv run python 03_database/08_vector_db_benchmark/langchain/main.py
대응 구현: ../shared/main.py(원시 클라이언트), ../llamaindex/main.py
"""
import os
import shutil
import sys
import time
from pathlib import Path

import chromadb
import faiss
import numpy as np
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS, LanceDB
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from bench_data import TOP_K, make_data, recall_at_k  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")  # 이 주제에서는 LLM을 쓰지 않는다
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # 합성 벡터를 쓰므로 호출하지 않는다(측정에서 임베딩 시간 분리)

STORAGE = Path("storage/03_database__08_vector_db_benchmark__langchain")
HNSW_M = 32
EF_SEARCH = 64
WARMUP = 10
COLLECTION = "bench"


class PrecomputedEmbeddings(Embeddings):
    """page_content "i" → 미리 만든 vectors[i]를 돌려주는 Embeddings.

    직접 구현: Chroma·Qdrant·LanceDB 래퍼의 add_texts는 벡터를 직접 받지 않고 내부에서
    embed_documents를 부른다. 그 자리에 계산 없는 조회만 두어 임베딩 시간을 측정에서 뺀다.
    """

    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.vectors[[int(t) for t in texts]].tolist()

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("검색은 similarity_search_by_vector만 쓴다(임베딩 호출 금지)")


# ---- DB별 준비(시간 밖) / 적재(시간 안) -------------------------------------------
# build_*는 (store, add 함수)를 돌려준다. add 함수만 인덱싱 시간에 들어간다.


def build_faiss(path, texts, vectors, emb):
    index = faiss.IndexHNSWFlat(vectors.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efSearch = EF_SEARCH
    store = FAISS(
        embedding_function=emb,
        index=index,
        docstore=InMemoryDocstore(),  # 문서 원문 보관소(id → Document). FAISS 자체는 벡터만 안다.
        index_to_docstore_id={},
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    # add_embeddings: (텍스트, 벡터) 쌍을 바로 받는 기본 제공 메서드 → 임베딩 우회 불필요.
    return store, lambda: store.add_embeddings(list(zip(texts, vectors.tolist())))


def build_chroma(path, texts, vectors, emb):
    client = chromadb.PersistentClient(path=str(path))
    store = Chroma(
        client=client,
        collection_name=COLLECTION,
        embedding_function=emb,
        collection_configuration={"hnsw": {"space": "ip"}},  # 원시 구현과 같은 내적 공간
    )
    batch = client.get_max_batch_size()

    def add():
        # Chroma는 한 번의 upsert 크기에 상한이 있고 래퍼의 add_texts는 나누지 않는다.
        # 원시·LlamaIndex 구현과 같은 단위(get_max_batch_size)로 나눠야 인덱싱 시간을 비교할 수 있다.
        for s in range(0, len(texts), batch):
            store.add_texts(texts[s : s + batch], ids=texts[s : s + batch])

    return store, add


def build_qdrant(path, texts, vectors, emb):
    client = QdrantClient(path=str(path))
    # 컬렉션은 원시 클라이언트로 만든다(시간 밖). DOT: 정규화 벡터라 COSINE과 순위가 같지만, COSINE은 넣을 때
    # 정규화를 한 번 더 해 원시 구현과 다른 일을 하게 된다.
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.DOT))
    # validate_collection_config=False: 켜 두면 생성자가 embed_documents(["dummy_text"])로 차원을 재는데,
    # PrecomputedEmbeddings는 숫자 텍스트만 받으므로 ValueError가 난다. 컬렉션은 위에서 직접 맞게 만들었다.
    store = QdrantVectorStore(
        client=client, collection_name=COLLECTION, embedding=emb,
        distance=Distance.DOT, validate_collection_config=False,
    )
    # batch_size 기본값 64 그대로 둔다: 래퍼 기본 동작의 비용을 보는 것이 목적이다.
    return store, lambda: store.add_texts(texts)


def build_lancedb(path, texts, vectors, emb):
    store = LanceDB(uri=str(path), embedding=emb, table_name=COLLECTION, mode="overwrite")
    # 한 번에 넣는다: mode="overwrite"라 add_texts를 여러 번 부르면 이전 데이터가 덮어써진다.
    return store, lambda: store.add_texts(texts)


DBS = {"FAISS": build_faiss, "Chroma": build_chroma, "Qdrant": build_qdrant, "LanceDB": build_lancedb}


def bench(name, build, texts, vectors, qlists, truth, emb) -> dict:
    path = STORAGE / name.lower()
    path.mkdir(parents=True)
    store, add = build(path, texts, vectors, emb)

    t0 = time.perf_counter()
    add()
    index_s = time.perf_counter() - t0

    # 워밍업: 첫 호출의 캐시 적재·지연 초기화가 지연 분포를 왜곡하지 않게 버린다.
    for q in qlists[:WARMUP]:
        store.similarity_search_by_vector(q, k=TOP_K)

    found, lat_ms = [], []
    for q in qlists:
        t0 = time.perf_counter()
        docs = store.similarity_search_by_vector(q, k=TOP_K)
        lat_ms.append((time.perf_counter() - t0) * 1000)
        found.append([int(d.page_content) for d in docs])

    if name == "Qdrant":
        store.client.close()  # 로컬 모드는 폴더 잠금을 쓰므로 닫아 둔다
    return {
        "db": name,
        "index_s": index_s,
        "p50": float(np.percentile(lat_ms, 50)),
        "p95": float(np.percentile(lat_ms, 95)),
        "recall": recall_at_k(found, truth),
    }


def main() -> None:
    vectors, queries, truth = make_data()
    print(f"데이터: N={len(vectors):,}, d={vectors.shape[1]}, 질문 {len(queries)}개, top-{TOP_K}")
    texts = [str(i) for i in range(len(vectors))]
    # 질문 벡터의 list 변환은 측정 밖에서 한 번만 한다(래퍼 API가 list[float]를 받는다).
    qlists = queries.tolist()
    emb = PrecomputedEmbeddings(vectors)

    shutil.rmtree(STORAGE, ignore_errors=True)  # 시작 시 지우고 새로 만든다
    rows = []
    for name, build in DBS.items():
        print(f"[{name}] 적재·검색 중...")
        rows.append(bench(name, build, texts, vectors, qlists, truth, emb))

    print("\n결과 (LangChain 래퍼)")
    print(f"{'DB':<10} {'인덱싱(s)':>10} {'p50(ms)':>9} {'p95(ms)':>9} {'recall@10':>10}")
    for r in rows:
        print(f"{r['db']:<10} {r['index_s']:>10.2f} {r['p50']:>9.3f} {r['p95']:>9.3f} {r['recall']:>10.3f}")


if __name__ == "__main__":
    main()
