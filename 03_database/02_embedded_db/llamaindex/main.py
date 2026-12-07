"""
[주제] 임베디드 벡터 DB 3종(Chroma, FAISS, LanceDB) — LlamaIndex

학습 목표
- 서버 없이 파일로 쓰는 벡터 DB 3종을 같은 데이터·같은 벡터로 VectorStoreIndex에 붙인다.
- 저장 방식, 메타데이터 필터 지원, 다시 열기(persist/load) 방법이 DB마다 어떻게 다른지 본다.

핵심 개념
- VectorStore: LlamaIndex가 벡터 DB를 감싸는 공통 인터페이스. StorageContext에 꽂으면
  VectorStoreIndex가 그 DB에 노드를 넣고 검색한다. DB를 바꿔도 검색 코드는 같다.
- TextNode: LlamaIndex의 청크 단위. embedding을 미리 채워 넣으면 인덱스가 다시 임베딩하지 않는다.
  → 37문장 임베딩을 한 번만 계산해 세 DB에 같은 벡터로 넣을 수 있다(공정 비교).
- stores_text: 벡터 DB가 본문·메타데이터까지 저장하는지 여부.
  Chroma·LanceDB는 True(DB 하나로 끝), FAISS는 False(벡터만 저장 → 본문은 LlamaIndex docstore에 따로).
- 점수: 세 DB 모두 기본 거리 L2²(제곱 유클리드)를 쓴다. 그런데 LlamaIndex 어댑터가 점수를 다르게 돌려준다.
  Chroma·LanceDB → exp(-거리)로 바꾼 "유사도"(클수록 가까움), FAISS → 거리 그대로(작을수록 가까움).
  bge-m3 벡터는 길이 1로 정규화돼 있어 L2² = 2 - 2·코사인 유사도다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 03_database/02_embedded_db/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import json
import math
import os
import shutil
import time
from pathlib import Path

import chromadb
import faiss
from dotenv import load_dotenv
from llama_index.core import (
    QueryBundle,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.vector_stores.lancedb import LanceDBVectorStore

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")  # 이 주제는 LLM을 쓰지 않는다
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
STORAGE_ROOT = Path("storage/03_database__02_embedded_db__llamaindex")
TOP_K = 3
FAISS_FETCH_K = 20  # FAISS 사후 필터용으로 먼저 가져올 후보 수(LangChain FAISS의 fetch_k 기본값과 같게)
TABLE = "handbook"  # Chroma 컬렉션 이름 / LanceDB 테이블 이름

QUESTIONS = [
    "계정이 잠기면 어떻게 풀어?",
    "SMS 인증을 못 쓰는 이유",
    "극비 자료는 외부로 보낼 수 있어?",
]
FILTER_SECTION = "비밀번호 정책"

# 어댑터가 돌려주는 점수의 의미(출력에 명시하기 위해)
SCORE_KIND = {
    "chroma": "유사도 exp(-L2²), 클수록 가까움",
    "faiss": "거리 L2², 작을수록 가까움",
    "lancedb": "유사도 exp(-L2²), 클수록 가까움",
}


# ---------------------------------------------------------------- 공통 도우미
def load_nodes(embed_model: OllamaEmbedding) -> list[TextNode]:
    """jsonl 37줄 → TextNode. 임베딩은 여기서 한 번만 계산해 노드에 채워 둔다."""
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    # 본문만 임베딩한다. LlamaIndex 기본 방식(메타데이터를 본문 앞에 붙여 임베딩)을 쓰지 않으므로
    # LangChain 쪽과 같은 벡터가 나온다.
    vectors = embed_model.get_text_embedding_batch([r["text"] for r in rows])
    return [
        TextNode(
            id_=r["id"],
            text=r["text"],
            metadata={"section": r["section"], "section_no": r["section_no"]},
            embedding=v,
        )
        for r, v in zip(rows, vectors)
    ]


def list_files(folder: Path) -> int:
    """저장 폴더의 파일 목록을 print하고 크기 합(바이트)을 돌려준다."""
    total = 0
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            size = p.stat().st_size
            total += size
            print(f"    {p.relative_to(folder)}  ({size:,} B)")
    print(f"    → 파일 크기 합: {total:,} B")
    return total


def show(results) -> None:
    """검색 결과(NodeWithScore 목록)를 점수·id·section·문장 앞 50자로 출력."""
    for r in results:
        print(f"    {r.score:.4f}  {r.node.node_id}  [{r.node.metadata['section']}]  {r.node.get_content()[:50]}")


def retrieve(index: VectorStoreIndex, q: str, q_vec: list[float], **kwargs):
    """질문 임베딩을 QueryBundle에 미리 넣어 검색한다(DB마다 다시 임베딩하지 않게)."""
    retriever = index.as_retriever(similarity_top_k=kwargs.pop("top_k", TOP_K), **kwargs)
    return retriever.retrieve(QueryBundle(query_str=q, embedding=q_vec))


# ---------------------------------------------------------------- DB별 저장·다시 열기
# 각 build_* 는 (인덱스, 저장 폴더)를, reopen_* 는 같은 폴더를 새 객체로 연 인덱스를 돌려준다.
def build_chroma(nodes: list[TextNode], folder: Path) -> VectorStoreIndex:
    # Chroma 파일 모드: PersistentClient가 폴더 안에 chroma.sqlite3(메타데이터·본문)와
    # 세그먼트 폴더(HNSW 벡터 인덱스 파일)를 만든다. 쓰는 즉시 디스크에 반영되므로 persist 호출이 없다.
    client = chromadb.PersistentClient(path=str(folder))
    collection = client.get_or_create_collection(TABLE)  # 거리 기본값: l2(L2²)
    store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(vector_store=store))


def reopen_chroma(folder: Path) -> VectorStoreIndex:
    # 본문까지 DB에 있으므로(stores_text=True) 벡터 저장소만 열면 인덱스를 되살릴 수 있다.
    # 참고: chromadb는 같은 프로세스·같은 경로의 클라이언트 내부 시스템을 공유한다.
    collection = chromadb.PersistentClient(path=str(folder)).get_collection(TABLE)
    return VectorStoreIndex.from_vector_store(ChromaVectorStore(chroma_collection=collection))


def build_faiss(nodes: list[TextNode], folder: Path) -> VectorStoreIndex:
    # FAISS는 "벡터 검색 라이브러리"라 벡터만 저장한다(stores_text=False).
    # 그래서 본문·메타데이터는 LlamaIndex docstore(docstore.json)에, 벡터 번호→노드 id 매핑은
    # index_store.json에 따로 저장된다. 벡터 인덱스는 default__vector_store.json
    # (이름은 .json이지만 내용은 faiss.write_index의 바이너리)이다.
    store = FaissVectorStore(faiss_index=faiss.IndexFlatL2(len(nodes[0].embedding)))  # 전수 탐색, L2²
    index = VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(vector_store=store))
    index.storage_context.persist(persist_dir=str(folder))  # 메모리 → 파일, 명시적으로 불러야 한다
    return index


def reopen_faiss(folder: Path) -> VectorStoreIndex:
    # 벡터 파일과 docstore·index_store를 둘 다 읽어야 한다. 하나라도 없으면 결과를 본문으로 못 바꾼다.
    store = FaissVectorStore.from_persist_dir(str(folder))
    ctx = StorageContext.from_defaults(vector_store=store, persist_dir=str(folder))
    return load_index_from_storage(ctx)


def build_lancedb(nodes: list[TextNode], folder: Path) -> VectorStoreIndex:
    # LanceDB 파일 모드: uri 폴더 아래 {table}.lance/ 에 Lance 컬럼 형식 파일(data/*.lance,
    # _versions/*.manifest, _transactions/)을 쓴다. 쓰기마다 새 버전이 생기는 구조다.
    # 컬럼: id, doc_id, vector, text, metadata(struct). 쓰는 즉시 디스크에 반영된다.
    store = LanceDBVectorStore(uri=str(folder), table_name=TABLE, mode="overwrite")
    return VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(vector_store=store))


def reopen_lancedb(folder: Path) -> VectorStoreIndex:
    # 테이블이 이미 있으면 mode와 상관없이 open_table로 연다(본문도 테이블에 있음, stores_text=True).
    return VectorStoreIndex.from_vector_store(LanceDBVectorStore(uri=str(folder), table_name=TABLE))


DBS = {
    "chroma": (build_chroma, reopen_chroma),
    "faiss": (build_faiss, reopen_faiss),
    "lancedb": (build_lancedb, reopen_lancedb),
}


# ---------------------------------------------------------------- 필터
def filtered_search(db: str, index: VectorStoreIndex, q: str, q_vec: list[float]):
    """Q1을 section == FILTER_SECTION 조건으로 검색. 반환: (결과, 필터 방식)."""
    filters = MetadataFilters(filters=[MetadataFilter(key="section", value=FILTER_SECTION)])
    if db != "faiss":
        # Chroma: where={"section": ...}로, LanceDB: where "metadata.section = '...'"(SQL)로 바뀌어
        # DB가 검색 중에 거른다 → 조건에 맞는 문장 중 top_k를 정확히 돌려준다.
        return retrieve(index, q, q_vec, filters=filters), "DB 내부"
    # FaissVectorStore.query()는 filters를 받으면 ValueError("Metadata filters not implemented")를 낸다.
    # 라이브러리 기본 기능이 없어 직접 구현: 후보를 FAISS_FETCH_K개 먼저 받은 뒤 docstore 메타데이터로 거른다.
    # shortcut: 조건에 맞는 문장이 후보 20개 밖에 있으면 top_k보다 적게 나온다. 데이터가 크면 DB 내부 필터를 쓰는 DB로 바꾼다.
    candidates = retrieve(index, q, q_vec, top_k=FAISS_FETCH_K)
    return [r for r in candidates if r.node.metadata["section"] == FILTER_SECTION][:TOP_K], "사후(직접 구현)"


# ---------------------------------------------------------------- 실행
def main() -> None:
    Settings.llm = None  # LLM 불필요. 기본값 OpenAI 키 오류 방지
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    print(f"[임베딩] {DATA_PATH} 37문장 + 질문 {len(QUESTIONS)}개를 한 번만 임베딩 ({EMBED_MODEL})")
    nodes = load_nodes(Settings.embed_model)
    q_vecs = [Settings.embed_model.get_query_embedding(q) for q in QUESTIONS]
    print(f"  노드 {len(nodes)}개, 차원 {len(nodes[0].embedding)}")

    summary = []
    for db, (build, reopen) in DBS.items():
        folder = STORAGE_ROOT / db
        print(f"\n{'=' * 70}\n[{db}] 점수 = {SCORE_KIND[db]}")
        # 다시 실행할 때 이전 데이터에 덧붙지 않게 폴더를 비운다(LanceDB는 기존 테이블이 있으면 append한다).
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)

        # 1. 저장
        start = time.perf_counter()
        index = build(nodes, folder)
        elapsed = time.perf_counter() - start
        print(f"  1) 저장: {elapsed:.3f}초 (임베딩 제외), 파일 목록:")
        size = list_files(folder)

        # 2. 검색
        print(f"  2) 검색 top_k={TOP_K}")
        for q, v in zip(QUESTIONS, q_vecs):
            print(f"   Q: {q}")
            show(retrieve(index, q, v))

        # 3. 필터
        results, filter_kind = filtered_search(db, index, QUESTIONS[0], q_vecs[0])
        print(f"  3) 필터 section == '{FILTER_SECTION}' ({filter_kind})  Q: {QUESTIONS[0]}")
        show(results)

        # 4. 다시 열기: 새 객체로 같은 폴더를 열어 Q1 결과(id 순서)가 같은지 비교
        before = [r.node.node_id for r in retrieve(index, QUESTIONS[0], q_vecs[0])]
        reopened = reopen(folder)
        after_results = retrieve(reopened, QUESTIONS[0], q_vecs[0])
        after = [r.node.node_id for r in after_results]
        same = before == after
        print(f"  4) 다시 열기: Q1 결과 일치 = {same}  (전 {before} / 후 {after})")
        # FAISS 점수는 거리라 그대로, Chroma·LanceDB는 exp(-d)에서 거리로 되돌려 세 DB 값을 맞대어 볼 수 있게 한다.
        top = after_results[0].score
        dist = top if db == "faiss" else -math.log(top)
        print(f"     Q1 1위 L2² 거리 환산: {dist:.4f}")

        summary.append((db, elapsed, size, filter_kind, same))

    # 5. 요약
    print(f"\n{'=' * 70}\n[요약]")
    print("| DB | 저장 시간(초) | 파일 크기 합(B) | 필터 방식 | 다시 열기 일치 |")
    print("| --- | --- | --- | --- | --- |")
    for db, elapsed, size, filter_kind, same in summary:
        print(f"| {db} | {elapsed:.3f} | {size:,} | {filter_kind} | {same} |")


if __name__ == "__main__":
    main()
