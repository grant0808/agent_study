"""
[주제] Milvus — LangChain (langchain-milvus)

학습 목표
- Milvus의 구조(collection·schema·partition·index·load)를 LangChain `Milvus` 래퍼로 만들어 보고,
  래퍼가 schema를 어떻게 자동으로 정하는지 확인한다.
- 같은 질문을 메타데이터 필터(expr 문자열)로 좁혀 검색한다.
- partition으로 데이터를 물리적으로 나눠 검색 범위 자체를 줄인다(래퍼에 partition 생성 기능이 없어
  pymilvus MilvusClient로 직접 한다).

핵심 개념
- collection: 테이블에 해당. schema(필드 이름·타입)를 가지며 벡터 필드는 dim이 고정이다.
- index: 벡터 필드에 거는 검색 구조. 여기서는 HNSW(그래프 기반 근사 검색) + COSINE.
- load: Milvus는 index를 메모리에 올린(load) 컬렉션만 검색할 수 있다. 래퍼와 MilvusClient는
  index와 함께 만들면 자동으로 load한다.
- partition: 컬렉션 안의 물리적 구획. 검색 시 partition_names로 지정하면 그 구획만 훑는다.
  filter(expr)는 "다 훑고 조건으로 거르기", partition은 "처음부터 일부만 훑기"다.
- Milvus Lite vs 서버: MILVUS_URI가 `xxx.db` 파일 경로면 Milvus Lite(파일 1개, 설치 불필요),
  `http://...`면 서버다. Milvus Lite는 Windows를 지원하지 않으므로(Linux/macOS 전용) 이 저장소의
  기본은 Docker standalone 서버다. 코드는 같고 URI만 다르다.

사전 준비(서버): docker compose -f 03_database/04_milvus/shared/docker-compose.yml up -d
                 (종료: docker compose -f 03_database/04_milvus/shared/docker-compose.yml down)
Lite로 돌릴 때(Linux/macOS): MILVUS_URI=storage/03_database__04_milvus__langchain/milvus.db

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/04_milvus/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_milvus import Milvus
from langchain_ollama import OllamaEmbeddings
from pymilvus import DataType, MilvusClient

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
DIM = 1024  # bge-m3 임베딩 차원
TOP_K = 3
COLLECTION = "handbook"
PART_COLLECTION = "handbook_part"
QUESTIONS = {
    "Q1": "계정이 잠기면 어떻게 풀어?",
    "Q2": "SMS 인증을 못 쓰는 이유",
    "Q3": "극비 자료는 외부로 보낼 수 있어?",
}
# HNSW: M = 노드당 이웃 수, efConstruction = 만들 때 탐색 폭, ef = 검색 때 탐색 폭(>= top_k).
INDEX_PARAMS = {"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 200}}
SEARCH_PARAMS = {"metric_type": "COSINE", "params": {"ef": 64}}
# Milvus의 COSINE 점수는 코사인 "유사도"다(클수록 가깝다). L2였다면 거리(작을수록 가깝다).
SCORE_LABEL = "cosine 유사도(클수록 가까움)"


def load_rows() -> list[dict]:
    """jsonl 한 줄 = 문장 하나. {"id","text","section","section_no"}."""
    with DATA_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def show(score: float, doc_id: str, section: str, text: str) -> None:
    print(f"  {score:.4f} | {doc_id} | {section} | {text[:50]}")


def connection_args() -> dict:
    """URI가 .db 파일이면 Lite, 아니면 서버. Lite 파일은 storage/ 아래에 둔다."""
    if MILVUS_URI.endswith(".db"):
        Path(MILVUS_URI).parent.mkdir(parents=True, exist_ok=True)
    return {"uri": MILVUS_URI}


def build_store(rows: list[dict], vectors: list[list[float]], emb: OllamaEmbeddings) -> Milvus:
    """[1] 래퍼로 컬렉션을 만들고 37개를 넣는다.

    래퍼는 첫 insert 때 컬렉션을 만든다. metadata_field·enable_dynamic_field를 주지 않으면
    첫 문서의 metadata 키마다 스칼라 필드를 하나씩 만든다(section → VARCHAR, section_no → INT64).
    그래서 expr에서 `section == "..."`처럼 필드 이름을 바로 쓸 수 있다.
    """
    store = Milvus(
        embedding_function=emb,  # 질문 임베딩용. 문서 벡터는 아래에서 미리 계산한 것을 넣는다.
        collection_name=COLLECTION,
        connection_args=connection_args(),
        index_params=INDEX_PARAMS,
        search_params=SEARCH_PARAMS,
        drop_old=True,  # 재실행해도 같은 결과가 나오게 이전 컬렉션을 지운다.
        consistency_level="Strong",  # 방금 넣은 데이터가 바로 검색되게 한다.
    )
    # 임베딩을 한 번만 계산해 [1]과 [4]가 같이 쓴다(DB 비교에 임베딩 시간이 섞이지 않게).
    store.add_embeddings(
        texts=[r["text"] for r in rows],
        embeddings=vectors,
        metadatas=[{"section": r["section"], "section_no": r["section_no"]} for r in rows],
        ids=[r["id"] for r in rows],  # 기본 primary key 필드 이름은 "pk"(VARCHAR)
    )
    print(f"\n[1] 컬렉션 '{COLLECTION}' 생성, {len(rows)}개 저장")
    desc = store.client.describe_collection(COLLECTION)  # store.client = 내부 pymilvus MilvusClient
    for field in desc["fields"]:
        print(f"  field: {field['name']:<12} type={field['type']!s:<22} params={field.get('params', {})}")
    for name in store.client.list_indexes(COLLECTION):  # 이름을 안 주면 index 이름 = 필드 이름
        print(f"  index: {store.client.describe_index(COLLECTION, name)}")
    return store


def search(store: Milvus) -> None:
    """[2] 공통 질문 3개. similarity_search_with_score는 Milvus가 준 점수를 그대로 돌려준다."""
    print(f"\n[2] 검색 top_k={TOP_K}, 점수 = {SCORE_LABEL}")
    for qid, q in QUESTIONS.items():
        print(f"{qid}. {q}")
        for doc, score in store.similarity_search_with_score(q, k=TOP_K):
            show(score, doc.metadata["pk"], doc.metadata["section"], doc.page_content)


def search_filtered(store: Milvus) -> None:
    """[3] Q1을 section 필터로. LangChain은 Milvus 불리언 표현식 문자열(expr)을 그대로 넘긴다."""
    expr = 'section == "비밀번호 정책"'
    print(f"\n[3] 필터 검색 expr={expr!r}")
    print(f"Q1. {QUESTIONS['Q1']}")
    for doc, score in store.similarity_search_with_score(QUESTIONS["Q1"], k=TOP_K, expr=expr):
        show(score, doc.metadata["pk"], doc.metadata["section"], doc.page_content)


def search_partition(rows: list[dict], vectors: list[list[float]], emb: OllamaEmbeddings) -> None:
    """[4] partition 검색 — 원시 pymilvus MilvusClient.

    LangChain Milvus 래퍼는 partition_names(검색 대상 지정)와 partition_key_field(값으로 자동 분배)는
    받지만, 이름 있는 partition을 만들고 문서를 골라 넣는 기능은 없다. 그래서 여기서는 직접 한다.
    """
    client = MilvusClient(**connection_args())
    if client.has_collection(PART_COLLECTION):
        client.drop_collection(PART_COLLECTION)

    # schema를 직접 정의한다. 래퍼가 [1]에서 자동으로 만든 것과 비교해 보자.
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=16)
    schema.add_field("text", DataType.VARCHAR, max_length=1024)
    schema.add_field("section", DataType.VARCHAR, max_length=64)
    schema.add_field("section_no", DataType.INT64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIM)
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", **INDEX_PARAMS)
    client.create_collection(PART_COLLECTION, schema=schema, index_params=index_params, consistency_level="Strong")

    # 모든 컬렉션에는 "_default" partition이 있다. 여기에 early·late를 더 만든다.
    for name in ("early", "late"):
        client.create_partition(PART_COLLECTION, name)
    for name, nos in (("early", {1, 2, 3}), ("late", {4, 5, 6})):
        data = [{**r, "vector": v} for r, v in zip(rows, vectors) if r["section_no"] in nos]
        client.insert(PART_COLLECTION, data, partition_name=name)
        print(f"\n[4] partition '{name}'(section_no {sorted(nos)})에 {len(data)}개 저장")
    client.load_collection(PART_COLLECTION)  # 검색 전에 메모리에 올린다(이미 load됐으면 그대로).
    print(f"  partitions: {client.list_partitions(PART_COLLECTION)}")

    print(f"Q3. {QUESTIONS['Q3']}  (partition_names=['late']만 검색, 점수 = {SCORE_LABEL})")
    hits = client.search(
        PART_COLLECTION,
        data=[emb.embed_query(QUESTIONS["Q3"])],
        limit=TOP_K,
        search_params=SEARCH_PARAMS,
        partition_names=["late"],
        output_fields=["text", "section"],
    )[0]
    for h in hits:
        show(h["distance"], h["id"], h["entity"]["section"], h["entity"]["text"])

    client.drop_collection(PART_COLLECTION)
    print(f"  [5] '{PART_COLLECTION}' drop")


def main() -> None:
    rows = load_rows()
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    print(f"Milvus URI: {MILVUS_URI} ({'Lite' if MILVUS_URI.endswith('.db') else '서버'})")
    vectors = emb.embed_documents([r["text"] for r in rows])
    assert len(vectors) == len(rows) and len(vectors[0]) == DIM, "임베딩 차원이 1024가 아니다"

    store = build_store(rows, vectors, emb)
    search(store)
    search_filtered(store)
    search_partition(rows, vectors, emb)

    store.drop()  # [5] 테스트 컬렉션 정리
    print(f"  [5] '{COLLECTION}' drop")


if __name__ == "__main__":
    main()
