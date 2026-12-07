"""
[주제] Milvus — LlamaIndex

학습 목표
- Milvus의 구조(collection, schema 필드 타입, index, load, partition)를 직접 본다.
- LlamaIndex MilvusVectorStore가 schema·index를 어떻게 만들어 주는지 확인한다.
- partition으로 검색 범위를 좁힌다.

핵심 개념
- collection: 테이블에 해당한다. schema(필드 목록과 타입)가 고정되어 있다.
- schema: 이 래퍼는 id(VARCHAR, PK)·doc_id·text·embedding(FLOAT_VECTOR) 필드를 만들고,
  scalar_field_names로 준 메타데이터만 정식 필드가 된다. 나머지 메타데이터는
  dynamic field($meta, JSON)에 들어간다(enable_dynamic_field=True).
- index: 벡터 필드에 HNSW(그래프 기반 근사 최근접 탐색) 인덱스를 건다. 래퍼 기본값은 FLAT(전수 탐색)이다.
- load: Milvus는 컬렉션을 메모리에 load해야 검색할 수 있다. index_params를 주고 만들면 자동으로 load된다.
- partition: 한 컬렉션 안의 물리적 구획. 검색 때 partition_names로 볼 구획만 고른다.
- 점수: metric이 COSINE이면 Milvus가 돌려주는 "distance" 값은 실제로 코사인 유사도다(클수록 가깝다).

Milvus Lite vs 서버
- MILVUS_URI가 `.db`로 끝나는 파일 경로면 pymilvus가 Milvus Lite(파일 1개, 별도 서버 없음)로 동작한다.
  예: MILVUS_URI=storage/03_database__04_milvus__llamaindex/milvus.db
  단, Milvus Lite는 Linux/macOS 전용이라 Windows에서는 쓸 수 없다(milvus-lite 패키지도 설치하지 않음).
- 기본값은 Docker standalone 서버(http://localhost:19530):
  docker compose -f 03_database/04_milvus/shared/docker-compose.yml up -d   (종료: down)

실행 미검증: 사용자 결정으로 이 파일은 실행하지 않았다(py_compile·import 확인만 함).
실행: PYTHONIOENCODING=utf-8 uv run python 03_database/04_milvus/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.milvus import MilvusVectorStore
from pymilvus import DataType, MilvusClient

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")

DATA = Path("data/vectordb/handbook_sentences.jsonl")
DIM = 1024  # bge-m3 임베딩 차원
TOP_K = 3
COLLECTION = "handbook"
PART_COLLECTION = "handbook_part"
QUESTIONS = {
    "Q1": "계정이 잠기면 어떻게 풀어?",
    "Q2": "SMS 인증을 못 쓰는 이유",
    "Q3": "극비 자료는 외부로 보낼 수 있어?",
}
# HNSW 파라미터: M(노드당 이웃 수), efConstruction(인덱스 생성 때 탐색 폭). 래퍼는 나머지 키를 params로 넘긴다.
HNSW_INDEX = {"index_type": "HNSW", "metric_type": "COSINE", "M": 16, "efConstruction": 200}


def load_nodes() -> list[TextNode]:
    """jsonl 한 줄 = TextNode 하나. Node는 LlamaIndex의 저장 단위(본문 + metadata)다."""
    nodes = []
    for line in DATA.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        nodes.append(
            TextNode(
                id_=row["id"],  # 래퍼가 node_id를 Milvus PK(id 필드)로 쓴다 → s001 같은 원래 id가 그대로 저장된다
                text=row["text"],
                metadata={"section": row["section"], "section_no": row["section_no"]},
                # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다. LangChain과 같은 벡터가 되도록 뺀다.
                excluded_embed_metadata_keys=["section", "section_no"],
                excluded_llm_metadata_keys=["section", "section_no"],
            )
        )
    return nodes


def print_hits(title: str, hits: list[tuple[float, str, str, str]]) -> None:
    print(f"\n{title}")
    for score, node_id, section, text in hits:
        print(f"  cosine 유사도={score:.4f} (클수록 가까움) | {node_id} | {section} | {text[:50]}")


def main() -> None:
    # 이 주제는 LLM이 필요 없다. 기본값(OpenAI)이 불리지 않도록 끈다.
    Settings.llm = None
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    if MILVUS_URI.endswith(".db"):  # Milvus Lite: 파일 경로의 폴더가 있어야 한다
        Path(MILVUS_URI).parent.mkdir(parents=True, exist_ok=True)
    print(f"Milvus 접속: {MILVUS_URI} ({'Lite 파일' if MILVUS_URI.endswith('.db') else '서버'})")

    # 임베딩을 한 번만 계산해 1단계(래퍼)와 4단계(원시 클라이언트)가 같은 벡터를 쓰게 한다.
    nodes = load_nodes()
    vectors = Settings.embed_model.get_text_embedding_batch([n.get_content(metadata_mode="embed") for n in nodes])
    for node, vec in zip(nodes, vectors):
        node.embedding = vec  # embedding이 이미 있으면 VectorStoreIndex가 다시 임베딩하지 않는다
    print(f"문장 {len(nodes)}개 임베딩 완료 (dim={len(vectors[0])})")

    # ---------------------------------------------------------------
    # 1. [컬렉션] MilvusVectorStore가 schema·index를 만들고 load까지 한다
    # ---------------------------------------------------------------
    vector_store = MilvusVectorStore(
        uri=MILVUS_URI,
        collection_name=COLLECTION,
        dim=DIM,
        overwrite=True,  # 같은 이름 컬렉션이 있으면 지우고 새로 만든다(재실행 대비)
        similarity_metric="COSINE",
        search_config={"metric_type": "COSINE", "params": {"ef": 64}},  # LangChain과 같은 검색 ef. 주지 않으면 서버 기본값
        index_config=HNSW_INDEX,
        # section·section_no를 정식 스칼라 필드로 만든다. 주지 않으면 dynamic field($meta)에 들어간다.
        scalar_field_names=["section", "section_no"],
        scalar_field_types=[DataType.VARCHAR, DataType.INT64],
        use_async_client=False,  # 동기 코드만 쓰므로 비동기 연결은 만들지 않는다
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(nodes, storage_context=storage_context)

    client = vector_store.client  # 래퍼 안의 pymilvus MilvusClient
    desc = client.describe_collection(COLLECTION)
    print(f"\n[1] 컬렉션 '{COLLECTION}' 생성, 저장 {client.get_collection_stats(COLLECTION)['row_count']}개")
    print(f"  dynamic field 사용: {desc.get('enable_dynamic_field')}")
    print("  schema 필드:")
    for f in desc["fields"]:
        print(f"    - {f['name']}: {f['type'].name} {f.get('params', {})}{' (PK)' if f.get('is_primary') else ''}")
    print(f"  index: {client.describe_index(COLLECTION, index_name='embedding')}")
    print(f"  load 상태: {client.get_load_state(COLLECTION)}")

    # ---------------------------------------------------------------
    # 2. [검색] 공통 질문 3개
    # ---------------------------------------------------------------
    print("\n[2] 검색 (top_k=3)")
    retriever = index.as_retriever(similarity_top_k=TOP_K)
    for qid, q in QUESTIONS.items():
        results = retriever.retrieve(q)
        print_hits(
            f"{qid}: {q}",
            [(r.score, r.node.node_id, r.node.metadata["section"], r.node.get_content()) for r in results],
        )

    # ---------------------------------------------------------------
    # 3. [필터] MetadataFilters → 래퍼가 Milvus 불리언 표현식 `section == '비밀번호 정책'`으로 바꾼다
    # ---------------------------------------------------------------
    filters = MetadataFilters(filters=[MetadataFilter(key="section", value="비밀번호 정책", operator=FilterOperator.EQ)])
    filtered = index.as_retriever(similarity_top_k=TOP_K, filters=filters).retrieve(QUESTIONS["Q1"])
    print_hits(
        f"[3] 필터 section == '비밀번호 정책' — Q1: {QUESTIONS['Q1']}",
        [(r.score, r.node.node_id, r.node.metadata["section"], r.node.get_content()) for r in filtered],
    )

    # ---------------------------------------------------------------
    # 4. [partition] 원시 pymilvus MilvusClient로 별도 컬렉션을 만든다.
    #    MilvusVectorStore는 add(..., milvus_partition_name=)과 query(..., milvus_partition_names=)는
    #    받지만 partition 생성 API가 없고, VectorStoreIndex 경로에서 그 인자를 넘기기도 번거롭다.
    #    partition 개념을 그대로 보이려고 생성·삽입·검색 모두 원시 클라이언트로 한다.
    # ---------------------------------------------------------------
    raw = MilvusClient(uri=MILVUS_URI)
    if raw.has_collection(PART_COLLECTION):
        raw.drop_collection(PART_COLLECTION)

    schema = raw.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, max_length=16, is_primary=True)
    schema.add_field("text", DataType.VARCHAR, max_length=1024)
    schema.add_field("section", DataType.VARCHAR, max_length=64)
    schema.add_field("section_no", DataType.INT64)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=DIM)
    index_params = raw.prepare_index_params()
    index_params.add_index(
        field_name="embedding", index_type="HNSW", metric_type="COSINE", params={"M": 16, "efConstruction": 200}
    )
    # index_params를 함께 주면 생성 직후 자동 load된다. Strong: 방금 넣은 데이터가 바로 검색되게 한다.
    raw.create_collection(PART_COLLECTION, schema=schema, index_params=index_params, consistency_level="Strong")
    for p in ("early", "late"):
        raw.create_partition(PART_COLLECTION, partition_name=p)

    rows = [
        {
            "id": n.node_id,
            "text": n.text,
            "section": n.metadata["section"],
            "section_no": n.metadata["section_no"],
            "embedding": n.embedding,
        }
        for n in nodes
    ]
    early = [r for r in rows if r["section_no"] <= 3]
    late = [r for r in rows if r["section_no"] >= 4]
    raw.insert(PART_COLLECTION, early, partition_name="early")
    raw.insert(PART_COLLECTION, late, partition_name="late")
    print(f"\n[4] 컬렉션 '{PART_COLLECTION}' partition 목록: {raw.list_partitions(PART_COLLECTION)}")
    print(f"  early(section_no 1~3): {len(early)}개, late(section_no 4~6): {len(late)}개")

    qvec = Settings.embed_model.get_query_embedding(QUESTIONS["Q3"])
    res = raw.search(
        PART_COLLECTION,
        data=[qvec],
        limit=TOP_K,
        partition_names=["late"],  # 이 구획만 검색한다
        output_fields=["section", "text"],
        search_params={"metric_type": "COSINE", "params": {"ef": 64}},
    )
    print_hits(
        f"  partition_names=['late'] — Q3: {QUESTIONS['Q3']}",
        [(h["distance"], h["id"], h["entity"]["section"], h["entity"]["text"]) for h in res[0]],
    )

    # ---------------------------------------------------------------
    # 5. 정리: 테스트 컬렉션 drop
    # ---------------------------------------------------------------
    raw.drop_collection(PART_COLLECTION)
    client.drop_collection(COLLECTION)
    print(f"\n[5] drop 완료. 남은 컬렉션: {raw.list_collections()}")


if __name__ == "__main__":
    main()
