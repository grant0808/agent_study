"""
[주제] Qdrant 벡터 DB — LlamaIndex

학습 목표
- Qdrant의 기본 단위(collection, point = id + vector + payload)와 거리 함수(코사인)를 익힌다.
- 로컬 모드(QdrantClient(path=...))와 서버 모드(QdrantClient(url=...))가 같은 API라는 것을 본다.
- payload 필터(일치·범위)와 payload 인덱스의 역할을 본다.

핵심 개념
- collection: 같은 차원·거리 함수를 쓰는 point들의 묶음(RDB의 테이블에 해당)
- point: id(UUID 또는 양의 정수) + vector + payload(JSON 메타데이터)
- payload 인덱스: 필터에 쓰는 payload 키에 만드는 인덱스. 서버 모드에서 필터 검색을 빠르게 한다.
- LlamaIndex QdrantVectorStore: Node(LlamaIndex의 텍스트 조각 단위)를 Qdrant point로 바꿔 저장·검색하는 래퍼

모드 선택
- 환경 변수 QDRANT_URL이 있으면 서버 모드(예: http://localhost:6333), 없으면 로컬 모드.
- 서버 모드: docker compose -f 03_database/03_qdrant/shared/docker-compose.yml up -d  (종료: down)

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/03_qdrant/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
QDRANT_URL = os.getenv("QDRANT_URL")  # 있으면 서버 모드

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
LOCAL_PATH = Path("storage/03_database__03_qdrant__llamaindex")
COLLECTION = "handbook"
TOP_K = 3
QUESTIONS = {
    "Q1": "계정이 잠기면 어떻게 풀어?",
    "Q2": "SMS 인증을 못 쓰는 이유",
    "Q3": "극비 자료는 외부로 보낼 수 있어?",
}


def make_client() -> QdrantClient:
    """로컬/서버 모드의 차이는 이 함수 한 곳뿐이다. 이후 코드는 두 모드에서 똑같다."""
    if QDRANT_URL:
        print(f"[모드] 서버 모드: {QDRANT_URL}")
        return QdrantClient(url=QDRANT_URL)
    # 로컬 모드는 파일에 저장하는 순수 파이썬 구현이다. 같은 폴더를 두 프로세스가 동시에 열 수 없다.
    print(f"[모드] 로컬 모드: {LOCAL_PATH}")
    return QdrantClient(path=str(LOCAL_PATH))


def load_nodes() -> list[TextNode]:
    """jsonl 한 줄 = TextNode 하나 = Qdrant point 하나."""
    nodes = []
    for line in DATA_PATH.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        nodes.append(
            TextNode(
                # Qdrant point id는 UUID나 양의 정수만 받는다. "s001"을 그대로 못 쓰므로
                # uuid5로 항상 같은 UUID를 만들고, 원래 id는 payload(metadata)에 둔다.
                id_=str(uuid.uuid5(uuid.NAMESPACE_URL, rec["id"])),
                text=rec["text"],
                metadata={"id": rec["id"], "section": rec["section"], "section_no": rec["section_no"]},
                # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다.
                # LangChain(본문만 임베딩)과 점수를 맞추려고 모든 metadata를 임베딩에서 뺀다.
                excluded_embed_metadata_keys=["id", "section", "section_no"],
                excluded_llm_metadata_keys=["id", "section", "section_no"],
            )
        )
    return nodes


def show(title: str, results) -> list[str]:
    """검색 결과 출력. Qdrant 코사인 점수는 '유사도'(클수록 가깝다, 최대 1)다."""
    print(f"\n{title}")
    ids = []
    for r in results:
        meta = r.node.metadata
        ids.append(meta["id"])
        print(f"  유사도={r.score:.4f}  id={meta['id']}  [{meta['section']}]  {r.node.get_content()[:50]}")
    return ids


def main() -> None:
    # 1) 임베딩 모델. 검색만 하므로 LLM은 쓰지 않는다(None이 아니면 기본값 OpenAI를 찾는다).
    Settings.llm = None
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    client = make_client()

    # ---------------------------------------------------------------
    # [1단계] 컬렉션 생성과 저장
    # ---------------------------------------------------------------
    # 다시 실행해도 결과가 같도록 기존 컬렉션을 지우고 새로 만든다.
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    # 컬렉션을 우리가 직접 만든다. LlamaIndex에 맡기면 첫 add 때 코사인·임베딩 길이로 자동 생성하지만,
    # 여기서는 "코사인, 1024차원"이라는 컬렉션 설정을 눈으로 보이게 하려고 qdrant_client로 만든다.
    # 이름 없는(unnamed) 벡터 하나짜리 컬렉션이다. LlamaIndex는 이를 감지해 그대로 쓴다.
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE),
    )

    vector_store = QdrantVectorStore(collection_name=COLLECTION, client=client)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    nodes = load_nodes()
    # VectorStoreIndex가 각 Node를 임베딩한 뒤 vector_store.add()로 point를 올린다(upsert).
    index = VectorStoreIndex(nodes, storage_context=storage_context)
    print(f"\n[1] 컬렉션 '{COLLECTION}' 저장 완료: point {client.count(COLLECTION).count}개")
    # LlamaIndex는 payload 최상위에 metadata(id, section, section_no)를 펼쳐 넣어 필터에 쓰게 하고,
    # 본문을 포함한 Node 전체는 _node_content(JSON 문자열)에 넣는다. doc_id 등은 문서 추적용이다.
    sample = client.scroll(COLLECTION, limit=1, with_payload=True)[0][0]
    print(f"    payload 키 예시: {sorted(sample.payload.keys())}")

    # ---------------------------------------------------------------
    # [2단계] 공통 질문 검색
    # ---------------------------------------------------------------
    retriever = index.as_retriever(similarity_top_k=TOP_K)
    wrapper_q1_ids = []
    for qid, q in QUESTIONS.items():
        ids = show(f"[2] {qid} {q}", retriever.retrieve(q))
        if qid == "Q1":
            wrapper_q1_ids = ids

    # ---------------------------------------------------------------
    # [3단계] payload 필터
    # ---------------------------------------------------------------
    # LlamaIndex는 DB 중립적인 MetadataFilters로 쓰고, QdrantVectorStore가 내부에서
    # qdrant_client.models.Filter(must=[FieldCondition(...)])로 번역한다.
    #   EQ  → FieldCondition(match=MatchValue(...))
    #   GTE → FieldCondition(range=Range(gte=...))
    # LangChain은 이 번역 계층 없이 qdrant_client.models.Filter를 직접 만든다.
    # (should/OR는 MetadataFilters(condition=FilterCondition.OR)로 표현한다.)
    f_section = MetadataFilters(filters=[MetadataFilter(key="section", value="비밀번호 정책")])
    show(
        '[3] Q1 + 필터 section == "비밀번호 정책"',
        index.as_retriever(similarity_top_k=TOP_K, filters=f_section).retrieve(QUESTIONS["Q1"]),
    )
    f_range = MetadataFilters(
        filters=[MetadataFilter(key="section_no", value=4, operator=FilterOperator.GTE)]
    )
    show(
        "[3] Q3 + 범위 필터 section_no >= 4",
        index.as_retriever(similarity_top_k=TOP_K, filters=f_range).retrieve(QUESTIONS["Q3"]),
    )

    # ---------------------------------------------------------------
    # [4단계] payload 인덱스 (qdrant_client 직접)
    # ---------------------------------------------------------------
    # 필터에 쓰는 키에 인덱스를 만들면 서버 모드에서 필터 검색이 전체 스캔 없이 빨라진다.
    # 주의: 로컬 모드의 create_payload_index는 아무것도 하지 않는다(qdrant-client 1.15.1 소스 확인:
    # "Payload indexes have no effect in the local Qdrant." 경고 후 반환). 그래서 로컬 모드에서는
    # payload_schema가 비어 있고, 서버 모드에서만 section·section_no가 보인다.
    # (래퍼가 컬렉션을 직접 만들 때는 index_doc_id=True 기본값으로 doc_id 인덱스도 생기지만, 여기서는 우리가 만들었다.)
    # 참고: QdrantVectorStore(payload_indexes=[...])로 래퍼에 맡길 수도 있지만, 컬렉션을 직접 만든 경우
    # 생성 시점에 걸리지 않으므로 여기서는 직접 호출한다.
    client.create_payload_index(COLLECTION, "section", field_schema=models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION, "section_no", field_schema=models.PayloadSchemaType.INTEGER)
    info = client.get_collection(COLLECTION)
    print(f"\n[4] payload_schema: {info.payload_schema}")

    # ---------------------------------------------------------------
    # [5단계] 래퍼 없이 qdrant_client로 직접 검색
    # ---------------------------------------------------------------
    # 래퍼가 하던 일(질문 임베딩 → query_points → payload에서 결과 복원)을 손으로 한다.
    query_vec = Settings.embed_model.get_query_embedding(QUESTIONS["Q1"])
    # 이름 없는 벡터 컬렉션이면 dense_vector_name이 ""이므로 using=None으로 보낸다.
    using = vector_store.dense_vector_name or None
    raw = client.query_points(COLLECTION, query=query_vec, using=using, limit=TOP_K, with_payload=True)
    print(f"\n[5] 원시 query_points: Q1 {QUESTIONS['Q1']}")
    raw_ids = []
    for p in raw.points:
        raw_ids.append(p.payload["id"])
        # 본문은 payload 최상위가 아니라 _node_content(Node 전체를 JSON 문자열로 직렬화한 값) 안에 있다.
        # (QdrantVectorStore의 text_key="text"는 _node_content가 없는 외부 컬렉션을 읽을 때만 쓰인다.)
        text = json.loads(p.payload["_node_content"])["text"]
        print(f"  유사도={p.score:.4f}  id={p.payload['id']}  [{p.payload['section']}]  {text[:50]}")
    print(f"    래퍼 id 순서: {wrapper_q1_ids}")
    print(f"    원시 id 순서: {raw_ids}")
    print(f"    같은가? {wrapper_q1_ids == raw_ids}")

    client.close()


if __name__ == "__main__":
    main()
