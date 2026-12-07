"""
[주제] Weaviate 벡터 DB — LlamaIndex

학습 목표
- Weaviate는 스키마(collection + property 타입)를 먼저 정의하는 DB라는 것을 본다.
- 하이브리드 검색(BM25 + 벡터)을 DB 안에서 한 번에 하고, alpha로 두 점수의 비중을 조절한다는 것을 본다.

핵심 개념
- collection: 같은 스키마를 가진 객체(object)의 묶음. object = uuid + properties + vector
- property 타입: text(BM25 대상, tokenization 지정), int, number 등. 타입이 필터·정렬 동작을 정한다.
- 하이브리드: alpha=0이면 BM25만, alpha=1이면 벡터만, 사이 값이면 두 점수를 정규화해 섞는다(relativeScoreFusion).
- LlamaIndex WeaviateVectorStore: Node(LlamaIndex의 텍스트 조각 단위)를 Weaviate object로 바꿔 저장·검색하는 래퍼.
  검색은 모드와 관계없이 항상 collection.query.hybrid()로 하고, 일반 벡터 검색은 alpha=1로 보낸다.

서버 준비(루트에서)
- 시작: docker compose -f 03_database/05_weaviate/shared/docker-compose.yml up -d
- 종료: docker compose -f 03_database/05_weaviate/shared/docker-compose.yml down

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/05_weaviate/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import json
import os
import uuid
from pathlib import Path

import weaviate
from dotenv import load_dotenv
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.weaviate import WeaviateVectorStore
from weaviate.classes.config import Configure, DataType, Property, Tokenization, VectorDistances

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
COLLECTION = "Handbook"  # Weaviate 컬렉션 이름은 대문자로 시작해야 한다(GraphQL 클래스 이름 규칙)
TOP_K = 3
QUESTIONS = {
    "Q1": "계정이 잠기면 어떻게 풀어?",
    "Q2": "SMS 인증을 못 쓰는 이유",
    "Q3": "극비 자료는 외부로 보낼 수 있어?",
}
# Weaviate는 property 이름 "id"를 예약어로 쓴다(_additional.id = object uuid). 그래서 원래 id("s001")는
# metadata 키 "source_id"로 저장한다. (명세의 출력 항목 "id"는 이 값을 출력한다.)
META_KEYS = ["source_id", "section", "section_no"]


def load_nodes() -> list[TextNode]:
    """jsonl 한 줄 = TextNode 하나 = Weaviate object 하나."""
    nodes = []
    for line in DATA_PATH.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        nodes.append(
            TextNode(
                # Weaviate object id는 UUID여야 한다. 래퍼가 node_id를 그대로 uuid로 쓰므로
                # uuid5로 항상 같은 UUID를 만든다(재실행해도 같은 id).
                id_=str(uuid.uuid5(uuid.NAMESPACE_URL, rec["id"])),
                text=rec["text"],
                metadata={"source_id": rec["id"], "section": rec["section"], "section_no": rec["section_no"]},
                # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다.
                # LangChain(본문만 임베딩)과 점수를 맞추려고 모든 metadata를 임베딩에서 뺀다.
                excluded_embed_metadata_keys=META_KEYS,
                excluded_llm_metadata_keys=META_KEYS,
            )
        )
    return nodes


def show(title: str, results) -> list[str]:
    """검색 결과 출력.

    점수는 Weaviate hybrid의 score다: 유사도 계열(클수록 가깝다)이지만 코사인 값이 아니라
    한 번의 검색 결과 안에서 0~1로 정규화한 융합 점수라, 다른 질문·다른 alpha와 절대값을 비교하면 안 된다.
    (래퍼는 벡터 검색도 hybrid(alpha=1)로 보내므로 distance가 아닌 score를 돌려준다.)
    """
    print(f"\n{title}")
    ids = []
    for r in results:
        meta = r.node.metadata
        ids.append(meta["source_id"])
        print(f"  hybrid score(유사도, 정규화)={r.score:.4f}  id={meta['source_id']}  [{meta['section']}]  {r.node.get_content()[:50]}")
    return ids


def main() -> None:
    # 검색만 하므로 LLM은 쓰지 않는다(None이 아니면 기본값 OpenAI를 찾는다).
    Settings.llm = None
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 기본값 localhost:8080(REST) + 50051(gRPC). v4 클라이언트는 검색·배치 저장을 gRPC로 한다.
    client = weaviate.connect_to_local()
    try:
        # ---------------------------------------------------------------
        # [1단계] 스키마 정의 → 래퍼로 저장
        # ---------------------------------------------------------------
        # 다시 실행해도 결과가 같도록 기존 컬렉션을 지우고 새로 만든다.
        if client.collections.exists(COLLECTION):
            client.collections.delete(COLLECTION)
        # Weaviate는 "스키마 먼저" DB다. property마다 타입과 tokenization(BM25가 단어를 자르는 방식)을 정한다.
        # - text: Tokenization.WORD = 영숫자가 아닌 문자에서 자르고 소문자로 바꾼다. BM25 키워드 검색 대상.
        # - section: Tokenization.FIELD = 값 전체를 토큰 하나로 본다. "비밀번호 정책" 같은 정확 일치 필터용.
        # - section_no: INT. 스키마 없이 넣으면 auto-schema가 숫자를 NUMBER(실수)로 추측한다.
        # vectorizer none = 벡터는 우리가(Ollama bge-m3, 1024차원) 계산해 넣는다.
        # (vectorizer_config는 v4.16+에서 deprecated지만, 래퍼의 기본 스키마와 같은 "이름 없는 벡터 하나" 구성이라 그대로 쓴다.)
        client.collections.create(
            COLLECTION,
            vectorizer_config=Configure.Vectorizer.none(),
            vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE),
            properties=[
                Property(name="text", data_type=DataType.TEXT, tokenization=Tokenization.WORD),
                Property(name="source_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD, index_searchable=False),
                Property(name="section", data_type=DataType.TEXT, tokenization=Tokenization.FIELD, index_searchable=False),
                Property(name="section_no", data_type=DataType.INT),
            ],
        )
        cfg = client.collections.get(COLLECTION).config.get()
        print(f"[1] 직접 정의한 스키마: vectorizer={cfg.vectorizer}")
        for p in cfg.properties:
            print(f"    {p.name}: {p.data_type.value}, tokenization={p.tokenization}")

        # 래퍼를 이 컬렉션에 붙인다. 컬렉션이 이미 있으면 래퍼는 스키마를 만들지 않는다.
        # 컬렉션이 없으면 create_default_schema()로 text·ref_doc_id·node_info·relationships(모두 text)만 만들고,
        # metadata 타입은 auto-schema 추측에 맡긴다. 이것이 "스키마를 직접 정의할지" 차이다.
        vector_store = WeaviateVectorStore(weaviate_client=client, index_name=COLLECTION)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        # VectorStoreIndex가 각 Node를 임베딩한 뒤 vector_store.add()로 batch 저장한다.
        index = VectorStoreIndex(load_nodes(), storage_context=storage_context)
        total = client.collections.get(COLLECTION).aggregate.over_all(total_count=True).total_count
        print(f"\n[1] '{COLLECTION}' 저장 완료: object {total}개")
        # 래퍼는 metadata를 property로 펼쳐 넣고, Node 전체(JSON)를 _node_content, 문서 추적용 doc_id 등도 넣는다.
        # 우리가 정의하지 않은 이 property들은 Weaviate auto-schema가 저장 시점에 text로 자동 추가한다.
        cfg = client.collections.get(COLLECTION).config.get()
        print(f"    저장 뒤 property 목록(auto-schema 추가분 포함): {[p.name for p in cfg.properties]}")

        # ---------------------------------------------------------------
        # [2단계] 벡터 검색: 공통 질문
        # ---------------------------------------------------------------
        # 기본 모드(DEFAULT)여도 래퍼는 hybrid(alpha=1)로 보낸다 = 벡터 점수만 쓰는 검색.
        retriever = index.as_retriever(similarity_top_k=TOP_K)
        for qid, q in QUESTIONS.items():
            show(f"[2] {qid} {q}", retriever.retrieve(q))

        # ---------------------------------------------------------------
        # [3단계] 하이브리드: Q2를 alpha 0 / 0.5 / 1로
        # ---------------------------------------------------------------
        # BM25에서 'SMS'는: WORD tokenization이 "문자 메시지(SMS) 인증은"을 "문자/메시지/sms/인증은"으로 자르고
        # 질문 "SMS 인증을"도 "sms/인증을"로 자른다. 영어 토큰 sms는 정확히 겹쳐 s011이 BM25 점수를 크게 받지만,
        # 한국어는 조사가 붙은 채 잘려 "인증을" ≠ "인증은"이라 겹치지 않는다(형태소 분석이 없다).
        # 한국어 형태소 tokenization(kagome_kr)은 서버 환경 변수 ENABLE_TOKENIZER_KAGOME_KR=true가 필요하다(여기선 끔).
        # query_properties를 주지 않으면 BM25는 래퍼가 만든 _node_content 등 모든 검색 가능 text property를 함께 본다. 그래서 text로 제한한다.
        for alpha in (0.0, 0.5, 1.0):
            # 주의(llama-index-vector-stores-weaviate 1.8.1 소스): get_query_parameters가 `alpha = query.alpha or 0.5`라
            # alpha=0.0이 falsy로 처리돼 0.5로 바뀐다. vector_store_kwargs는 마지막에 query 인자를 덮어쓰므로
            # 같은 값을 여기에도 넣어 alpha=0(BM25만)이 실제로 전달되게 한다.
            hybrid = index.as_retriever(
                similarity_top_k=TOP_K,
                vector_store_query_mode="hybrid",
                alpha=alpha,
                vector_store_kwargs={"alpha": alpha, "query_properties": ["text"]},  # BM25는 text만(LangChain과 같은 범위)
            )
            show(f"[3] Q2 하이브리드 alpha={alpha} ({'BM25만' if alpha == 0 else '벡터만' if alpha == 1 else 'BM25+벡터'})",
                 hybrid.retrieve(QUESTIONS["Q2"]))

        # ---------------------------------------------------------------
        # [4단계] 필터: Q1 + section == "비밀번호 정책"
        # ---------------------------------------------------------------
        # DB 중립적인 MetadataFilters를 래퍼가 Filter.by_property("section").equal(...)로 번역한다.
        # 스키마 타입을 읽어 값 타입도 맞춰 준다(예: int 필드에 "1"을 주면 1로 변환).
        f_section = MetadataFilters(filters=[MetadataFilter(key="section", value="비밀번호 정책")])
        show('[4] Q1 + 필터 section == "비밀번호 정책"',
             index.as_retriever(similarity_top_k=TOP_K, filters=f_section).retrieve(QUESTIONS["Q1"]))
    finally:
        # 래퍼에 client를 넘겼으므로 닫는 책임은 우리에게 있다(래퍼는 자기가 만든 client만 닫는다).
        client.close()


if __name__ == "__main__":
    main()
