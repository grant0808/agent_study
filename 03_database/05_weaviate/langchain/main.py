"""
[주제] Weaviate 기초 — LangChain (langchain-weaviate)

학습 목표
- Weaviate는 스키마(collection·property 타입)를 먼저 정의하는 DB라는 것을 본다.
- 하이브리드 검색(BM25 + 벡터)을 DB 안에서 한 번에 하고, alpha로 비중을 바꾼다는 것을 본다.

핵심 개념
- collection: 같은 스키마를 가진 object의 모음(RDB의 테이블). property마다 타입·토크나이저·인덱스 여부를 정한다.
- object: uuid + properties(JSON) + vector
- vectorizer none: Weaviate가 임베딩을 만들지 않고, 우리가 Ollama로 계산한 벡터를 넣는다.
- 하이브리드 alpha: 0이면 BM25(키워드)만, 1이면 벡터만, 사이 값은 두 점수를 정규화해 섞는다.
- WeaviateVectorStore: LangChain이 Weaviate 컬렉션을 VectorStore 인터페이스로 감싼 래퍼

실행 미검증: 사용자 결정으로 Docker·Ollama를 띄워 실행하지 않았다(py_compile·import만 확인).
서버 실행(루트에서): docker compose -f 03_database/05_weaviate/shared/docker-compose.yml up -d  (종료: ... down)
실행: PYTHONIOENCODING=utf-8 uv run python 03_database/05_weaviate/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import json
import os
import uuid
from pathlib import Path

import weaviate
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_weaviate import WeaviateVectorStore
from weaviate.classes.config import Configure, DataType, Property, Tokenization, VectorDistances
from weaviate.classes.query import Filter, MetadataQuery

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


def create_schema(client: weaviate.WeaviateClient) -> None:
    """[1단계] 컬렉션을 직접 정의한다. Weaviate는 '스키마 먼저' DB다."""
    if client.collections.exists(COLLECTION):
        client.collections.delete(COLLECTION)  # 다시 실행해도 같은 결과가 나오도록 새로 만든다

    client.collections.create(
        COLLECTION,
        # Weaviate는 "id"를 예약어로 쓰므로 원래 id("s001")는 source_id라는 property에 담는다.
        properties=[
            # BM25 대상은 text 하나뿐이다. 기본 토크나이저 WORD는 영숫자가 아닌 문자로 자르고 소문자로 바꾼다.
            # 한국어 조사가 붙은 어절("인증을")은 통째로 한 토큰이라 "인증은"과 다르게 취급된다.
            # (한국어 형태소 토크나이저 KAGOME_KR도 있지만 서버 환경 변수로 켜야 해서 여기선 쓰지 않는다.)
            Property(name="text", data_type=DataType.TEXT, tokenization=Tokenization.WORD),
            # 필터 전용 property: BM25 검색 대상에서 빼고(index_searchable=False),
            # FIELD 토크나이저로 문자열 전체를 하나의 값으로 비교하게 한다.
            Property(name="section", data_type=DataType.TEXT, tokenization=Tokenization.FIELD,
                     index_searchable=False),
            Property(name="section_no", data_type=DataType.INT),
            Property(name="source_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD,
                     index_searchable=False),
        ],
        # 벡터는 직접 넣는다. 새 API(vector_config=Configure.Vectors.self_provided())는 이름 있는 벡터
        # "default"를 만드는데, LangChain 래퍼는 이름 없는 벡터(list)로 넣는다. Weaviate 1.30에서
        # 두 방식이 맞물리는지 확인하지 못해, 래퍼와 같은 '이름 없는 벡터'를 만드는 옛 API를 쓴다.
        # shortcut: Dep024 경고가 뜬다, 래퍼가 named vector를 지원하면 vector_config로 바꾼다.
        vectorizer_config=Configure.Vectorizer.none(),
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=VectorDistances.COSINE
        ),
    )
    config = client.collections.get(COLLECTION).config.get()
    print("[스키마] 직접 정의한 컬렉션 설정")
    for p in config.properties:
        print(f"  {p.name:<10} {p.data_type.value:<5} tokenization={p.tokenization}  "
              f"searchable={p.index_searchable} filterable={p.index_filterable}")
    print(f"  vectorizer={config.vectorizer}  distance={config.vector_index_config.distance_metric}")


def load_documents() -> tuple[list[Document], list[str]]:
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs = [
        Document(page_content=r["text"],
                 metadata={"source_id": r["id"], "section": r["section"], "section_no": r["section_no"]})
        for r in rows
    ]
    # Weaviate object id는 UUID여야 한다. 같은 문장은 같은 UUID가 되도록 uuid5로 만든다.
    uuids = [str(uuid.uuid5(uuid.NAMESPACE_URL, r["id"])) for r in rows]
    return docs, uuids


def print_hits(title: str, hits: list[tuple[Document, float]]) -> None:
    print(f"\n{title}")
    for doc, score in hits:
        m = doc.metadata
        # 래퍼는 항상 collection.query.hybrid()를 부르므로 score는 하이브리드 '융합 점수'다.
        # 0~1로 정규화된 값이고 클수록 가깝다(거리가 아니다). 래퍼 docstring의 "Lower score"는 틀린 설명이다.
        print(f"  융합점수={score:.4f}  id={m['source_id']}  section={m['section']}  {doc.page_content[:50]}")


def main() -> None:
    # 로컬 Docker(8080 HTTP, 50051 gRPC)에 접속한다. v4 클라이언트는 검색에 gRPC를 쓴다.
    client = weaviate.connect_to_local()
    try:
        # ---- 1. 스키마 정의 + 래퍼로 저장 ----
        create_schema(client)

        embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
        # 같은 이름의 컬렉션이 이미 있으면 래퍼는 스키마를 만들지 않고 그대로 붙는다.
        # 없으면 _default_schema()로 {"class": index_name, "properties": [text_key(text)]}만 만들고,
        # 나머지 metadata(section, section_no 등)는 첫 insert 때 Weaviate 자동 스키마(auto-schema)가
        # 값을 보고 타입을 추측해 추가한다. 그러면 section_no가 int인지, section이 필터용 FIELD인지를
        # 우리가 정할 수 없다. 그래서 스키마를 먼저 직접 만든 것이다.
        store = WeaviateVectorStore(
            client=client, index_name=COLLECTION, text_key="text", embedding=embeddings
        )
        docs, uuids = load_documents()
        # add_documents → add_texts: Ollama로 임베딩한 뒤 client.batch로 object를 넣는다.
        store.add_documents(docs, uuids=uuids)
        total = client.collections.get(COLLECTION).aggregate.over_all(total_count=True).total_count
        print(f"\n[저장] {total}개 object 저장 (기대값 {len(docs)})")

        # ---- 2. 벡터 검색 ----
        # LangChain의 similarity_search는 내부적으로 항상 hybrid()를 부른다.
        # alpha를 안 주면 Weaviate 기본값(0.75 근처, 벡터+BM25 혼합)이 쓰이므로,
        # '순수 벡터 검색'을 하려면 alpha=1을 넘겨야 한다. kwargs는 그대로 hybrid()로 전달된다.
        print("\n===== [2] 벡터 검색 (래퍼, alpha=1) =====")
        for qid, q in QUESTIONS.items():
            hits = store.similarity_search_with_score(q, k=TOP_K, alpha=1)
            print_hits(f"{qid} {q}", hits)

        # 비교용: 래퍼를 거치지 않고 near_vector()를 직접 부르면 '거리'를 받을 수 있다.
        # 래퍼에는 near_vector 경로가 없다(직접 구현 필요) — LangChain 쪽 학습 포인트.
        print("\n[비교] Q1을 Weaviate 클라이언트 near_vector로 직접 검색")
        res = client.collections.get(COLLECTION).query.near_vector(
            embeddings.embed_query(QUESTIONS["Q1"]), limit=TOP_K,
            return_metadata=MetadataQuery(distance=True),
        )
        for o in res.objects:
            p = o.properties
            # distance는 코사인 거리(1 - 코사인 유사도)로, 작을수록 가깝다.
            print(f"  코사인거리={o.metadata.distance:.4f}  id={p['source_id']}  section={p['section']}  {p['text'][:50]}")

        # ---- 3. 하이브리드: alpha에 따른 순위 변화 ----
        # BM25 쪽에서 질의 "SMS 인증을 못 쓰는 이유"는 WORD 토크나이저로 [sms, 인증을, 못, 쓰는, 이유]가 된다.
        # 문서 s011 "문자 메시지(SMS) 인증은 ..."은 괄호가 구분자라 "sms"가 독립 토큰이 되어 정확히 매칭된다.
        # 반면 "인증을"과 "인증은"은 조사 때문에 다른 토큰이라 매칭되지 않는다(한국어 BM25의 약점).
        # 'SMS'가 들어간 문장은 s011 하나뿐이라 IDF가 커서 alpha=0에서도 s011이 1위일 가능성이 높다.
        print("\n===== [3] 하이브리드 alpha 비교 (Q2) =====")
        for alpha in (0, 0.5, 1):
            label = {0: "BM25만", 0.5: "반반", 1: "벡터만"}[alpha]
            hits = store.similarity_search_with_score(QUESTIONS["Q2"], k=TOP_K, alpha=alpha)
            print_hits(f"alpha={alpha} ({label})", hits)

        # ---- 4. 필터 ----
        # filters도 hybrid()로 그대로 전달된다. LangChain 공통 필터 문법이 아니라 Weaviate의 Filter 객체를 쓴다.
        # section은 FIELD 토크나이저라 문자열 전체가 같을 때만 매칭된다.
        print("\n===== [4] 필터: section == '비밀번호 정책' =====")
        hits = store.similarity_search_with_score(
            QUESTIONS["Q1"], k=TOP_K, alpha=1,
            filters=Filter.by_property("section").equal("비밀번호 정책"),
        )
        print_hits(f"Q1 {QUESTIONS['Q1']}", hits)
    finally:
        # ---- 5. 연결 종료 ----
        # v4 클라이언트는 gRPC 연결을 붙잡고 있으므로 꼭 닫는다(안 닫으면 ResourceWarning).
        client.close()


if __name__ == "__main__":
    main()
