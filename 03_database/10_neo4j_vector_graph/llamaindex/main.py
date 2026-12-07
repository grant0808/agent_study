"""
[주제] Neo4j 벡터 + 그래프 검색 — LlamaIndex

학습 목표
- LLM으로 문서에서 지식 그래프(엔티티·관계)를 추출해 Neo4j에 저장하고, 8B 모델의 추출 품질을 정답과 비교해 본다.
- Neo4j 내장 벡터 인덱스로 청크를 찾고, 찾은 엔티티에서 그래프를 따라가 문맥을 넓히는 '벡터 + 그래프' 검색을 해 본다.

핵심 개념
- PropertyGraphIndex: 문서 → (kg_extractors로) 엔티티·관계 추출 → 그래프 저장소에 넣는 LlamaIndex 인덱스.
  청크 원문(Chunk 노드)과 엔티티(__Entity__ 노드)를 MENTIONS 관계로 이어 함께 저장한다.
- SchemaLLMPathExtractor: 허용할 엔티티 타입·관계 타입을 정해 주고 LLM에 구조화 출력으로 트리플을 뽑게 하는 추출기.
  strict=True면 스키마 밖의 타입은 버린다.
- Neo4jPropertyGraphStore: Neo4j를 PropertyGraphIndex의 저장소로 쓰는 클래스. __Entity__.embedding에 벡터 인덱스를 자동으로 만든다.
- VectorContextRetriever: 질문 임베딩으로 "엔티티" 벡터를 찾고, 그 엔티티에서 path_depth 홉만큼 관계를 따라가 트리플을 돌려준다.
  include_text=True면 트리플이 나온 원문 청크도 함께 붙인다.

사전 준비(루트에서): docker compose -f 03_database/10_neo4j_vector_graph/shared/docker-compose.yml up -d
실행: PYTHONIOENCODING=utf-8 uv run python 03_database/10_neo4j_vector_graph/llamaindex/main.py
종료: docker compose -f 03_database/10_neo4j_vector_graph/shared/docker-compose.yml down
대응 구현: ../langchain/main.py
"""
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from llama_index.core import Document, PropertyGraphIndex, Settings, get_response_synthesizer
from llama_index.core.indices.property_graph import SchemaLLMPathExtractor, VectorContextRetriever
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.llms.ollama import Ollama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "study-password")

DATA_PATH = Path("data/graph/company_org.txt")
TOP_K = 2
VECTOR_QUESTION = "GPU 프로젝트는 누가 맡고 있어?"
QUESTIONS = ["GPU 프로젝트는 누가 맡고 있어?", "정하은의 상사의 상사는 누구야?"]
# 정답: 박서연 / 이준호(정하은 → 박서연 → 이준호). 추출 품질이 낮으면 LLM 답도 틀릴 수 있다.

# 추출 스키마(LangChain 구현과 동일). SchemaLLMPathExtractor는 타입 목록을 Literal로 받는다.
ENTITIES = Literal["Person", "Team", "Division", "Product", "Project", "Region", "Incident"]
RELATIONS = Literal[
    "REPORTS_TO", "LEADS", "MEMBER_OF", "PART_OF", "DEVELOPS", "WORKS_ON", "OPERATES", "RESPONDED_TO"
]
# kg_validation_schema를 주지 않으면 라이브러리 기본 스키마(PERSON, ORGANIZATION ...)로 검증한다.
# LangChain의 allowed_relationships(문자열 목록)는 "어떤 타입끼리"는 제한하지 않으므로,
# 공정한 비교를 위해 여기서도 모든 엔티티 타입에 모든 관계를 허용한다.
VALIDATION_SCHEMA = {e: list(RELATIONS.__args__) for e in ENTITIES.__args__}

# 손으로 만든 정답 트리플 8개. 본문에 직접 쓰인 사실만 골랐다(방향까지 맞아야 정답).
GOLD_TRIPLES = [
    ("박서연", "LEADS", "플랫폼팀"),
    ("정하은", "WORKS_ON", "GPU 인스턴스 프로젝트"),
    ("플랫폼팀", "PART_OF", "기술본부"),
    ("인프라팀", "OPERATES", "서울 리전"),
    ("이준호", "REPORTS_TO", "김도윤"),
    ("이준호", "LEADS", "기술본부"),
    ("정하은", "MEMBER_OF", "플랫폼팀"),
    ("플랫폼팀", "DEVELOPS", "한빛DB"),
]

CHUNK_INDEX = "chunk_vector"


def norm(name: str) -> str:
    """공백 차이와 대소문자 차이를 흡수한다(LangChain 구현과 같은 규칙)."""
    return "".join(str(name).split()).casefold()


def load_documents() -> list[Document]:
    """company_org.txt를 2줄씩 묶어 5개 문서로 만든다(LangChain 구현과 같은 분할)."""
    lines = [l for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [Document(text="\n".join(lines[i : i + 2])) for i in range(0, len(lines), 2)]


def main() -> None:
    # temperature=0으로 추출 결과를 최대한 재현 가능하게, thinking=False로 qwen3 추론 출력을 끈다.
    Settings.llm = Ollama(
        model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, thinking=False, request_timeout=300.0
    )
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    graph_store = Neo4jPropertyGraphStore(username=NEO4J_USERNAME, password=NEO4J_PASSWORD, url=NEO4J_URI)
    try:
        # 1. [초기화] -----------------------------------------------------------
        print("=== 1. 초기화: 기존 데이터 삭제 ===")
        graph_store.structured_query("MATCH (n) DETACH DELETE n")
        # DETACH DELETE는 인덱스를 지우지 않는다. LangChain 구현이 같은 이름으로 :Document에 만든 인덱스가 남아 있으면
        # 아래 CREATE ... IF NOT EXISTS가 아무것도 하지 않아 청크 검색이 비게 된다.
        graph_store.structured_query(f"DROP INDEX {CHUNK_INDEX} IF EXISTS")

        # 2. [추출·저장] --------------------------------------------------------
        print("\n=== 2. LLM 그래프 추출 → Neo4j 저장 ===")
        extractor = SchemaLLMPathExtractor(
            llm=Settings.llm,
            possible_entities=ENTITIES,
            possible_relations=RELATIONS,
            kg_validation_schema=VALIDATION_SCHEMA,
            strict=True,
        )
        # 문서가 2줄씩이라 기본 SentenceSplitter(1024 토큰)를 거쳐도 문서 1개 = 청크 1개로 유지된다.
        # embed_kg_nodes=True: 청크와 엔티티 모두 bge-m3로 임베딩해 Neo4j 노드의 embedding 속성에 넣는다.
        index = PropertyGraphIndex.from_documents(
            load_documents(),
            kg_extractors=[extractor],
            property_graph_store=graph_store,
            embed_kg_nodes=True,
            show_progress=True,
        )

        triples = graph_store.structured_query(
            "MATCH (a:__Entity__)-[r]->(b:__Entity__) "
            "RETURN a.name AS s, type(r) AS r, b.name AS o ORDER BY s, r, o"
        )
        n_entities = graph_store.structured_query("MATCH (e:__Entity__) RETURN count(e) AS n")[0]["n"]
        print(f"엔티티 노드 {n_entities}개, 엔티티 사이 관계 {len(triples)}개 (MENTIONS 제외)")
        print("[예시 트리플 10개]")
        for t in triples[:10]:
            print(f"    ({t['s']}) -[{t['r']}]-> ({t['o']})")

        # 3. [추출 품질] --------------------------------------------------------
        print("\n=== 3. 추출 품질: 정답 트리플 8개와 비교 ===")
        extracted = {(norm(t["s"]), t["r"], norm(t["o"])) for t in triples}
        hits = 0
        for s, r, o in GOLD_TRIPLES:
            ok = (norm(s), r, norm(o)) in extracted
            hits += ok
            print(f"    [{'O' if ok else 'X'}] ({s}) -[{r}]-> ({o})")
        print(f"맞은 개수: {hits}/{len(GOLD_TRIPLES)}")

        # 4. [벡터 인덱스] ------------------------------------------------------
        # Neo4jPropertyGraphStore가 자동으로 만드는 벡터 인덱스는 __Entity__.embedding뿐이다.
        # 청크 임베딩은 Chunk.embedding에 저장만 되고 인덱스가 없으므로, 청크 검색용 인덱스는 Cypher로 직접 만든다.
        # (LangChain Neo4jVector는 청크 인덱스를 만들어 주는 쪽이라 이 차이가 학습 포인트다.)
        print(f"\n=== 4. 청크 벡터 검색 (top_k={TOP_K}) ===")
        graph_store.structured_query(
            f"CREATE VECTOR INDEX {CHUNK_INDEX} IF NOT EXISTS FOR (c:Chunk) ON c.embedding "
            "OPTIONS {indexConfig: {`vector.dimensions`: 1024, `vector.similarity_function`: 'cosine'}}"
        )
        graph_store.structured_query("CALL db.awaitIndexes()")  # 인덱스는 비동기로 채워지므로 다 찰 때까지 기다린다.
        chunks = graph_store.structured_query(
            f"CALL db.index.vector.queryNodes('{CHUNK_INDEX}', $k, $emb) YIELD node, score "
            "RETURN node.text AS text, score",
            param_map={"k": TOP_K, "emb": Settings.embed_model.get_query_embedding(VECTOR_QUESTION)},
        )
        print(f"질문: {VECTOR_QUESTION}")
        for c in chunks:
            print(f"    [{c['score']:.4f}] {c['text']}")

        # 5~6. [벡터 + 그래프] → [답변] ----------------------------------------
        # VectorContextRetriever: 질문과 가까운 엔티티 top_k개 → path_depth=1 홉 이웃 트리플 + 원문 청크.
        # 청크 → MENTIONS → 엔티티 → 이웃을 Cypher로 직접 쓰는 LangChain 구현과 달리, 이 경로를 라이브러리가 대신 걷는다.
        # "상사의 상사"는 2홉 질문이라 path_depth=1과 추출 품질에 따라 답이 틀릴 수 있다.
        retriever = index.as_retriever(
            sub_retrievers=[
                VectorContextRetriever(
                    graph_store=graph_store,
                    embed_model=Settings.embed_model,
                    include_text=True,
                    similarity_top_k=TOP_K,
                    path_depth=1,
                )
            ]
        )
        synthesizer = get_response_synthesizer(llm=Settings.llm)
        for q in QUESTIONS:
            print(f"\n=== 5. 벡터 + 그래프 검색: {q} ===")
            nodes = retriever.retrieve(q)
            for n in nodes:
                print(f"    [{n.score}] {n.node.get_content()}")
            print(f"=== 6. 답변: {q} ===")
            print("   ", synthesizer.synthesize(q, nodes))
    finally:
        graph_store.close()


if __name__ == "__main__":
    main()
