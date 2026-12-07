"""
[주제] Neo4j 벡터 + 그래프 검색 — LangChain (LLMGraphTransformer + Neo4jVector)

학습 목표
- LLM으로 문서에서 지식 그래프(노드·관계)를 뽑아 Neo4j에 저장하고, 8B 모델의 추출 품질 한계를 눈으로 본다.
- Neo4j 내장 벡터 인덱스로 청크를 찾고, 그 청크와 연결된 엔티티를 그래프로 따라가 문맥을 넓힌다.

핵심 개념
- LLMGraphTransformer: Document → GraphDocument(nodes, relationships). LLM의 구조화 출력(도구 호출)으로
  허용된 노드 라벨·관계 타입만 뽑게 한다(strict_mode=True면 스키마 밖 결과를 버린다).
- add_graph_documents(include_source=True): 엔티티와 함께 원문 청크를 (:Document {id, text}) 노드로 저장하고
  (:Document)-[:MENTIONS]->(엔티티) 관계로 잇는다. 이 MENTIONS가 "벡터 → 그래프"로 건너가는 다리다.
- Neo4jVector.from_existing_graph: 이미 있는 노드(:Document)에 임베딩 속성을 채우고 벡터 인덱스를 만든다.
  벡터 DB를 따로 두지 않고 그래프 DB 하나에서 벡터 검색과 그래프 탐색을 함께 한다.

실행 미검증: 사용자 결정으로 Ollama·Neo4j에 접속해 실행하지 않았다(py_compile·import 확인만).

준비:  docker compose -f 03_database/10_neo4j_vector_graph/shared/docker-compose.yml up -d
실행:  PYTHONIOENCODING=utf-8 uv run python 03_database/10_neo4j_vector_graph/langchain/main.py
종료:  docker compose -f 03_database/10_neo4j_vector_graph/shared/docker-compose.yml down
대응 구현: ../llamaindex/main.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph, Neo4jVector
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "study-password")

DATA_PATH = Path("data/graph/company_org.txt")
INDEX_NAME = "chunk_vector"
TOP_K = 2

# 추출 스키마(LlamaIndex 구현과 동일). 스키마를 좁힐수록 8B 모델의 엉뚱한 라벨·관계가 줄어든다.
ALLOWED_NODES = ["Person", "Team", "Division", "Product", "Project", "Region", "Incident"]
ALLOWED_RELATIONSHIPS = [
    "REPORTS_TO", "LEADS", "MEMBER_OF", "PART_OF", "DEVELOPS", "WORKS_ON", "OPERATES", "RESPONDED_TO",
]

# 손으로 만든 정답 트리플 8개. (주어, 관계, 목적어) — 방향까지 맞아야 정답으로 센다.
GOLD_TRIPLES = [
    ("박서연", "LEADS", "플랫폼팀"),
    ("정하은", "WORKS_ON", "GPU 인스턴스 프로젝트"),
    ("플랫폼팀", "PART_OF", "기술본부"),
    ("인프라팀", "OPERATES", "서울 리전"),
    ("이준호", "LEADS", "기술본부"),
    ("이준호", "REPORTS_TO", "김도윤"),
    ("정하은", "MEMBER_OF", "플랫폼팀"),
    ("플랫폼팀", "DEVELOPS", "한빛DB"),
]

QUESTIONS = ["GPU 프로젝트는 누가 맡고 있어?", "정하은의 상사의 상사는 누구야?"]

# 청크에 연결된 엔티티(MENTIONS)에서 1~2홉 이웃 관계를 트리플로 펼친다.
# MENTIONS는 청크↔엔티티 다리일 뿐이라 이웃 탐색에서는 제외한다(안 그러면 다른 청크로 새어 나간다).
NEIGHBOR_CYPHER = """
MATCH (d:Document)-[:MENTIONS]->(e)
WHERE d.id IN $chunk_ids
MATCH p = (e)-[rels*1..2]-(nb)
WHERE all(r IN rels WHERE type(r) <> 'MENTIONS')
UNWIND relationships(p) AS r
RETURN DISTINCT startNode(r).id AS source, type(r) AS rel, endNode(r).id AS target
ORDER BY source, rel, target
"""


def load_chunks() -> list[Document]:
    """줄 2개씩 묶어 5개 청크를 만든다(LlamaIndex 구현과 같은 분할).

    metadata["id"]를 직접 주면 add_graph_documents가 Document 노드의 id로 쓴다(없으면 md5 해시).
    읽기 쉬운 id가 있어야 5단계에서 청크 → 엔티티 Cypher를 쓰기 편하다.
    """
    lines = [ln for ln in DATA_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [
        Document(page_content="\n".join(lines[i:i + 2]), metadata={"id": f"chunk-{i // 2}"})
        for i in range(0, len(lines), 2)
    ]


def norm(name: str) -> str:
    """공백 차이와 대소문자 차이를 흡수한다. LLMGraphTransformer가 노드 id에 .title()을 적용해 '한빛DB'가 '한빛Db'가 되기 때문."""
    return "".join(str(name).split()).casefold()


def extract_and_store(graph: Neo4jGraph, llm: ChatOllama, chunks: list[Document]) -> None:
    """[2단계 추출·저장] 청크마다 LLM을 불러 노드·관계를 뽑고 Neo4j에 넣는다."""
    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
        strict_mode=True,
    )
    graph_docs = transformer.convert_to_graph_documents(chunks)
    # include_source=True → (:Document)-[:MENTIONS]->(엔티티) 생성. 이게 없으면 벡터 결과에서 그래프로 못 건너간다.
    graph.add_graph_documents(graph_docs, include_source=True)

    n_nodes = sum(len(g.nodes) for g in graph_docs)
    n_rels = sum(len(g.relationships) for g in graph_docs)
    print(f"\n[2] 추출 결과(청크별 합계, 중복 포함): 노드 {n_nodes}개, 관계 {n_rels}개")
    db = graph.query(
        "MATCH (n) WHERE NOT n:Document WITH count(n) AS nodes "
        "MATCH ()-[r]->() WHERE type(r) <> 'MENTIONS' RETURN nodes, count(r) AS rels"
    )[0]
    print(f"    DB에 저장된 엔티티 노드 {db['nodes']}개, 관계 {db['rels']}개 (같은 id는 MERGE로 합쳐짐)")
    print("    예시 트리플 10개")
    rows = graph.query(
        "MATCH (s)-[r]->(t) WHERE type(r) <> 'MENTIONS' "
        "RETURN s.id AS s, labels(s)[0] AS sl, type(r) AS r, t.id AS t, labels(t)[0] AS tl LIMIT 10"
    )
    for row in rows:
        print(f"  ({row['s']}:{row['sl']}) -[{row['r']}]-> ({row['t']}:{row['tl']})")


def check_quality(graph: Neo4jGraph) -> None:
    """[3단계 추출 품질] 정답 트리플 8개 중 DB에 있는 개수를 센다."""
    rows = graph.query(
        "MATCH (s)-[r]->(t) WHERE type(r) <> 'MENTIONS' RETURN s.id AS s, type(r) AS r, t.id AS t"
    )
    extracted = {(norm(x["s"]), x["r"], norm(x["t"])) for x in rows}
    print("\n[3] 추출 품질(정답 트리플과 비교, 공백 제거 후 일치)")
    hit = 0
    for s, r, t in GOLD_TRIPLES:
        ok = (norm(s), r, norm(t)) in extracted
        hit += ok
        print(f"  [{'O' if ok else 'X'}] ({s}, {r}, {t})")
    print(f"  맞은 개수: {hit}/{len(GOLD_TRIPLES)}")


def build_vector_store(embeddings: OllamaEmbeddings) -> Neo4jVector:
    """[4단계 벡터 인덱스] 2단계에서 생긴 :Document 노드에 bge-m3 임베딩을 채우고 벡터 인덱스를 만든다.

    from_documents와 달리 노드를 새로 만들지 않는다 → 엔티티와 MENTIONS로 이어진 그 노드를 그대로 검색한다.
    """
    return Neo4jVector.from_existing_graph(
        embedding=embeddings,
        url=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        index_name=INDEX_NAME,
        node_label="Document",
        text_node_properties=["text"],
        embedding_node_property="embedding",
        # 기본 retrieval_query는 metadata에서 id를 지운다. 5단계에서 id가 필요하므로 직접 지정한다.
        # retrieval_query는 벡터 검색이 돌려준 `node`, `score` 뒤에 이어 붙는 Cypher다.
        retrieval_query="RETURN node.text AS text, score, {id: node.id} AS metadata",
    )


def search_chunks(store: Neo4jVector, question: str) -> list[Document]:
    """질문과 가까운 청크 top_k개를 점수와 함께 출력한다."""
    results = store.similarity_search_with_score(question, k=TOP_K)
    print(f"\n[4] 벡터 검색 top_k={TOP_K}: {question}")
    for doc, score in results:
        print(f"  ({score:.4f}) [{doc.metadata['id']}] {doc.page_content.replace(chr(10), ' / ')}")
    return [doc for doc, _ in results]


def expand_with_graph(graph: Neo4jGraph, chunks: list[Document]) -> list[str]:
    """[5단계 벡터 + 그래프] 찾은 청크 → MENTIONS → 엔티티 → 1~2홉 이웃 관계를 Cypher로 가져온다.

    벡터 검색만으로는 '정하은 → 박서연'(1번 청크)과 '박서연 → 이준호'(2번 청크)가 다른 청크에 흩어져
    있으면 한쪽만 잡힐 수 있다. 그래프 이웃을 붙이면 청크 경계를 넘는 다단계 관계가 문맥에 들어온다.
    """
    rows = graph.query(NEIGHBOR_CYPHER, params={"chunk_ids": [c.metadata["id"] for c in chunks]})
    triples = [f"({r['source']}) -[{r['rel']}]-> ({r['target']})" for r in rows]
    print(f"  [5] 그래프 확장: 연결된 엔티티의 1~2홉 관계 {len(triples)}개")
    for t in triples:
        print(f"    {t}")
    return triples


def answer(llm: ChatOllama, question: str, chunks: list[Document], triples: list[str]) -> None:
    """[6단계 답변] 청크 원문 + 그래프 트리플을 문맥으로 LLM이 답한다.

    정답: '박서연' / '이준호'(정하은 → 박서연 → 이준호). 다만 2단계에서 8B 모델이 관계를 빠뜨리거나
    방향을 뒤집으면(예: LEADS 대신 MEMBER_OF만 추출) 그래프 문맥이 비어 오답이 나올 수 있다.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "아래 문맥만 근거로 한국어로 짧게 답하라. 문맥에 없으면 모른다고 답하라.\n\n"
                   "[문서]\n{chunks}\n\n[그래프 관계]\n{triples}"),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({
        "chunks": "\n".join(c.page_content for c in chunks),
        "triples": "\n".join(triples) or "(없음)",
        "question": question,
    })
    print(f"  [6] 답변: {result.strip()}")


def main() -> None:
    print(f"[접속] {NEO4J_URI} (user={NEO4J_USERNAME}), LLM={LLM_MODEL}, EMBED={EMBED_MODEL}")
    # reasoning=False: qwen3의 <think> 추론을 끈다. 구조화 출력(그래프 추출)에 추론 텍스트가 섞이지 않게.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    graph = Neo4jGraph(url=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD, refresh_schema=False)

    try:
        # [1단계 초기화] 노드·관계를 지우고, 이전 실행의 벡터 인덱스도 지워 차원·데이터가 섞이지 않게 한다.
        graph.query("MATCH (n) DETACH DELETE n")
        graph.query(f"DROP INDEX {INDEX_NAME} IF EXISTS")
        chunks = load_chunks()
        print(f"\n[1] 초기화 완료. 청크 {len(chunks)}개 준비")

        extract_and_store(graph, llm, chunks)
        check_quality(graph)

        store = build_vector_store(embeddings)
        for question in QUESTIONS:
            found = search_chunks(store, question)
            triples = expand_with_graph(graph, found)
            answer(llm, question, found, triples)
    finally:
        graph.close()


if __name__ == "__main__":
    main()
