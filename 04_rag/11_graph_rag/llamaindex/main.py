"""
[주제] Graph RAG (Text2Cypher) vs 문장 벡터 RAG — LlamaIndex

학습 목표
- LLM이 그래프 스키마를 보고 Cypher를 써서 Neo4j에 질의하는 Graph RAG(Text2Cypher)를 만든다.
- 여러 단계 관계(상사의 상사), 집계(팀 수), 관계 2개를 잇는 질문에서 문장 벡터 RAG와 답을 나란히 비교한다.
- Cypher 생성이 틀리거나(문법·방향·라벨 오류) 쓰기 질의가 나올 위험과 그 방어(읽기 전용 검사)를 본다.

핵심 개념
- Neo4jPropertyGraphStore: Neo4j를 LlamaIndex "속성 그래프 저장소"로 감싼 클래스.
  get_schema_str()이 LLM 프롬프트에 넣을 스키마 문자열을 만든다.
- PropertyGraphIndex.from_existing: 이미 채워진 그래프 DB에 인덱스 객체만 붙인다(추출·적재 없음).
- TextToCypherRetriever: 질문+스키마 → LLM이 Cypher 생성 → structured_query로 실행 → 결과를 노드 하나로 반환.
  cypher_validator 훅이 생성된 Cypher를 실행 직전에 받는다. 여기서 출력·코드 블록 제거·읽기 전용 검사를 한다.
- 답변은 RetrieverQueryEngine의 response_synthesizer가 GRAPH_ANSWER_PROMPT로 만든다.
  LangChain의 GraphCypherQAChain(cypher 생성 → 실행 → qa_prompt)과 같은 3단계를 LlamaIndex는
  retriever(생성+실행)와 synthesizer(답변)로 나눠 갖는다.

비교 기준선: data/graph/company_org.txt 한 줄 = 청크 하나(org-00~org-09), bge-m3 + 인메모리 벡터 검색 top 3.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
준비: docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml up -d
실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/11_graph_rag/llamaindex/main.py
종료: docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml down
대응 구현: ../langchain/main.py
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import PromptTemplate, Settings, VectorStoreIndex, get_response_synthesizer
from llama_index.core.indices.property_graph import PropertyGraphIndex, TextToCypherRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.schema import TextNode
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

# compose와 seed는 09번 주제 것을 그대로 쓴다(이 폴더에 복사하지 않음).
SEED_PATH = Path("03_database/09_graph_db_basics/shared/seed.cypher")
ORG_PATH = Path("data/graph/company_org.txt")
TOP_K = 3
MAX_ROWS = 10

QUESTIONS = [
    "정하은의 상사의 상사는 누구인가요?",  # 다단계
    "기술본부에 속한 팀은 몇 개인가요?",  # 집계
    "서울 리전 장애에 대응한 팀의 팀장은 누구인가요?",  # 관계 2개
]

# 아래 세 프롬프트는 두 구현이 같은 문구. LlamaIndex 응답 합성기가 채우는 변수 이름에 맞춰
# ANSWER_PROMPT·GRAPH_ANSWER_PROMPT의 {context}·{question}만 {context_str}·{query_str}로 바꿨다.
# CYPHER_PROMPT는 TextToCypherRetriever가 schema=·question=으로 채우므로 명세 변수 그대로다.
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context_str}\n\n질문: {query_str}"
)
CYPHER_PROMPT = (
    "다음 Neo4j 그래프 스키마만 사용해 질문에 답하는 Cypher 질의 하나를 써라. 설명이나 코드 블록 표시 없이 Cypher만 출력하라."
    "\n\n스키마:\n{schema}\n\n질문: {question}"
)
GRAPH_ANSWER_PROMPT = (
    "다음 Cypher 질의 결과만 근거로 질문에 한국어로 답하라. 결과가 비어 있으면 \"그래프에서 찾을 수 없습니다\"라고 답하라."
    "\n\n질의 결과:\n{context_str}\n\n질문: {query_str}"
)

# 읽기 전용 확인. LLM이 만든 Cypher는 신뢰할 수 없는 입력이므로 쓰기 키워드가 있으면 실행하지 않는다.
# (두 구현 같은 정규식. 단어 경계로 찾아 'created' 같은 속성 이름은 걸리지 않게 한다)
WRITE_PATTERN = re.compile(r"\b(CREATE|MERGE|DELETE|SET|REMOVE|DROP)\b", re.IGNORECASE)


class WriteQueryBlocked(Exception):
    """생성된 Cypher에 쓰기 키워드가 있어 실행을 막았다."""


def check_cypher(cypher: str) -> str:
    """TextToCypherRetriever의 cypher_validator 훅. 반환값이 그대로 실행된다.

    LangChain GraphCypherQAChain은 ```로 감싼 응답에서 Cypher만 뽑아 내는 처리를 내장하지만,
    LlamaIndex는 LLM 응답을 그대로 실행하므로 같은 정리를 여기서 직접 한다.
    """
    cypher = cypher.strip()
    if cypher.startswith("```"):  # 프롬프트로 금지해도 8B 모델은 코드 블록을 붙이곤 한다
        cypher = re.sub(r"^```\w*\s*|\s*```$", "", cypher).strip()
    print(f"  생성된 Cypher:\n    {cypher.replace(chr(10), chr(10) + '    ')}")
    if WRITE_PATTERN.search(cypher):
        raise WriteQueryBlocked(f"쓰기 키워드 발견 → 실행하지 않음: {WRITE_PATTERN.search(cypher).group(0)}")
    return cypher


# ---------------------------------------------------------------- 1) 그래프 적재
def load_seed_statements() -> list[str]:
    """seed.cypher를 ';' 기준으로 나눈다. 드라이버는 한 번에 문장 하나만 실행하기 때문이다."""
    # shortcut: 문자열 값 안에 ';'가 있으면 잘못 나뉜다. seed에 그런 값이 생기면 파서를 쓴다.
    text = SEED_PATH.read_text(encoding="utf-8")
    return [s.strip() for s in text.split(";") if s.strip()]


def init_graph(graph_store: Neo4jPropertyGraphStore) -> None:
    """기존 데이터를 지우고 seed를 넣은 뒤, 스키마를 다시 읽어 출력한다."""
    graph_store.structured_query("MATCH (n) DETACH DELETE n")
    for stmt in load_seed_statements():
        graph_store.structured_query(stmt)
    counts = graph_store.structured_query(
        "MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes, count(r) AS rels"
    )
    print(f"seed 적재 완료: {counts}")
    # refresh=True로 한 번 읽어 두면 캐시된다. TextToCypherRetriever는 매 질문 get_schema_str()(캐시)을 쓴다.
    print("\n[LLM에 보여 줄 스키마: get_schema_str]")
    print(graph_store.get_schema_str(refresh=True))


# ---------------------------------------------------------------- 2) 벡터 RAG 기준선
def build_vector_engine():
    """company_org.txt 한 줄 = TextNode 하나. 프롬프트 문맥은 "[org-NN] 본문" 형식."""
    lines = [ln.strip() for ln in ORG_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    nodes = [
        TextNode(
            id_=f"org-{i:02d}",
            text=line,
            metadata={"id": f"org-{i:02d}"},
            excluded_embed_metadata_keys=["id"],  # 임베딩은 본문만
            metadata_template="[{value}]",  # LLM 문맥에서 "[org-00] 본문"이 되게
            text_template="{metadata_str} {content}",
        )
        for i, line in enumerate(lines)
    ]
    print(f"벡터 RAG 청크 수: {len(nodes)} ({nodes[0].id_} ~ {nodes[-1].id_})")
    index = VectorStoreIndex(nodes)  # 기본 SimpleVectorStore(메모리, 코사인 유사도)
    return index.as_query_engine(similarity_top_k=TOP_K, text_qa_template=PromptTemplate(ANSWER_PROMPT))


def ask_vector(engine, question: str) -> tuple[str, list[str]]:
    response = engine.query(question)
    for sn in response.source_nodes:
        print(f"  - [{sn.node.id_}] score={sn.score:.4f} (코사인 유사도) | {sn.node.text[:60]!r}")
    return str(response).strip(), [sn.node.id_ for sn in response.source_nodes]


# ---------------------------------------------------------------- 3) Graph RAG
class RowLimitedTextToCypherRetriever(TextToCypherRetriever):
    """답변 문맥을 LangChain(top_k=10)과 맞춘다: 결과 행만, 최대 MAX_ROWS개.

    include_raw_response_as_metadata=True면 metadata의 query(Cypher)·response가 LLM 문맥에도 붙으므로 뺀다.
    metadata["response"]에는 전체 행을 남겨 print에서 행 수를 보인다.
    """

    def retrieve_from_graph(self, query_bundle):
        nodes = super().retrieve_from_graph(query_bundle)
        for n in nodes:
            n.node.set_content(str((n.node.metadata.get("response") or [])[:MAX_ROWS]))
            n.node.excluded_llm_metadata_keys = ["query", "response"]
        return nodes


def build_graph_engine(graph_store: Neo4jPropertyGraphStore, llm: Ollama) -> RetrieverQueryEngine:
    # embed_kg_nodes=False: 이미 있는 그래프에 붙이기만 하므로 노드 임베딩을 만들지 않는다.
    # use_async=False: PGRetriever가 동기 경로로 돌게 해 예외가 그대로 이 파일까지 올라오게 한다.
    index = PropertyGraphIndex.from_existing(
        property_graph_store=graph_store, llm=llm, embed_kg_nodes=False, use_async=False
    )
    cypher_retriever = RowLimitedTextToCypherRetriever(
        graph_store,
        llm=llm,
        text_to_cypher_template=PromptTemplate(CYPHER_PROMPT),
        cypher_validator=check_cypher,
        # 기본 응답 템플릿은 "Generated Cypher query: ...\n\nCypher Response: ..."라 Cypher까지 문맥에 들어간다.
        # 명세대로 질의 결과만 근거로 삼게 결과 행만 남긴다.
        response_template="{response}",
        include_raw_response_as_metadata=True,  # metadata["query"], ["response"]로 행을 꺼내 print
    )
    # PGRetriever: 여러 sub-retriever(여기선 Text2Cypher 하나)의 결과를 모으는 그래프 검색기.
    retriever = index.as_retriever(sub_retrievers=[cypher_retriever])
    synthesizer = get_response_synthesizer(llm=llm, text_qa_template=PromptTemplate(GRAPH_ANSWER_PROMPT))
    return RetrieverQueryEngine(retriever, response_synthesizer=synthesizer)


def ask_graph(engine: RetrieverQueryEngine, question: str) -> str:
    try:
        response = engine.query(question)
    except WriteQueryBlocked as e:
        print(f"  {e}")
        return "(실행 거부: 쓰기 질의)"
    except Exception as e:  # Cypher 문법·라벨 오류 등. 생성 실패 위험을 보이려 잡고 다음 질문으로 간다
        print(f"  Cypher 오류: {type(e).__name__}: {e}")
        return "(Cypher 오류)"
    rows = response.source_nodes[0].node.metadata.get("response", []) if response.source_nodes else []
    print(f"  질의 결과 행 {len(rows)}개 (최대 {MAX_ROWS}개 표시)")
    for row in rows[:MAX_ROWS]:
        print(f"    {row}")
    return str(response).strip()


def main() -> None:
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,  # qwen3의 <think> 추론 출력 끔
        request_timeout=120.0,
    )
    Settings.llm = llm
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    print(f"=== 1) Neo4j 접속·seed 적재: {NEO4J_URI} ===")
    # refresh_schema=False: 접속 시점엔 비어 있을 수 있으니 스키마는 seed 후 읽는다.
    # create_indexes=False: PropertyGraphIndex용 __Entity__ 인덱스는 Text2Cypher에 필요 없다.
    graph_store = Neo4jPropertyGraphStore(
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        url=NEO4J_URI,
        refresh_schema=False,
        create_indexes=False,
    )
    try:
        init_graph(graph_store)

        print("\n=== 2) 벡터 RAG 기준선 ===")
        vector_engine = build_vector_engine()
        graph_engine = build_graph_engine(graph_store, llm)

        results = []
        for q in QUESTIONS:
            print(f"\n=== 질문: {q} ===")
            print("[벡터 RAG] 검색 top 3")
            vector_answer, vector_ids = ask_vector(vector_engine, q)
            print(f"  답변: {vector_answer}")
            print("[Graph RAG] Text2Cypher")
            graph_answer = ask_graph(graph_engine, q)
            print(f"  답변: {graph_answer}")
            results.append((q, vector_answer, vector_ids, graph_answer))

        print("\n=== 3) 질문별 답변 나란히 보기 ===")
        for q, va, ids, ga in results:
            print(f"Q: {q}\n  벡터 RAG : {va}\n    근거: {ids}\n  Graph RAG: {ga}\n")
    finally:
        graph_store.close()


if __name__ == "__main__":
    main()
