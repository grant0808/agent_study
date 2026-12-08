"""
[주제] Graph RAG(Text2Cypher) vs 문장 벡터 RAG — LangChain (langchain-neo4j)

학습 목표
- LLM이 그래프 스키마를 보고 Cypher를 직접 써서 Neo4j에 질의하는 Graph RAG(Text2Cypher)를 만든다.
- 다단계 관계(상사의 상사), 집계(팀 수), 관계 2개를 잇는 질문에서 문장 벡터 RAG와 답을 나란히 비교한다.
  벡터 RAG는 "비슷한 문장 3개"만 보므로, 답이 여러 문장에 흩어져 있거나 세어야 하는 질문에 약하다.
- 반대로 Graph RAG는 LLM이 Cypher를 잘못 쓰면(없는 라벨, 방향 반대, 문법 오류) 아무것도 못 찾는다.
  생성된 Cypher를 print해 그 실패 위험을 눈으로 본다.

핵심 개념
- Neo4jGraph: neo4j 드라이버 래퍼. .query()는 list[dict], .schema는 LLM 프롬프트용 스키마 문자열.
- GraphCypherQAChain: [질문+스키마 → Cypher 생성] → [Neo4j 실행] → [결과+질문 → 답변]을 묶은 체인.
  return_intermediate_steps=True면 생성된 Cypher와 질의 결과(context)를 함께 돌려준다.
- validate_cypher=True: CypherQueryCorrector가 스키마와 비교해 관계 방향이 거꾸로면 고치고,
  고칠 수 없으면 질의를 빈 문자열로 만든다(그러면 체인은 실행하지 않고 빈 결과로 답한다).
- allow_dangerous_requests=True: LLM이 만든 Cypher를 DB에 그대로 실행한다는 데 동의하는 플래그.
  체인 자체에는 쓰기 질의를 막는 장치가 없어서, 여기서는 그래프 객체의 query()를 감싸
  CREATE·MERGE·DELETE·SET·REMOVE·DROP이 있으면 실행하지 않는다(ReadOnlyNeo4jGraph).
  실제 서비스에서는 읽기 전용 DB 계정을 쓰는 것이 더 확실하다.

준비:  docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml up -d
실행:  PYTHONIOENCODING=utf-8 uv run python 04_rag/11_graph_rag/langchain/main.py
종료:  docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml down
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 Ollama·Neo4j 접속 없이 작성, py_compile·import까지만 확인)
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "study-password")

SEED_PATH = Path("03_database/09_graph_db_basics/shared/seed.cypher")
ORG_TEXT_PATH = Path("data/graph/company_org.txt")  # seed.cypher가 손으로 옮긴 원문
TOP_K = 3
MAX_ROWS = 10

# 두 구현이 글자 단위로 같아야 하는 프롬프트.
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context}\n\n질문: {question}"
)
CYPHER_PROMPT = (
    "다음 Neo4j 그래프 스키마만 사용해 질문에 답하는 Cypher 질의 하나를 써라. 설명이나 코드 블록 표시 없이 Cypher만 출력하라."
    "\n\n스키마:\n{schema}\n\n질문: {question}"
)
GRAPH_ANSWER_PROMPT = (
    "다음 Cypher 질의 결과만 근거로 질문에 한국어로 답하라. 결과가 비어 있으면 \"그래프에서 찾을 수 없습니다\"라고 답하라."
    "\n\n질의 결과:\n{context}\n\n질문: {question}"
)

QUESTIONS = [
    "정하은의 상사의 상사는 누구인가요?",  # 다단계: 정하은 → 박서연 → 이준호
    "기술본부에 속한 팀은 몇 개인가요?",  # 집계: 3개
    "서울 리전 장애에 대응한 팀의 팀장은 누구인가요?",  # 관계 2개: 인프라팀(한예린), 보안팀(최민재)
]

# 쓰기 키워드 검사(LlamaIndex 구현과 같은 정규식). \b로 OFFSET·dataset 같은 단어 안의 SET은 걸리지 않는다.
WRITE_PATTERN = re.compile(r"\b(CREATE|MERGE|DELETE|SET|REMOVE|DROP)\b", re.IGNORECASE)


class ReadOnlyNeo4jGraph(Neo4jGraph):
    """read_only가 켜지면 쓰기 키워드가 든 Cypher를 실행하지 않는 Neo4jGraph.

    GraphCypherQAChain은 생성한 Cypher를 곧바로 self.graph.query()로 실행하고, 그 사이에 끼어들
    훅이 없다. 그래서 실행 직전 지점인 query()를 감싼다. last_query는 체인이 예외로 끝나도
    생성된 Cypher를 print하려고 남겨 둔다(예외가 나면 intermediate_steps를 받을 수 없다).
    """

    read_only = False  # seed 적재·스키마 조회 동안은 꺼 두고, 체인을 만든 뒤 켠다.
    last_query = ""

    def query(self, query: str, params: dict | None = None, session_params: dict | None = None):
        if self.read_only:
            self.last_query = query
            if WRITE_PATTERN.search(query):
                raise PermissionError("쓰기 키워드가 있어 실행하지 않음(읽기 전용)")
        return super().query(query, params, session_params)


def preview(text: str, n: int = 60) -> str:
    """본문 앞 n자를 한 줄로 보여 준다."""
    return text[:n].replace("\n", "⏎")


# ---------------------------------------------------------------- 그래프 준비
def load_seed_statements() -> list[str]:
    """seed.cypher를 ';' 기준으로 나눈다(09_graph_db_basics LangChain 구현과 같은 방식)."""
    # shortcut: 문자열 값 안에 ';'가 있으면 잘못 나뉜다. seed에 그런 값이 생기면 파서를 쓴다.
    text = SEED_PATH.read_text(encoding="utf-8")
    return [s.strip() for s in text.split(";") if s.strip()]


def init_graph(graph: Neo4jGraph) -> None:
    """기존 데이터를 지우고 seed를 넣은 뒤 스키마를 다시 읽는다."""
    graph.query("MATCH (n) DETACH DELETE n")
    for stmt in load_seed_statements():
        graph.query(stmt)
    # GraphCypherQAChain.from_llm은 만들 때 graph.get_structured_schema를 읽어 두므로,
    # 체인을 만들기 전에 seed가 반영된 스키마로 갱신해야 한다(APOC 필요).
    graph.refresh_schema()
    counts = graph.query("MATCH (n) RETURN count(n) AS nodes")[0]["nodes"]
    rels = graph.query("MATCH ()-[r]->() RETURN count(r) AS rels")[0]["rels"]
    print(f"seed 적재 완료: 노드 {counts}개, 관계 {rels}개")


# ---------------------------------------------------------------- 벡터 RAG(기준선)
def build_line_chunks() -> list[Document]:
    """company_org.txt를 줄 단위 청크(org-00~org-09)로 만든다. 한 줄 = 사실 1~2개."""
    lines = [ln.strip() for ln in ORG_TEXT_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [
        Document(page_content=ln, metadata={"id": f"org-{i:02d}", "source": ORG_TEXT_PATH.name, "section": ""})
        for i, ln in enumerate(lines)
    ]


def format_context(docs: list[Document]) -> str:
    """검색된 청크를 "[id] 본문" 형식으로 빈 줄을 사이에 두고 이어 붙인다."""
    return "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in docs)


def vector_rag(question: str, store: InMemoryVectorStore, answer_chain) -> tuple[str, list[str]]:
    """top 3 청크를 찾아 ANSWER_PROMPT로 답한다. 검색 결과를 print하고 (답변, 근거 id)를 돌려준다."""
    hits = store.similarity_search_with_score(question, k=TOP_K)
    print("  [벡터 RAG] 검색 결과")
    for doc, score in hits:
        print(f"    - {doc.metadata['id']} | score={score:.4f} (cosine) | {preview(doc.page_content)}")
    docs = [doc for doc, _ in hits]
    answer = answer_chain.invoke({"context": format_context(docs), "question": question})
    return answer, [d.metadata["id"] for d in docs]


# ---------------------------------------------------------------- Graph RAG
def graph_rag(question: str, graph: ReadOnlyNeo4jGraph, cypher_chain: GraphCypherQAChain) -> tuple[str, str]:
    """Text2Cypher 체인을 실행한다. 생성된 Cypher·결과 행·답변을 print하고 (답변, Cypher)를 돌려준다."""
    print("  [Graph RAG]")
    graph.last_query = ""
    try:
        out = cypher_chain.invoke({"query": question})  # 이 체인의 입력 키는 "query"다.
    except PermissionError as e:
        print(f"    생성된 Cypher: {graph.last_query}")
        print(f"    차단: {e}")
        return f"(차단됨) {e}", graph.last_query
    except Exception as e:  # 문법 오류·없는 속성 등. 다음 질문으로 넘어간다.
        print(f"    생성된 Cypher: {graph.last_query or '(실행 전 실패)'}")
        print(f"    Cypher 오류: {e}")
        return f"Cypher 오류: {e}", graph.last_query

    steps = out["intermediate_steps"]  # [{"query": cypher}, {"context": rows}]
    cypher = steps[0]["query"]
    rows = steps[1]["context"]
    if not cypher:
        # validate_cypher의 교정기가 스키마와 맞지 않는 관계를 발견해 질의를 비운 경우.
        print("    생성된 Cypher: (validate_cypher가 스키마 불일치로 비움 → 실행 안 함)")
    else:
        print(f"    생성된 Cypher: {' '.join(cypher.split())}")
    print(f"    결과 행 {len(rows)}개(최대 {MAX_ROWS})")
    for row in rows:
        print(f"      {row}")
    return out["result"], cypher


def main() -> None:
    # reasoning=False: qwen3의 thinking(<think>…) 출력을 끈다. Cypher에 섞이면 실행이 깨진다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)

    print("=== 1) 그래프 준비(Neo4j) ===")
    print(f"[접속] {NEO4J_URI} (user={NEO4J_USERNAME})")
    graph = ReadOnlyNeo4jGraph(
        url=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD, refresh_schema=False
    )
    try:
        init_graph(graph)

        # 체인이 프롬프트의 {schema}에 넣는 문자열은 graph.schema가 아니라 from_llm이
        # get_structured_schema로 다시 만든 chain.graph_schema다. LLM이 실제로 보는 것을 출력한다.
        cypher_chain = GraphCypherQAChain.from_llm(
            llm,
            graph=graph,
            cypher_prompt=PromptTemplate.from_template(CYPHER_PROMPT),
            qa_prompt=PromptTemplate.from_template(GRAPH_ANSWER_PROMPT),
            allow_dangerous_requests=True,
            return_intermediate_steps=True,
            validate_cypher=True,
            top_k=MAX_ROWS,  # 질의 결과 중 앞 10행만 답변 프롬프트에 넣는다.
        )
        graph.read_only = True  # 여기부터 실행되는 Cypher는 모두 LLM이 만든 것이다.
        print("\n[Cypher 프롬프트에 들어가는 스키마]")
        print(cypher_chain.graph_schema)

        print("\n=== 2) 벡터 RAG 기준선 준비 ===")
        chunks = build_line_chunks()
        store = InMemoryVectorStore(embedding=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL))
        store.add_documents(chunks, ids=[d.metadata["id"] for d in chunks])
        print(f"줄 단위 청크 {len(chunks)}개 저장: {chunks[0].metadata['id']} ~ {chunks[-1].metadata['id']}")
        answer_chain = PromptTemplate.from_template(ANSWER_PROMPT) | llm | StrOutputParser()

        print("\n=== 3) 질문별 비교 ===")
        results = []
        for q in QUESTIONS:
            print(f"\n질문: {q}")
            v_answer, v_ids = vector_rag(q, store, answer_chain)
            print(f"  [벡터 RAG] 답변: {v_answer}")
            g_answer, cypher = graph_rag(q, graph, cypher_chain)
            print(f"  [Graph RAG] 답변: {g_answer}")
            results.append((q, v_answer, v_ids, g_answer, cypher))

        print("\n=== 요약: 벡터 RAG vs Graph RAG ===")
        for q, v_answer, v_ids, g_answer, cypher in results:
            print(f"\nQ: {q}")
            print(f"  벡터 RAG : {v_answer}  (근거: {', '.join(v_ids)})")
            print(f"  Graph RAG: {g_answer}  (근거 Cypher: {' '.join(cypher.split()) or '-'})")
    finally:
        graph.close()


if __name__ == "__main__":
    main()
