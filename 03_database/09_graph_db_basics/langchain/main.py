"""
[주제] 그래프 DB 기초(Neo4j + Cypher) — LangChain (langchain-neo4j)

학습 목표
- 그래프 데이터 모델을 이해한다: 노드(라벨·속성), 관계(타입·방향·속성).
- Cypher 기초를 익힌다: MERGE, MATCH 패턴, WHERE, 가변 길이 경로(*1..3), 집계.
- LangChain의 Neo4jGraph 래퍼로 Cypher를 실행하고 스키마 문자열을 조회한다.

핵심 개념
- 노드(Node): (:Person {name:'정하은'}) 처럼 라벨(종류)과 속성(키-값)을 가진 점
- 관계(Relationship): -[:REPORTS_TO]-> 처럼 타입과 방향이 있는 선. 관계에도 속성을 붙일 수 있다
- MERGE: "없으면 만들고 있으면 재사용". CREATE와 달리 여러 번 실행해도 중복이 생기지 않는다
- Neo4jGraph: LangChain이 neo4j 드라이버를 감싼 객체. .query(cypher, params)는 결과를
  list[dict]로 돌려주고, .schema는 LLM 프롬프트에 넣기 좋은 문자열 스키마다
  (나중에 GraphCypherQAChain이 이 문자열을 LLM에게 보여 주고 Cypher를 생성하게 한다)

LLM·임베딩은 쓰지 않는다. 그래프는 사람이 seed.cypher로 직접 만든다(LLM 추출은 10번 주제).

준비:  docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml up -d
실행:  PYTHONIOENCODING=utf-8 uv run python 03_database/09_graph_db_basics/langchain/main.py
종료:  docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml down
대응 구현: ../llamaindex/main.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "study-password")

SEED_PATH = Path("03_database/09_graph_db_basics/shared/seed.cypher")

# 두 라이브러리 구현이 똑같이 쓰는 Cypher 5개. 라이브러리 차이는 "어떻게 실행하나"뿐이다.
QUERIES = {
    "a. 플랫폼팀 소속 사람": """
        MATCH (p:Person)-[:MEMBER_OF]->(t:Team {name: '플랫폼팀'})
        RETURN p.name AS name, p.title AS title
        ORDER BY name
    """,
    # 정하은 → (WORKS_ON) → 프로젝트·제품. 패턴에는 라벨을 적지 않고 WHERE로 Product·Project 두 라벨을 허용한다.
    "b. 정하은이 참여하는 모든 프로젝트·제품": """
        MATCH (p:Person {name: '정하은'})-[r:WORKS_ON]->(x)
        WHERE x:Product OR x:Project
        RETURN labels(x)[0] AS kind, x.name AS name, r.role AS role
        ORDER BY name
    """,
    # *1..3: REPORTS_TO 관계를 1~3번 따라간다(가변 길이 경로). 몇 단계인지 미리 몰라도 된다.
    # [관계형과 비교] 같은 질문을 SQL로 하면 employees(id, manager_id) 표를 자기 자신과 반복 조인해야
    # 하므로 WITH RECURSIVE ... UNION ALL 재귀 CTE가 필요하다. 단계 수가 늘수록 조인이 쌓이지만,
    # 그래프 DB는 관계를 포인터처럼 저장해 두어 경로 패턴 한 줄로 끝난다.
    "c. 정하은 → 대표이사 보고 경로": """
        MATCH path = (:Person {name: '정하은'})-[:REPORTS_TO*1..3]->(:Person {title: '대표이사'})
        RETURN [n IN nodes(path) | n.name + '(' + coalesce(n.title, '-') + ')'] AS chain,
               length(path) AS hops
    """,
    # OPTIONAL MATCH: 인원이 0명인 팀도 결과에 남기기 위해(SQL의 LEFT JOIN에 해당).
    "d. 기술본부 아래 팀별 인원 수": """
        MATCH (t:Team)-[:PART_OF]->(:Division {name: '기술본부'})
        OPTIONAL MATCH (p:Person)-[:MEMBER_OF]->(t)
        RETURN t.name AS team, count(p) AS members, collect(p.name) AS names
        ORDER BY members DESC, team
    """,
    # 장애 → 발생 리전, 장애 ← 대응 팀 ← 팀장. 세 갈래 관계를 한 패턴으로 엮는다.
    "e. 서울 리전 장애에 관여한 팀과 팀장": """
        MATCH (i:Incident)-[:OCCURRED_IN]->(:Region {name: '서울 리전'})
        MATCH (t:Team)-[r:RESPONDED_TO]->(i)
        OPTIONAL MATCH (leader:Person)-[:LEADS]->(t)
        RETURN i.name AS incident, t.name AS team, r.what AS what, leader.name AS leader
        ORDER BY team
    """,
}


def load_seed_statements() -> list[str]:
    """seed.cypher를 ';' 기준으로 나눈다. 드라이버는 한 번에 문장 하나만 실행하기 때문이다."""
    # shortcut: 문자열 값 안에 ';'가 있으면 잘못 나뉜다. seed에 그런 값이 생기면 파서를 쓴다.
    text = SEED_PATH.read_text(encoding="utf-8")
    return [s.strip() for s in text.split(";") if s.strip()]


def init_graph(graph: Neo4jGraph) -> None:
    """[1단계 초기화] 기존 데이터를 지우고 seed를 넣은 뒤 라벨·타입별 개수를 출력한다."""
    graph.query("MATCH (n) DETACH DELETE n")  # DETACH: 노드에 붙은 관계까지 함께 삭제
    for stmt in load_seed_statements():
        graph.query(stmt)

    print("\n[1] 초기화 완료 — 라벨별 노드 수")
    for row in graph.query("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS cnt ORDER BY label"):
        print(f"  {row['label']:<10} {row['cnt']}")
    print("    관계 타입별 수")
    for row in graph.query("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS cnt ORDER BY type"):
        print(f"  {row['type']:<12} {row['cnt']}")


def show_schema(graph: Neo4jGraph) -> None:
    """[2단계 스키마] 데이터를 바꾼 뒤에는 refresh_schema()를 다시 불러야 schema가 갱신된다."""
    # 스키마 조회는 APOC 프로시저(apoc.meta.data)를 쓴다. docker-compose에서 APOC를 켠 이유다.
    graph.refresh_schema()
    print("\n[2] graph.schema (LLM 프롬프트용 문자열)")
    print(graph.schema)


def run_queries(graph: Neo4jGraph) -> None:
    """[3단계 Cypher 질의] 결과는 list[dict] — 키는 RETURN 절의 별칭(AS)이다."""
    print("\n[3] Cypher 질의")
    for title, cypher in QUERIES.items():
        print(f"\n--- {title}")
        rows = graph.query(cypher)
        if not rows:
            print("  (결과 없음)")
        for row in rows:
            print(f"  {row}")


def main() -> None:
    print(f"[접속] {NEO4J_URI} (user={NEO4J_USERNAME})")
    # refresh_schema=False: 생성 시점엔 DB가 비어 있을 수 있으니, seed 이후에 직접 조회한다.
    graph = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        refresh_schema=False,
    )
    try:
        init_graph(graph)
        show_schema(graph)
        run_queries(graph)
    finally:
        graph.close()


if __name__ == "__main__":
    main()
