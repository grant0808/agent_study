"""
[주제] 그래프 DB 기초 (Neo4j + Cypher) — LlamaIndex

학습 목표
- 그래프 데이터 모델: 노드(라벨·속성)와 관계(타입·방향·속성)로 회사 조직도를 표현한다.
- Cypher 기초: MERGE, MATCH 패턴, WHERE, 가변 길이 경로(*1..3), 집계(count)를 써 본다.
- LlamaIndex 래퍼(Neo4jPropertyGraphStore)로 같은 Cypher를 실행하고 스키마를 조회한다.

핵심 개념
- Neo4jPropertyGraphStore: LlamaIndex가 Neo4j를 "속성 그래프 저장소"로 감싼 클래스.
  원래는 PropertyGraphIndex(10번 이후 주제)의 저장소로 쓰지만, structured_query()로
  임의의 Cypher를 그대로 실행할 수도 있다. 여기서는 이 기능만 쓴다(LLM·임베딩 없음).
- structured_query(query, param_map): Cypher 실행 → 행마다 dict인 list를 돌려준다.
- get_schema_str(): 노드 라벨·속성, 관계 타입을 문자열로 요약한다(APOC 사용).

사전 준비(루트에서): docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml up -d
실행: PYTHONIOENCODING=utf-8 uv run python 03_database/09_graph_db_basics/llamaindex/main.py
종료: docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml down
대응 구현: ../langchain/main.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore

load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "study-password")

SEED_PATH = Path("03_database/09_graph_db_basics/shared/seed.cypher")

# 명세의 질문 a~e. LangChain 구현과 같은 Cypher 문을 써서 래퍼 차이만 비교되게 한다.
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


def print_rows(rows: list[dict]) -> None:
    for row in rows:
        print("   ", row)
    if not rows:
        print("    (결과 없음)")


def main() -> None:
    # 1. [초기화] ---------------------------------------------------------------
    # refresh_schema=False: 접속 시점엔 DB가 비어 있을 수 있으니 스키마는 시드 후 2단계에서 읽는다.
    # create_indexes=False: 기본값 True면 PropertyGraphIndex용 인덱스(__Entity__ 등)를 만든다.
    #   이 주제는 Cypher만 쓰므로 끄고, 스키마 출력에 섞이지 않게 한다.
    graph_store = Neo4jPropertyGraphStore(
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        url=NEO4J_URI,
        refresh_schema=False,
        create_indexes=False,
    )
    try:
        print("=== 1. 초기화: 기존 데이터 삭제 후 seed.cypher 실행 ===")
        graph_store.structured_query("MATCH (n) DETACH DELETE n")
        # seed.cypher는 MERGE를 이어 붙인 문장 하나다. 끝의 ';'는 드라이버로 보낼 때 떼어 낸다.
        graph_store.structured_query(SEED_PATH.read_text(encoding="utf-8").strip().rstrip(";"))

        print("[라벨별 노드 수]")
        print_rows(graph_store.structured_query(
            "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count ORDER BY label"
        ))
        print("[타입별 관계 수]")
        print_rows(graph_store.structured_query(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY type"
        ))

        # 2. [스키마] -----------------------------------------------------------
        # LangChain은 graph.refresh_schema() 후 graph.schema 속성을 읽고,
        # LlamaIndex는 get_schema_str(refresh=True) 한 번으로 다시 읽어 문자열을 받는다.
        # 이 문자열은 나중에 Text2Cypher(LLM이 Cypher 작성)에서 프롬프트에 그대로 들어간다.
        print("\n=== 2. 스키마 (get_schema_str) ===")
        print(graph_store.get_schema_str(refresh=True))

        # 3. [Cypher 질의] ------------------------------------------------------
        print("\n=== 3. Cypher 질의 ===")
        for title, cypher in QUERIES.items():
            print(f"\n[{title}]")
            print_rows(graph_store.structured_query(cypher))
    finally:
        graph_store.close()


if __name__ == "__main__":
    main()
