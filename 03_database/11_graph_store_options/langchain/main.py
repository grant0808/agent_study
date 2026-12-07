"""
[주제] 그래프 저장소 선택지(메모리·FalkorDB·Memgraph) — LangChain

학습 목표
- 그래프 저장소 선택지를 비교한다.
  메모리(networkx, 설치 불필요) / FalkorDB(Redis 기반, Cypher 호환, 가벼움) /
  Memgraph(메모리 우선, Cypher 호환) / Neo4j(가장 성숙, 09·10번 주제에서 다룸).
- 같은 그래프(09의 seed.cypher)와 같은 Cypher가 저장소만 바꿔도 같은 답을 내는지 확인한다.
- LangChain 통합 수준 차이를 본다: 클래스 위치, 결과 형식, 스키마 조회 방식.

핵심 개념
- FalkorDBGraph(langchain_community.graphs): falkordb 클라이언트 래퍼. .query()가 컬럼 이름 없는
  list[list]를 돌려준다(Neo4jGraph·Memgraph는 list[dict]). 생성자에서 바로 스키마를 조회한다.
- MemgraphLangChain(langchain_memgraph): Memgraph가 Bolt 프로토콜을 쓰므로 neo4j 드라이버로 접속한다.
  .query()는 list[dict]. langchain-community의 MemgraphGraph 대신 전용 패키지가 최신 경로다.
- 메모리: Cypher 엔진이 없으므로 같은 질문을 networkx API(간선 순회, BFS)로 직접 푼다.

LLM·임베딩은 쓰지 않는다. 그래프는 사람이 만든 seed.cypher를 그대로 적재한다.

준비:  docker compose -f 03_database/11_graph_store_options/docker-compose.yml up -d
실행:  PYTHONIOENCODING=utf-8 uv run python 03_database/11_graph_store_options/langchain/main.py
종료:  docker compose -f 03_database/11_graph_store_options/docker-compose.yml down
(Docker가 꺼져 있으면 서버형은 건너뛰고 메모리 저장소만 실행한다.)
환경 변수: FALKORDB_URL(falkor://localhost:6379), MEMGRAPH_URI(bolt://localhost:7688), MEMGRAPH_USERNAME·MEMGRAPH_PASSWORD(기본 빈 값)
대응 구현: ../llamaindex/main.py
"""
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import networkx as nx
from dotenv import load_dotenv
from langchain_community.graphs import FalkorDBGraph
from langchain_memgraph import MemgraphLangChain

load_dotenv()
FALKORDB_URL = os.getenv("FALKORDB_URL", "falkor://localhost:6379")
# docker-compose에서 Neo4j(7687)와 겹치지 않게 7688로 매핑했다.
MEMGRAPH_URI = os.getenv("MEMGRAPH_URI", "bolt://localhost:7688")
MEMGRAPH_USERNAME = os.getenv("MEMGRAPH_USERNAME", "")  # Memgraph 기본 설정은 인증이 없다
MEMGRAPH_PASSWORD = os.getenv("MEMGRAPH_PASSWORD", "")

SEED_PATH = Path("03_database/09_graph_db_basics/shared/seed.cypher")

# 09번 주제의 질문 a, b, c와 같은 Cypher. 서버형 두 저장소가 글자 하나 바꾸지 않고 그대로 쓴다.
QUERIES = {
    "a. 플랫폼팀 소속 사람": """
        MATCH (p:Person)-[:MEMBER_OF]->(t:Team {name: '플랫폼팀'})
        RETURN p.name AS name, p.title AS title
        ORDER BY name
    """,
    "b. 정하은이 참여하는 모든 프로젝트·제품": """
        MATCH (p:Person {name: '정하은'})-[r:WORKS_ON]->(x)
        WHERE x:Product OR x:Project
        RETURN labels(x)[0] AS kind, x.name AS name, r.role AS role
        ORDER BY name
    """,
    "c. 정하은 → 대표이사 보고 경로": """
        MATCH path = (:Person {name: '정하은'})-[:REPORTS_TO*1..3]->(:Person {title: '대표이사'})
        RETURN [n IN nodes(path) | n.name + '(' + coalesce(n.title, '-') + ')'] AS chain,
               length(path) AS hops
    """,
}
COUNT_NODES = "MATCH (n) RETURN count(n) AS cnt"
COUNT_RELS = "MATCH ()-[r]->() RETURN count(r) AS cnt"


def to_tuples(rows: list) -> list[tuple]:
    """저장소마다 다른 결과 형식을 비교 가능한 list[tuple]로 맞춘다.

    FalkorDBGraph는 [[값, 값], ...], MemgraphLangChain은 [{"컬럼": 값}, ...]을 돌려준다.
    dict는 RETURN 절 순서를 유지하므로 values()만 꺼내면 FalkorDB와 같은 모양이 된다.
    """
    return [tuple(r.values()) if isinstance(r, dict) else tuple(r) for r in rows]


# ---------------------------------------------------------------- 서버형 (Cypher)
def load_seed_statements() -> list[str]:
    """seed.cypher를 ';' 기준으로 나눈다. 드라이버는 한 번에 문장 하나만 실행하기 때문이다."""
    # shortcut: 문자열 값 안에 ';'가 있으면 잘못 나뉜다. seed에 그런 값이 생기면 파서를 쓴다.
    text = SEED_PATH.read_text(encoding="utf-8")
    return [s.strip() for s in text.split(";") if s.strip()]


def run_cypher_store(graph) -> dict:
    """[1~2단계] 서버형 저장소: 비우고 seed 적재 → 개수·시간 → 같은 Cypher 3개.

    graph는 FalkorDBGraph 또는 MemgraphLangChain. 둘 다 .query(cypher)가 있어 코드가 같다.
    """
    graph.query("MATCH (n) DETACH DELETE n")  # 다시 실행해도 같은 상태에서 시작하려고
    start = time.perf_counter()  # 삭제는 빼고 seed 읽기·적재만 잰다(LlamaIndex 구현과 같은 범위)
    for stmt in load_seed_statements():
        graph.query(stmt)
    load_sec = time.perf_counter() - start

    nodes = to_tuples(graph.query(COUNT_NODES))[0][0]
    rels = to_tuples(graph.query(COUNT_RELS))[0][0]
    print(f"  [1] 적재: 노드 {nodes}개, 관계 {rels}개, {load_sec:.3f}s")

    answers = {}
    for title, cypher in QUERIES.items():
        raw = graph.query(cypher)
        answers[title] = to_tuples(raw)
        print(f"  [2] {title}")
        print(f"      원본 형식: {raw[:1]}{' ...' if len(raw) > 1 else ''}")
        for row in answers[title]:
            print(f"      {row}")
    return {"load_sec": load_sec, "answers": answers}


# ---------------------------------------------------------------- 메모리 (networkx)
# LangChain에도 메모리 그래프 NetworkxEntityGraph(langchain_community.graphs)가 있지만 쓰지 않는다.
# - 내부가 nx.DiGraph라 두 노드 사이에 관계를 하나만 둔다(add_triple 주석: "Overwrites existing edges").
#   seed에는 박서연→플랫폼팀에 LEADS와 MEMBER_OF가 함께 있어서 하나가 사라진다.
# - 노드 라벨·속성(title 등)을 담는 API가 없다(트리플 subject/predicate/object만).
# 그래서 networkx.MultiDiGraph(같은 두 노드 사이에 여러 관계 허용)를 직접 쓴다. 이 차이가 학습 포인트다.
NODE_RE = re.compile(r"MERGE \((\w+):(\w+) \{name:'([^']+)'\}\)(?: SET (.+))?$")
PROP_RE = re.compile(r"\w+\.(\w+)=(?:'([^']*)'|(\d+))")
REL_RE = re.compile(r"MERGE \((\w+)\)-\[:(\w+)(?: \{(\w+):'([^']*)'\})?\]->\((\w+)\)")


def load_memory_graph() -> nx.MultiDiGraph:
    """seed.cypher의 MERGE 줄을 정규식으로 읽어 MultiDiGraph를 만든다(Cypher 엔진 대신).

    노드 id는 이름(name). 라벨은 'label' 속성, 관계 타입은 간선의 'type' 속성으로 둔다.
    """
    # shortcut: seed.cypher의 현재 줄 형식(노드 MERGE+SET, 관계 MERGE 한 줄씩)만 읽는다.
    #           seed 형식이 바뀌면 아래 assert가 깨지므로 그때 파서를 고친다.
    g = nx.MultiDiGraph()
    var_to_name: dict[str, str] = {}
    lines = [ln.strip().rstrip(";") for ln in SEED_PATH.read_text(encoding="utf-8").splitlines()]
    merge_lines = [ln for ln in lines if ln.startswith("MERGE")]
    for ln in merge_lines:
        if m := NODE_RE.match(ln):
            var, label, name, sets = m.groups()
            props = {k: (s if s else int(n)) for k, s, n in PROP_RE.findall(sets or "")}
            var_to_name[var] = name
            g.add_node(name, label=label, name=name, **props)
        elif m := REL_RE.match(ln):
            src, rel_type, pkey, pval, dst = m.groups()
            props = {pkey: pval} if pkey else {}
            g.add_edge(var_to_name[src], var_to_name[dst], type=rel_type, **props)
    # 자체 점검: MERGE 줄이 하나도 빠짐없이 노드나 관계가 됐는지
    assert g.number_of_nodes() + g.number_of_edges() == len(merge_lines), "seed 파싱 누락"
    return g


def run_memory_store() -> dict:
    """[1~2단계] 메모리 저장소: 같은 질문 a, b, c를 networkx API로 푼다."""
    start = time.perf_counter()
    g = load_memory_graph()
    load_sec = time.perf_counter() - start
    print(f"  [1] 적재: 노드 {g.number_of_nodes()}개, 관계 {g.number_of_edges()}개, {load_sec:.3f}s")

    def node(n: str) -> dict:
        return g.nodes[n]

    # a. MATCH (p:Person)-[:MEMBER_OF]->(:Team {name:'플랫폼팀'}) → 플랫폼팀으로 들어오는 간선 순회
    a = sorted(
        (node(u)["name"], node(u).get("title"))
        for u, _, d in g.in_edges("플랫폼팀", data=True)
        if d["type"] == "MEMBER_OF" and node(u)["label"] == "Person"
    )
    # b. 정하은에서 나가는 WORKS_ON 간선 중 Product·Project 노드. role이 없으면 None(Cypher의 null)
    b = sorted(
        ((node(v)["label"], v, d.get("role"))
         for _, v, d in g.out_edges("정하은", data=True)
         if d["type"] == "WORKS_ON" and node(v)["label"] in ("Product", "Project")),
        key=lambda row: row[1],
    )
    # c. REPORTS_TO 간선만 남긴 뷰에서 BFS(가중치 없는 shortest_path)로 대표이사까지 찾는다.
    #    Cypher *1..3은 "1~3단계 모든 경로"지만 이 조직도는 트리라 경로가 하나뿐이어서 BFS 결과와 같다.
    reports = nx.subgraph_view(g, filter_edge=lambda u, v, k: g[u][v][k]["type"] == "REPORTS_TO")
    c = []
    for ceo in (n for n, d in g.nodes(data=True) if d["label"] == "Person" and d.get("title") == "대표이사"):
        try:
            path = nx.shortest_path(reports, "정하은", ceo)
        except nx.NetworkXNoPath:
            continue
        if 1 <= len(path) - 1 <= 3:
            c.append(([f"{n}({node(n).get('title') or '-'})" for n in path], len(path) - 1))

    answers = dict(zip(QUERIES, (a, b, c)))
    for title, rows in answers.items():
        print(f"  [2] {title}")
        for row in rows:
            print(f"      {row}")
    return {"load_sec": load_sec, "answers": answers}


# ---------------------------------------------------------------- 실행·비교
def main() -> None:
    results: dict[str, dict] = {}

    print("\n=== 메모리 (networkx.MultiDiGraph) ===")
    results["메모리"] = run_memory_store()

    print(f"\n=== FalkorDB ({FALKORDB_URL}) ===")
    try:
        # FalkorDBGraph에는 url 인자가 없어 URL에서 host·port를 꺼내 넘긴다.
        falkor_url = urlparse(FALKORDB_URL)
        # database = FalkorDB 안의 그래프 이름. 한 서버에 그래프 여러 개를 둘 수 있다.
        falkor = FalkorDBGraph(
            database="company_org", host=falkor_url.hostname or "localhost", port=falkor_url.port or 6379
        )
        results["FalkorDB"] = run_cypher_store(falkor)
    except Exception as e:  # 서버가 꺼져 있어도 나머지 저장소는 계속 보여 주려고
        print(f"  건너뜀: {type(e).__name__}: {e}")

    print(f"\n=== Memgraph ({MEMGRAPH_URI}) ===")
    try:
        # refresh_schema=False: 비어 있는 상태에서 스키마를 읽을 필요가 없다.
        memgraph = MemgraphLangChain(
            url=MEMGRAPH_URI, username=MEMGRAPH_USERNAME, password=MEMGRAPH_PASSWORD, refresh_schema=False
        )
        try:
            results["Memgraph"] = run_cypher_store(memgraph)
        finally:
            memgraph.close()
    except Exception as e:
        print(f"  건너뜀: {type(e).__name__}: {e}")

    # [3단계] 저장소끼리 결과가 같은지 — 메모리 결과를 기준으로 비교한다.
    print("\n[3] 저장소 간 결과 일치 (기준: 메모리)")
    base = results["메모리"]["answers"]
    for name, r in results.items():
        if name == "메모리":
            continue
        for title in QUERIES:
            print(f"  {name:<9} {title}: {r['answers'][title] == base[title]}")

    # [4단계] 요약 표
    info = {
        "메모리": ("불필요(pip)", "X (API 탐색)", "networkx.MultiDiGraph (NetworkxEntityGraph는 한계로 미사용)"),
        "FalkorDB": ("Docker", "O", "langchain_community.graphs.FalkorDBGraph"),
        "Memgraph": ("Docker", "O", "langchain_memgraph.MemgraphLangChain"),
    }
    print("\n[4] 요약")
    print(f"  {'저장소':<9} {'설치':<12} {'Cypher':<14} {'적재(s)':<9} 통합 클래스")
    for name, (install, cypher, cls) in info.items():
        sec = f"{results[name]['load_sec']:.3f}" if name in results else "건너뜀"
        print(f"  {name:<9} {install:<12} {cypher:<14} {sec:<9} {cls}")


if __name__ == "__main__":
    main()
