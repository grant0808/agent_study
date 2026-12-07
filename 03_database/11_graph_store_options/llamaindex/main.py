"""
[주제] 그래프 저장소 선택지 (메모리 · FalkorDB · Memgraph) — LlamaIndex

학습 목표
- 그래프 저장소 선택지를 비교한다.
  - 메모리(SimplePropertyGraphStore): 설치 불필요, 개념 학습용. Cypher를 못 쓴다.
  - FalkorDB: Redis 기반, Cypher 호환, 가볍다.
  - Memgraph: 메모리 우선(in-memory first) DB, Cypher 호환, Bolt 프로토콜(Neo4j 드라이버 재사용).
  - Neo4j: 가장 성숙한 선택지. 09·10번 주제에서 다뤘으므로 여기서는 돌리지 않는다.
- 같은 그래프(09의 seed.cypher)와 같은 Cypher가 저장소만 바꿔도 같은 답을 내는지 확인한다.

핵심 개념
- PropertyGraphStore: LlamaIndex가 그래프 DB를 감싸는 공통 인터페이스.
  upsert_nodes/upsert_relations/get_triplets 같은 API는 모든 저장소에 있고,
  structured_query(Cypher 실행)는 supports_structured_queries=True인 저장소에만 있다.
- 서버형 두 저장소는 클래스 이름과 생성자 인자만 다르고 나머지 코드는 똑같다.
  메모리 저장소는 Cypher가 없어 같은 질문을 Python으로 다시 써야 한다 → 통합 수준의 차이.

사전 준비(루트에서): docker compose -f 03_database/11_graph_store_options/docker-compose.yml up -d
실행: PYTHONIOENCODING=utf-8 uv run python 03_database/11_graph_store_options/llamaindex/main.py
종료: docker compose -f 03_database/11_graph_store_options/docker-compose.yml down
Docker가 꺼져 있으면 서버형 저장소는 건너뛰고 메모리 저장소만 끝까지 돈다.
대응 구현: ../langchain/main.py
"""
import os
import re
import time
from collections import deque
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core.graph_stores import SimplePropertyGraphStore
from llama_index.core.graph_stores.types import EntityNode, Relation
from llama_index.graph_stores.falkordb import FalkorDBPropertyGraphStore
from llama_index.graph_stores.memgraph import MemgraphPropertyGraphStore

load_dotenv()
FALKORDB_URL = os.getenv("FALKORDB_URL", "falkor://localhost:6379")
# compose에서 Neo4j(7687)와 겹치지 않게 7688로 매핑했다. Memgraph 기본 설정은 인증이 없다.
MEMGRAPH_URI = os.getenv("MEMGRAPH_URI", "bolt://localhost:7688")
MEMGRAPH_USERNAME = os.getenv("MEMGRAPH_USERNAME", "")
MEMGRAPH_PASSWORD = os.getenv("MEMGRAPH_PASSWORD", "")

SEED_PATH = Path("03_database/09_graph_db_basics/shared/seed.cypher")

# 09의 질문 a, b, c와 같은 Cypher. 서버형 저장소 둘이 이 문자열을 그대로 공유한다.
QUERIES = {
    "a": """
        MATCH (p:Person)-[:MEMBER_OF]->(t:Team {name: '플랫폼팀'})
        RETURN p.name AS name, p.title AS title
        ORDER BY name
    """,
    "b": """
        MATCH (p:Person {name: '정하은'})-[r:WORKS_ON]->(x)
        WHERE x:Product OR x:Project
        RETURN labels(x)[0] AS kind, x.name AS name, r.role AS role
        ORDER BY name
    """,
    "c": """
        MATCH path = (:Person {name: '정하은'})-[:REPORTS_TO*1..3]->(:Person {title: '대표이사'})
        RETURN [n IN nodes(path) | n.name + '(' + coalesce(n.title, '-') + ')'] AS chain,
               length(path) AS hops
    """,
}
QUESTION_TITLES = {
    "a": "플랫폼팀 소속 사람",
    "b": "정하은이 참여하는 프로젝트·제품",
    "c": "정하은 → 대표이사 보고 경로 (메모리는 BFS)",
}


# --- seed.cypher → 노드·관계 (메모리 저장소용) ----------------------------------
# 메모리 저장소는 Cypher를 실행하지 못하므로 seed.cypher를 직접 읽어 EntityNode/Relation으로 바꾼다.
# shortcut: seed.cypher의 두 줄 형식(노드 MERGE+SET, 관계 MERGE)만 이해한다. 형식이 바뀌면 정규식도 고친다.
NODE_RE = re.compile(r"MERGE \((\w+):(\w+) \{name:'([^']+)'\}\)(?: SET (.+))?")
REL_RE = re.compile(r"MERGE \((\w+)\)-\[:(\w+)(?: \{(.+)\})?\]->\((\w+)\)")
SET_RE = re.compile(r"\w+\.(\w+)=(?:'([^']*)'|(\d+))")
PROP_RE = re.compile(r"(\w+):'([^']*)'")


def parse_seed(text: str) -> tuple[list[EntityNode], list[Relation]]:
    """seed.cypher를 LlamaIndex의 EntityNode(이름이 곧 id)와 Relation 목록으로 바꾼다."""
    var_to_name: dict[str, str] = {}  # Cypher 변수(kim) → 노드 이름(김도윤)
    nodes, relations = [], []
    for line in text.splitlines():
        line = line.strip().rstrip(";")
        if m := NODE_RE.fullmatch(line):
            var, label, name, sets = m.groups()
            props = {k: (s if s or not i else int(i)) for k, s, i in SET_RE.findall(sets or "")}
            var_to_name[var] = name
            nodes.append(EntityNode(name=name, label=label, properties=props))
        elif m := REL_RE.fullmatch(line):
            src, rel_type, props, dst = m.groups()
            relations.append(Relation(
                label=rel_type,
                source_id=var_to_name[src],
                target_id=var_to_name[dst],
                properties=dict(PROP_RE.findall(props or "")),
            ))
    # 자체 점검: MERGE 줄이 하나도 빠짐없이 노드나 관계가 됐는지 확인한다(정규식이 놓친 줄 방지).
    assert len(nodes) + len(relations) == text.count("MERGE "), "seed.cypher 파싱 누락"
    return nodes, relations


# --- 메모리 저장소: Cypher 대신 API로 같은 질문 --------------------------------
def memory_queries(store: SimplePropertyGraphStore) -> dict[str, list[dict]]:
    """서버형 Cypher a, b, c와 같은 모양(dict 목록)의 결과를 get_triplets()로 만든다."""
    # get_triplets(entity_names=...)는 주어(source)·목적어(target) 어느 쪽이든 이름이 맞으면 돌려준다.
    # 그래서 방향은 직접 걸러야 한다. Cypher라면 화살표(->) 하나로 표현되는 부분이다.
    a = sorted(
        ({"name": s.name, "title": s.properties.get("title")}
         for s, r, t in store.get_triplets(entity_names=["플랫폼팀"], relation_names=["MEMBER_OF"])
         if t.name == "플랫폼팀" and s.label == "Person"),
        key=lambda row: row["name"],
    )
    b = sorted(
        ({"kind": t.label, "name": t.name, "role": r.properties.get("role")}
         for s, r, t in store.get_triplets(entity_names=["정하은"], relation_names=["WORKS_ON"])
         if s.name == "정하은" and t.label in ("Product", "Project")),
        key=lambda row: row["name"],
    )

    # c: REPORTS_TO 간선만 모아 인접 목록을 만들고 BFS로 1~3홉 안의 대표이사를 찾는다.
    # Cypher의 -[:REPORTS_TO*1..3]-> 한 줄을 Python으로 풀어 쓴 것이다.
    boss_of: dict[str, list[str]] = {}
    for s, _, t in store.get_triplets(relation_names=["REPORTS_TO"]):
        boss_of.setdefault(s.name, []).append(t.name)
    titles = {n.name: n.properties.get("title") for n in store.get(ids=list(store.graph.nodes))}
    c = []
    queue = deque([["정하은"]])
    while queue:
        chain = queue.popleft()
        if len(chain) > 1 and titles.get(chain[-1]) == "대표이사":
            # Cypher의 n.name + '(' + coalesce(n.title, '-') + ')'와 같은 형식
            c.append({"chain": [f"{n}({titles.get(n) or '-'})" for n in chain], "hops": len(chain) - 1})
        if len(chain) - 1 < 3:  # 최대 3홉
            queue.extend(chain + [boss] for boss in boss_of.get(chain[-1], []))
    return {"a": a, "b": b, "c": c}


# --- 서버형 저장소: 같은 seed.cypher·같은 Cypher ---------------------------------
def run_server_store(store) -> tuple[float, int, int, dict[str, list[dict]]]:
    """초기화 → 적재(시간 측정) → 개수 → 질문 a, b, c. FalkorDB·Memgraph가 이 함수를 같이 쓴다."""
    store.structured_query("MATCH (n) DETACH DELETE n")
    # seed.cypher는 MERGE를 이어 붙인 문장 하나다. 끝의 ';'는 드라이버로 보낼 때 떼어 낸다.
    start = time.perf_counter()
    store.structured_query(SEED_PATH.read_text(encoding="utf-8").strip().rstrip(";"))
    load_sec = time.perf_counter() - start
    n_nodes = store.structured_query("MATCH (n) RETURN count(n) AS c")[0]["c"]
    n_rels = store.structured_query("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]
    return load_sec, n_nodes, n_rels, {k: store.structured_query(q) for k, q in QUERIES.items()}


def normalize(rows: list[dict]) -> list[dict]:
    """비교용: 값이 None인 키는 뺀다. 메모리 쪽 dict와 서버 쪽 dict의 키 집합을 같은 기준으로 맞추려는 것이다."""
    return [{k: v for k, v in row.items() if v is not None} for row in rows]


def main() -> None:
    results: dict[str, dict[str, list[dict]]] = {}
    summary = []  # (저장소, 설치 필요, Cypher, 통합 클래스, 적재 시간)

    # 1. [메모리] ------------------------------------------------------------------
    print("=== 메모리: SimplePropertyGraphStore ===")
    # 적재 시간: 서버형이 seed 파일 읽기+실행을 재므로 메모리도 파일 읽기·파싱·upsert를 함께 잰다.
    start = time.perf_counter()
    nodes, relations = parse_seed(SEED_PATH.read_text(encoding="utf-8"))
    store = SimplePropertyGraphStore()
    store.upsert_nodes(nodes)
    store.upsert_relations(relations)
    load_sec = time.perf_counter() - start
    print(f"노드 {len(store.graph.nodes)}개, 관계 {len(store.graph.relations)}개, 적재 {load_sec:.4f}s")
    results["memory"] = memory_queries(store)
    summary.append(("메모리", "불필요", "X (API·BFS)", "SimplePropertyGraphStore", load_sec))

    # 2. [서버형] ------------------------------------------------------------------
    # refresh_schema=False, create_indexes=False: 09와 같은 이유. 이 주제는 Cypher만 쓰므로
    # PropertyGraphIndex용 인덱스(__Entity__ 등)를 만들지 않는다.
    servers = {
        "falkordb": ("FalkorDB", "FalkorDBPropertyGraphStore", lambda: FalkorDBPropertyGraphStore(
            # database: FalkorDB 안의 그래프 이름. LangChain 구현과 같은 그래프를 보도록 맞춘다.
            url=FALKORDB_URL, database="company_org", refresh_schema=False, create_indexes=False)),
        "memgraph": ("Memgraph", "MemgraphPropertyGraphStore", lambda: MemgraphPropertyGraphStore(
            username=MEMGRAPH_USERNAME, password=MEMGRAPH_PASSWORD, url=MEMGRAPH_URI,
            refresh_schema=False, create_indexes=False)),
    }
    for key, (title, cls_name, connect) in servers.items():
        print(f"\n=== {title}: {cls_name} ===")
        try:
            server = connect()
        except Exception as e:  # Docker가 꺼져 있으면 연결 단계에서 실패한다.
            print(f"연결 실패 → 건너뜀 (docker compose up 확인): {type(e).__name__}: {e}")
            summary.append((title, "Docker", "O", cls_name, None))
            continue
        try:
            load_sec, n_nodes, n_rels, results[key] = run_server_store(server)
        except Exception as e:  # Cypher 문법 차이 등. 이 저장소만 건너뛰고 나머지 비교는 계속한다.
            print(f"Cypher 실행 실패 → 건너뜀: {type(e).__name__}: {e}")
            summary.append((title, "Docker", "O", cls_name, None))
            continue
        finally:
            server.close()
        print(f"노드 {n_nodes}개, 관계 {n_rels}개, 적재 {load_sec:.4f}s")
        summary.append((title, "Docker", "O", cls_name, load_sec))

    # 3. [질문 결과와 일치 여부] ----------------------------------------------------
    print("\n=== 질문 결과 ===")
    for q, q_title in QUESTION_TITLES.items():
        print(f"\n[{q}. {q_title}]")
        for store_name, res in results.items():
            print(f"  {store_name:9}", res[q])
        base = normalize(results["memory"][q])
        same = all(normalize(res[q]) == base for res in results.values())
        print(f"  저장소끼리 같은가({', '.join(results)}): {same}")

    # 4. [요약 표] ------------------------------------------------------------------
    print("\n=== 요약 ===")
    print(f"{'저장소':10}{'설치':8}{'Cypher':14}{'LlamaIndex 통합 클래스':32}적재 시간")
    for name, install, cypher, cls_name, sec in summary:
        sec_text = f"{sec:.4f}s" if sec is not None else "미실행"
        print(f"{name:10}{install:8}{cypher:14}{cls_name:32}{sec_text}")


if __name__ == "__main__":
    main()
