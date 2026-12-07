# 그래프 DB 기초 (Neo4j + Cypher)

> **실행 미검증**: 사용자 결정으로 main.py 실행, Docker, Neo4j 접속을 하지 않았다. 아래 내용은 py_compile·import, 설치된 라이브러리 소스 확인(inspect), 코드 읽기를 근거로 한다. 결과 예시는 싣지 않는다.

## 개념
그래프 DB는 데이터를 **노드**와 **관계**로 저장한다.
- **노드**: 라벨(종류)과 속성(키-값)을 가진 점. 예: `(:Person {name:'정하은', title:'백엔드 개발자'})`, `(:Product {name:'한빛DB', launched:2024})`.
- **관계**: 타입과 방향이 있는 선이며, 관계에도 속성을 붙일 수 있다. 예: `(정하은)-[:WORKS_ON {role:'백업 기능'}]->(한빛DB)`.
- **그래프가 유리한 질문**: "정하은에서 대표이사까지 보고 경로"처럼 몇 단계를 건너야 하는지 미리 모르는 연결 질문이다. 관계형 DB에서는 `employees(id, manager_id)`를 자기 자신과 반복 조인하는 `WITH RECURSIVE` 재귀 CTE가 필요하다. Cypher에서는 `-[:REPORTS_TO*1..3]->` 한 줄로 쓴다. 관계를 포인터처럼 저장해 두기 때문이다.
- **Cypher 기초**: `MERGE`(없으면 만들고 있으면 재사용해 여러 번 실행해도 중복되지 않는다), `MATCH` 패턴, `WHERE`, 가변 길이 경로 `*1..3`, `OPTIONAL MATCH`(SQL의 LEFT JOIN), 집계 `count`·`collect`.

이 주제는 LLM과 임베딩을 쓰지 않는다. 그래프는 `data/graph/company_org.txt`를 사람이 손으로 옮긴 `shared/seed.cypher`로 만든다. 문서에서 LLM으로 그래프를 추출하는 것은 10번 주제에서 다룬다.

```mermaid
flowchart LR
    T[company_org.txt] -->|손으로 옮김| S[shared/seed.cypher<br/>MERGE 문]
    S --> N[(Neo4j 5.26 + APOC)]
    N -->|라벨·타입별 개수| P1[1. 초기화]
    N -->|apoc.meta.data| P2[2. 스키마 문자열]
    N -->|같은 Cypher a~e| P3[3. 질의 결과]
```

seed에 들어 있는 것:
- 노드: Person 7, Division 1(기술본부), Team 3(플랫폼·보안·인프라), Product(한빛DB), Project(GPU 인스턴스 프로젝트), Region 2(서울·부산), Incident(서울 리전 네트워크 장애), Document(정보보안 핸드북)
- 관계: REPORTS_TO, LEADS, PART_OF, MEMBER_OF, DEVELOPS, WORKS_ON, REVIEWED, WROTE, OPERATES, OCCURRED_IN, RESPONDED_TO

## 실행
루트에서 실행한다. Ollama는 필요 없다. 접속 정보는 `.env`의 `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`에서 읽고, 값이 없으면 `bolt://localhost:7687`, `neo4j`, `study-password`를 쓴다.

```
docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml up -d
PYTHONIOENCODING=utf-8 uv run python 03_database/09_graph_db_basics/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/09_graph_db_basics/llamaindex/main.py
docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml down
```

- Neo4j Browser: http://localhost:7474 (bolt `7687`, 로그인 `neo4j` / `study-password`). 실행 뒤 `MATCH (n) RETURN n`으로 그래프를 눈으로 볼 수 있다.
- 데이터는 `storage/03_database__09_graph_db_basics__neo4j/`에 남는다. 두 구현 모두 시작할 때 `MATCH (n) DETACH DELETE n`으로 DB 전체를 지우고 seed를 다시 넣는다. 같은 DB를 쓰므로 하나씩 차례로 실행한다.
- 컨테이너가 처음 뜰 때는 APOC를 내려받느라 접속까지 시간이 걸릴 수 있다. 이미지 태그(`neo4j:5.26.0`)가 받아지는지는 확인하지 않았다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 패키지 | `langchain-neo4j` | `llama-index-graph-stores-neo4j` |
| 접속 | `Neo4jGraph(url, username, password, refresh_schema=False)` | `Neo4jPropertyGraphStore(username, password, url, refresh_schema=False, create_indexes=False)` |
| Cypher 실행 | `graph.query(cypher)` → `list[dict]` | `graph_store.structured_query(cypher)` → `list[dict]` |
| seed 적재 | seed.cypher를 `;`로 나눠 문장마다 `query` | 파일 전체에서 끝의 `;`만 떼고 `structured_query` 한 번 |
| 스키마 | `graph.refresh_schema()` 후 `graph.schema` 속성 읽기 | `graph_store.get_schema_str(refresh=True)` 반환값 |
| 종료 | `graph.close()` | `graph_store.close()` |
| 질의 a~e | 두 구현이 글자까지 같은 `QUERIES` dict | 같음 |

### 설계 차이
- **같은 일을 하는 래퍼를 두 라이브러리가 다르게 본다.** LangChain의 `Neo4jGraph`는 "Cypher를 실행하고 스키마를 문자열로 주는 DB 연결"이다. 나중에 `GraphCypherQAChain`이 이 스키마 문자열을 LLM에 보여 주고 Cypher를 생성하게 한다. LlamaIndex의 `Neo4jPropertyGraphStore`는 `PropertyGraphIndex`가 쓰는 **저장소**다. 원래 역할은 노드·관계를 넣고 꺼내는 것이고, `structured_query`는 그 위에 열어 둔 임의 Cypher 실행 통로다. 이 주제는 이 통로만 쓴다.
- **저장소로서의 기본 동작이 생성 시점에 드러난다.** `Neo4jPropertyGraphStore`는 기본값(`create_indexes=True`)이면 접속하자마자 `__Node__`/`__Entity__`의 `id` 유일성 제약과 `__Entity__.embedding` 벡터 인덱스를 만든다(0.9.0 소스 확인). 손으로 만든 그래프만 다루는 이 주제에서는 스키마 출력에 섞이지 않도록 껐다. `Neo4jGraph`에는 이런 부수 효과가 없다.
- **스키마 갱신 방식이 다르다.** LangChain은 `refresh_schema()`(갱신)와 `.schema`(읽기)가 나뉘어 있어, 데이터를 바꾼 뒤 갱신을 잊으면 예전 스키마가 남는다. LlamaIndex는 `get_schema_str(refresh=True)` 한 번으로 갱신과 문자열화를 한다. 두 쪽 모두 내부에서 APOC(`apoc.meta.data`)를 쓰므로 docker-compose에서 APOC를 켰다.
- **출력 정제 기본값이 다르다.** LlamaIndex `structured_query`는 `sanitize_query_output=True`가 기본값이라 긴 리스트(임베딩 등)를 결과에서 지운다. LangChain `Neo4jGraph`는 `sanitize=False`가 기본값이다. 이 데이터에는 긴 리스트가 없어 결과에 영향이 없다.
- **seed 적재 방식 차이는 결과에 영향이 없다.** 드라이버는 한 번에 문장 하나만 실행한다. seed.cypher는 MERGE를 이어 붙인 문장 하나라서 두 방식 모두 같은 텍스트를 한 번 보낸다. seed를 여러 문장으로 늘린다면 LangChain처럼 `;`로 나누는 쪽이 맞다.

### 실행 결과 비교
실행 미검증이라 결과는 싣지 않는다. 두 구현이 같은 seed와 같은 Cypher를 쓰므로 1단계 개수와 3단계 질의 결과는 같아야 한다. 출력 형식(들여쓰기, `cnt`/`count` 열 이름)과 2단계 스키마 문자열 형식은 라이브러리마다 다를 수 있다. 직접 실행해 비교해 볼 것:
- 2단계에서 두 스키마 문자열이 노드 속성, 관계 속성, 관계 패턴을 각각 어떻게 표현하는가
- c 질의의 `hops`가 seed상 경로(정하은 → 박서연 → 이준호 → 김도윤)와 맞는가
- d 질의에서 팀장도 `MEMBER_OF`로 팀원에 들어가 있는가(seed는 팀장도 MEMBER_OF로 넣었다)

## 더 공부할 것
- 10번 주제: LLM으로 문서에서 노드·관계를 추출하고 Neo4j 벡터 인덱스와 함께 쓰기(`PropertyGraphIndex`, `LLMGraphTransformer`)
- 11번 주제: Neo4j 말고 쓸 수 있는 그래프 저장소(메모리 그래프, FalkorDB, Memgraph)
- 실무에서 주의할 점: 가변 길이 경로는 상한(`*1..3`)을 꼭 둔다. 상한이 없으면 그래프가 클 때 탐색이 폭발한다. MERGE는 패턴 전체가 일치해야 재사용하므로, 노드는 키 속성만으로 MERGE하고 나머지 속성은 SET으로 붙인다(seed.cypher가 이렇게 했다).
- 이 seed 질의에서는 값을 문자열에 직접 넣었다. 사용자 입력을 받을 때는 `graph.query(cypher, params)` / `structured_query(cypher, param_map)`로 파라미터를 넘겨 Cypher 인젝션을 막는다.
