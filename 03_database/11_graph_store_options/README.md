# 그래프 저장소 선택지 (메모리 · FalkorDB · Memgraph)

> **실행 미검증**: 사용자 결정으로 main.py를 실행하지 않았고 Docker·DB에 접속하지 않았다. 아래 내용의 근거는 py_compile, import, 설치된 라이브러리 소스 확인(inspect), 코드 읽기다. 결과 예시와 수치는 싣지 않는다.

## 개념
그래프 RAG에 쓸 저장소는 Neo4j 말고도 여러 가지가 있다. 이 주제는 09번 주제의 회사 조직 그래프(`09_graph_db_basics/shared/seed.cypher`)를 저장소만 바꿔 적재하고, 09의 질문 a·b·c를 똑같이 던져 답이 같은지 본다.

| 저장소 | 성격 | 언제 쓰나 |
| --- | --- | --- |
| 메모리 | 설치가 필요 없다. 파이썬 객체에 그래프를 담는다. Cypher가 없어서 질문을 API 탐색 코드로 직접 써야 한다. | 개념 학습, 작은 실험, 테스트 |
| FalkorDB | Redis 기반 그래프 DB. Cypher와 호환되고 가볍다. | 가볍게 띄우는 서버형 그래프 |
| Memgraph | 메모리 우선(in-memory first) DB. Cypher와 호환되고 Bolt 프로토콜을 쓴다(Neo4j 드라이버로 접속). | 빠른 질의가 필요한 서버형 그래프 |
| Neo4j | 가장 성숙한 선택지 | 09·10번 주제에서 다뤘으므로 여기서는 돌리지 않는다 |

핵심은 "Cypher 호환"이 어디까지 같은가이다. 서버형 두 DB는 seed 문장과 질의 문자열을 글자 하나 바꾸지 않고 공유한다. 메모리 저장소는 같은 질문을 간선 순회와 BFS로 다시 짜야 한다. 저장소마다 이 차이 때문에 생기는 코드 비용이 다르다.

```mermaid
flowchart LR
    S[09 seed.cypher] -->|정규식 파싱| M[메모리<br/>API·BFS로 a·b·c]
    S -->|Cypher 그대로| F[(FalkorDB :6379)]
    S -->|Cypher 그대로| G[(Memgraph :7688)]
    F -->|09와 같은 Cypher a·b·c| R[결과 일치 True/False<br/>+ 요약 표]
    G -->|09와 같은 Cypher a·b·c| R
    M --> R
```

## 실행
루트에서 실행한다. LLM과 임베딩을 쓰지 않으므로 Ollama는 필요 없다.

```
docker compose -f 03_database/11_graph_store_options/docker-compose.yml up -d
PYTHONIOENCODING=utf-8 uv run python 03_database/11_graph_store_options/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/11_graph_store_options/llamaindex/main.py
docker compose -f 03_database/11_graph_store_options/docker-compose.yml down
```

- compose는 FalkorDB(`falkordb/falkordb:v4.8.0`, 6379)와 Memgraph(`memgraph/memgraph-mage:3.0.0`)를 띄운다. Memgraph는 Neo4j(7687)와 겹치지 않도록 호스트 포트 7688로 매핑한다.
- 접속 정보는 `.env`에서 읽는다. 값이 없으면 아래 기본값을 쓴다(두 구현 공통).
  - `FALKORDB_URL`: falkor://localhost:6379
  - `MEMGRAPH_URI`: bolt://localhost:7688
  - `MEMGRAPH_USERNAME`·`MEMGRAPH_PASSWORD`: 빈 값(Memgraph 기본 설정은 인증이 없다)
- Docker가 꺼져 있으면 서버형 저장소는 "건너뜀"을 출력하고, 메모리 저장소만 끝까지 실행된다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 메모리 저장소 | `networkx.MultiDiGraph`(직접 사용) | `SimplePropertyGraphStore` + `EntityNode`·`Relation` |
| 메모리 적재 | seed 정규식 파싱 → `add_node`·`add_edge` | seed 정규식 파싱 → `upsert_nodes`·`upsert_relations` |
| 메모리 질의 | `in_edges`·`out_edges`, `subgraph_view` + `shortest_path`(c) | `get_triplets` + 방향 필터, deque BFS(c) |
| FalkorDB | `langchain_community.graphs.FalkorDBGraph` | `FalkorDBPropertyGraphStore` |
| Memgraph | `langchain_memgraph.MemgraphLangChain` | `MemgraphPropertyGraphStore` |
| Cypher 실행 | `.query(cypher)` | `.structured_query(cypher)` |
| 결과 맞추기 | `to_tuples`: list[list]와 list[dict]를 tuple로 | `normalize`: dict에서 None 값 키 제거 |

### 설계 차이
- **메모리 저장소의 표현력**:
  - LangChain에도 `NetworkxEntityGraph`가 있지만 쓰지 않았다. 내부가 `DiGraph`라 두 노드 사이에 관계를 하나만 둔다. seed에는 박서연→플랫폼팀에 LEADS와 MEMBER_OF가 함께 있어서 하나가 사라진다. 노드 라벨과 속성을 담는 API도 없다. 그래서 `networkx.MultiDiGraph`를 직접 썼다.
  - LlamaIndex의 `SimplePropertyGraphStore`는 라벨·속성이 있는 노드와 관계를 그대로 담는다. 트리플을 (source, label, target)으로 구분하므로 두 관계가 모두 남는다. 이렇게 "속성 그래프"를 1급 개념으로 다룬다는 점이 다르다.
- **공통 인터페이스 대 개별 래퍼**:
  - LlamaIndex는 모든 저장소를 `PropertyGraphStore` 인터페이스로 묶는다. `upsert_*`·`get_triplets`는 공통이다. `structured_query`(Cypher)는 `supports_structured_queries=True`인 저장소에만 있다. 메모리 저장소에서 부르면 `NotImplementedError`가 난다.
  - LangChain은 DB마다 래퍼 클래스가 따로 있고, 모두 `.query()`를 공유한다. 메모리 쪽에는 Cypher에 해당하는 공통 경로가 없다.
- **결과 형식**:
  - LangChain의 `FalkorDBGraph.query`는 컬럼 이름이 없는 `result_set`(list[list])을 돌려준다. `MemgraphLangChain`은 list[dict]를 돌려준다. 같은 라이브러리 안에서도 형식이 달라 `to_tuples`로 맞췄다.
  - LlamaIndex의 `FalkorDBPropertyGraphStore.structured_query`는 header 이름으로 dict를 만든다. 그래서 두 서버형의 결과가 같은 list[dict]가 된다.
- **패키지 위치**: LangChain은 FalkorDB가 `langchain_community`에(지원 종료 경고가 뜬다), Memgraph가 전용 패키지 `langchain-memgraph`에 있다. LlamaIndex는 둘 다 `llama-index-graph-stores-{falkordb,memgraph}` 전용 패키지다.
- **인덱스 생성**: LlamaIndex 서버형 저장소는 기본으로 `PropertyGraphIndex`용 인덱스를 만들고 스키마를 조회한다. 이 주제는 Cypher만 쓰므로 `create_indexes=False`, `refresh_schema=False`로 껐다.

### 실행 결과 비교
**실행 미검증**이라 결과를 싣지 않는다. 위 "실행" 절의 명령으로 돌리면 각 구현이 다음을 출력한다.
1. 저장소별 노드·관계 수와 적재 시간(초). 서버형은 DETACH DELETE를 빼고 seed 읽기와 실행만 잰다. 메모리형은 읽기, 파싱, 구성을 잰다.
2. 질문 a·b·c의 답. 서버형 Cypher는 09와 글자까지 같다(import해 문자열 비교로 확인).
3. 메모리 결과와 같은지 True/False
4. 요약 표: 저장소, 설치 필요 여부, Cypher 지원, 통합 클래스, 적재 시간

처음 실행할 때 확인할 점:
- **FalkorDB의 `length(path)` 지원 여부를 확인하지 않았다.** Memgraph 함수 문서에는 `length(Path)`가 있다. 질문 c가 FalkorDB에서만 실패하면 두 구현 모두 `size(relationships(path))`로 바꾸고, 함수 목록이 DB마다 다르다는 점을 학습 포인트로 남긴다.
- FalkorDB와 Memgraph가 MERGE와 SET을 이어 붙인 단일 seed 문장, `labels(x)[0]`, 리스트 컴프리헨션을 받는지 확인한다.
- `MemgraphPropertyGraphStore` 생성자가 부르는 `verify_vector_support()`가 memgraph-mage 3.0.0에서 통과하는지 확인한다.
- 한글 정렬에서 Python `sorted`와 Cypher `ORDER BY`의 순서가 같은지 확인한다(a는 2행이라 위험이 낮다).

## 더 공부할 것
- 04_rag/11_graph_rag: 여기서 고른 저장소 위에 LLM 그래프 추출과 질의를 얹는다. 저장소를 바꿔도 `PropertyGraphIndex`나 `GraphCypherQAChain`의 코드가 그대로 동작하는지 본다.
- "Cypher 호환"은 문법 대부분이 같다는 뜻이지 함수·프로시저·스키마 조회 방식까지 같다는 뜻은 아니다. 예를 들어 LangChain의 Neo4j 스키마 조회는 APOC를 쓰고, Memgraph는 `--schema-info-enabled`가 필요하다. 저장소를 옮길 때는 쓰는 함수 목록부터 대조한다.
- 메모리 저장소는 영속성이 없고 Cypher도 없다. 학습과 테스트에는 좋지만 운영에서는 서버형으로 옮겨야 한다.
