# Neo4j 벡터 + 그래프 검색 (LLM 그래프 추출)

> **실행 미검증**: 사용자 결정으로 main.py 실행, Ollama, Docker, Neo4j 접속을 하지 않았다. 아래 내용은 py_compile·import, 설치된 라이브러리 소스 확인, 코드 읽기를 근거로 한다. 결과 예시와 수치는 싣지 않는다.

## 개념
09번에서는 사람이 손으로 그래프를 넣었다. 이번에는 **LLM이 문서에서 노드·관계를 뽑아** Neo4j에 넣는다. 그리고 **벡터 검색과 그래프 탐색을 같은 DB 하나에서** 이어 붙인다.

- **그래프 추출**: 허용할 노드 타입(Person, Team, Division, Product, Project, Region, Incident)과 관계 타입(REPORTS_TO, LEADS, MEMBER_OF, PART_OF, DEVELOPS, WORKS_ON, OPERATES, RESPONDED_TO)을 정해 두고, LLM에 구조화 출력으로 트리플을 뽑게 한다. 스키마 밖의 결과는 버린다(strict). 로컬 8B 모델은 관계를 빠뜨리거나 방향을 뒤집을 수 있어서, 손으로 만든 정답 트리플 8개와 비교해 품질을 숫자로 본다.
- **청크와 엔티티 잇기**: 원문 청크 노드와 추출된 엔티티를 `MENTIONS` 관계로 잇는다. 이 관계를 따라 벡터 검색 결과에서 그래프로 건너간다.
- **벡터 + 그래프 검색**: 벡터 검색은 질문과 비슷한 청크를 찾지만, 답이 여러 청크에 흩어진 다단계 질문("정하은의 상사의 상사")에는 약하다. 찾은 지점에서 그래프 이웃을 붙이면 청크 경계를 넘는 관계가 문맥에 들어온다.

입력은 `data/graph/company_org.txt` 10줄이며, 두 구현 모두 2줄씩 묶어 똑같은 청크 5개로 만든다.

```mermaid
flowchart LR
    T[company_org.txt<br/>청크 5개] -->|LLM 추출<br/>스키마 제한| G[(Neo4j<br/>엔티티 + 관계)]
    T -->|MENTIONS| G
    T -->|bge-m3 임베딩| V[Neo4j 벡터 인덱스]
    Q[질문] --> V
    V -->|top_k=2| S[청크 또는 엔티티]
    S -->|그래프 이웃| C[문맥: 원문 + 트리플]
    C --> A[LLM 답변]
```

## 실행
루트에서 실행한다. Ollama(`LLM_MODEL=qwen3:8b`, `EMBED_MODEL=bge-m3`)와 Neo4j가 필요하다. 접속 정보는 `.env`의 `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`에서 읽고, 값이 없으면 `bolt://localhost:7687`, `neo4j`, `study-password`를 쓴다.

```
docker compose -f 03_database/10_neo4j_vector_graph/shared/docker-compose.yml up -d
PYTHONIOENCODING=utf-8 uv run python 03_database/10_neo4j_vector_graph/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 03_database/10_neo4j_vector_graph/llamaindex/main.py
docker compose -f 03_database/10_neo4j_vector_graph/shared/docker-compose.yml down
```

- Neo4j Browser: http://localhost:7474 (로그인 `neo4j` / `study-password`). 실행 뒤 `MATCH (n) RETURN n`으로 추출된 그래프를 눈으로 볼 수 있다.
- 데이터는 `storage/03_database__10_neo4j_vector_graph__neo4j/`에 남는다. 두 구현은 같은 DB를 쓰므로 하나씩 차례로 실행한다. 둘 다 시작할 때 `MATCH (n) DETACH DELETE n`을 하고, `DROP INDEX chunk_vector IF EXISTS`로 청크 벡터 인덱스도 지운다. `DETACH DELETE`는 인덱스를 지우지 않기 때문이다. 이 처리가 없으면 다른 구현이 남긴 같은 이름의 인덱스가 재사용된다.
- APOC 플러그인이 필요하다. LangChain `add_graph_documents`는 `apoc.merge.node`를, LlamaIndex `Neo4jPropertyGraphStore`는 `apoc.map.clean`, `apoc.create.addLabels`, `apoc.merge.relationship`을 쓴다. 처음 뜰 때 APOC를 내려받느라 접속까지 시간이 걸릴 수 있다. `neo4j:5.26.0` 이미지 태그를 받을 수 있는지는 확인하지 않았다.
- 청크 5개마다 LLM을 한 번씩 부르므로 CPU 환경에서는 추출 단계가 오래 걸릴 수 있다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 패키지 | `langchain-neo4j`, `langchain-experimental` | `llama-index-graph-stores-neo4j`, `llama-index-core` |
| LLM 설정 | `ChatOllama(temperature=0, reasoning=False)` | `Ollama(temperature=0, thinking=False)` |
| 1 초기화 | `graph.query("MATCH (n) DETACH DELETE n")` + `DROP INDEX` | `graph_store.structured_query(...)` 같은 Cypher 2개 |
| 2 추출기 | `LLMGraphTransformer(allowed_nodes, allowed_relationships, strict_mode=True)` | `SchemaLLMPathExtractor(possible_entities=Literal, possible_relations=Literal, kg_validation_schema, strict=True)` |
| 2 저장 | `convert_to_graph_documents` → `Neo4jGraph.add_graph_documents(include_source=True)` | `PropertyGraphIndex.from_documents(kg_extractors=[...], property_graph_store=Neo4jPropertyGraphStore, embed_kg_nodes=True)` |
| 저장 모양 | 청크 `(:Document {id, text})`, 엔티티 `(:Person {id})` 등, `(:Document)-[:MENTIONS]->(엔티티)` | 청크 `(:Chunk:__Node__ {id, text, embedding})`, 엔티티 `(:__Entity__:__Node__:Person {name, embedding})`, `(:Chunk)-[:MENTIONS]->(엔티티)` |
| 엔티티 이름 속성 | `id` (`.title()` 적용됨) | `name` |
| 3 추출 품질 | 정답 8개와 비교, `norm` = 공백 제거 + `casefold()` | 같은 정답 8개, 같은 `norm` |
| 4 청크 벡터 인덱스 | `Neo4jVector.from_existing_graph(node_label="Document", text_node_properties=["text"], retrieval_query=...)` | Cypher `CREATE VECTOR INDEX chunk_vector ... (1024, 'cosine')` + `db.awaitIndexes()` |
| 4 청크 검색 | `similarity_search_with_score(q, k=2)` (질문 2개 모두) | Cypher `db.index.vector.queryNodes('chunk_vector', 2, $emb)` (명세 질문 1개) |
| 5 그래프 확장 | 직접 Cypher: 청크 id → `MENTIONS` → 엔티티 → `[*1..2]` 이웃(MENTIONS 제외) | `index.as_retriever(sub_retrievers=[VectorContextRetriever(similarity_top_k=2, path_depth=1, include_text=True)])` |
| 6 답변 | LCEL `ChatPromptTemplate \| llm \| StrOutputParser()` (청크 원문 + 트리플) | `get_response_synthesizer(llm).synthesize(q, nodes)` |
| 종료 | `graph.close()` | `graph_store.close()` |

### 설계 차이
- **그래프를 "변환 결과"로 보느냐, "인덱스"로 보느냐.** LangChain은 `Document → GraphDocument`로 바꾸는 변환기(`LLMGraphTransformer`)와 저장소(`Neo4jGraph`)가 따로 있고, 둘을 사용자가 잇는다. 벡터 검색(`Neo4jVector`)도 별도 객체이고, 둘 사이를 건너는 일(청크 → MENTIONS → 이웃)은 Cypher로 직접 쓴다. LlamaIndex는 `PropertyGraphIndex` 하나가 추출·임베딩·저장을 묶고, 검색도 `as_retriever`의 하위 검색기로 꽂는다. 대신 내부 경로를 바꾸려면 검색기 구조를 알아야 한다.
- **벡터 검색의 출발점이 다르다.** LangChain 구현은 **청크** 벡터에서 출발해 MENTIONS로 엔티티에 들어간다. `VectorContextRetriever`는 **엔티티** 벡터(`__Entity__.embedding`의 `entity` 인덱스, 저장소가 자동 생성)에서 출발한다. 그래서 LlamaIndex 저장소는 청크 벡터 인덱스를 만들지 않는다. 4단계의 청크 검색은 Cypher로 인덱스를 직접 만들어야 했다. 반대로 LangChain은 엔티티 임베딩이 없다.
- **홉 수가 다르다.** 명세대로 LangChain은 1~2홉, LlamaIndex는 `path_depth=1`이다. "정하은의 상사의 상사"는 정하은 → 플랫폼팀(또는 박서연) → 이준호처럼 2단계 이상이라 LlamaIndex 쪽이 문맥에 이준호까지 닿지 못할 가능성이 더 크다. `include_text=True`로 붙는 원문 청크가 이를 일부 메운다. 두 결과를 비교할 때 이 조건 차이를 함께 봐야 한다.
- **스키마 제한 방식.** LangChain은 문자열 목록이면 관계 타입만 거르고, 어떤 타입끼리 이을 수 있는지는 제한하지 않는다(튜플 목록을 주면 방향까지 제한). LlamaIndex는 `kg_validation_schema`를 주지 않으면 라이브러리 기본 스키마(PERSON, ORGANIZATION 등)로 검증한다. 그래서 "모든 타입에 모든 관계 허용" dict를 넘겨 LangChain과 조건을 맞췄다.
- **이름 표기.** `LLMGraphTransformer`는 도구 호출 결과의 노드 id에 `.title()`을 적용한다. 그래서 `한빛DB`는 `한빛Db`, `GPU 인스턴스 프로젝트`는 `Gpu 인스턴스 프로젝트`로 저장된다. 정답 비교는 두 구현 모두 공백 제거 + `casefold()`로 이 차이를 흡수한다. 5단계에 출력되는 LangChain 트리플에는 바뀐 표기가 그대로 보인다.
- **숨은 차이.**
  - `from_existing_graph`는 노드 속성을 `"\ntext: {본문}"` 형태로 이어 임베딩한다. LlamaIndex는 청크 본문을 임베딩하므로 같은 모델이라도 점수 절댓값이 조금 다를 수 있다.
  - 청크 id는 LangChain이 `chunk-0`~`chunk-4`(직접 지정), LlamaIndex는 splitter가 만든 UUID다.
  - 차원은 LangChain이 임베딩 모델에서 재고, LlamaIndex는 `1024`로 고정했다. `EMBED_MODEL`을 바꾸면 LlamaIndex 쪽 인덱스 생성 Cypher도 고쳐야 한다.
  - 예시 트리플 10개는 LlamaIndex만 정렬해서 출력한다(LangChain 쿼리에는 `ORDER BY`가 없다).

### 실행 결과 비교
실행 미검증이라 결과는 싣지 않는다. 실행하면 다음을 나란히 보면 된다.
1. `[2]`·`=== 2` 노드·관계 수와 예시 트리플: 같은 모델·같은 청크인데 추출기 프롬프트가 달라 트리플 구성이 다를 수 있다.
2. 정답 8개 중 맞은 개수: 같은 정답 목록과 같은 정규화 규칙을 쓰므로 바로 비교할 수 있다.
3. 질문 1 "GPU 프로젝트는 누가 맡고 있어?": 정답 박서연. 7번째 줄이 든 청크(`chunk-3`)가 잡히는지 본다.
4. 질문 2 "정하은의 상사의 상사는 누구야?": 정답 이준호(정하은 → 박서연 → 이준호). 홉 수 차이와 추출 품질(LEADS/MEMBER_OF/REPORTS_TO 방향) 때문에 틀릴 수 있다.

## 더 공부할 것
- 추출 품질 올리기: 스키마를 튜플(`(Person, LEADS, Team)`)로 좁히기, `LLMGraphTransformer(ignore_tool_usage=True)` 프롬프트 기반 추출, 더 큰 모델. 엔티티 이름 정규화(동의어 병합, 엔터티 해소)도 실무에서 필요하다.
- LlamaIndex `path_depth=2`나 `LLMSynonymRetriever`, `CypherTemplateRetriever`를 섞어 2홉 질문 성능을 비교하기. LangChain은 `Neo4jVector`의 `retrieval_query` 안에 그래프 확장 Cypher를 넣어 한 번에 처리할 수 있다.
- `langchain-experimental`은 유지보수 종료(sunset) 경고가 뜬다. 대체 경로가 생기면 옮겨야 한다.
- 11번 주제(그래프 저장소 선택지)와 04_rag GraphRAG에서 이 추출 그래프를 다시 쓴다.
