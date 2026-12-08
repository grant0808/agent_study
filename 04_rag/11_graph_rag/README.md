# 11 Graph RAG (Text2Cypher) vs 문장 벡터 RAG

> **실행 미검증.** 사용자 결정에 따라 두 구현을 실행하지 않았다. 검토는 py_compile, import, 라이브러리 소스 읽기로만 했다. 아래에는 결과 수치나 실제 답변이 없다.

## 개념
벡터 RAG는 질문과 "비슷한 문장"을 몇 개 찾아 LLM에게 넘긴다. 그래서 답이 여러 문장에 흩어져 있으면 약하다. 예를 들어 "정하은의 상사의 상사"를 알려면 정하은 → 박서연 → 이준호로 두 번 건너가야 한다. "기술본부 팀 수"처럼 세어야 하는 질문도 약하다.
Graph RAG(Text2Cypher)는 이 사실들을 Neo4j 그래프(노드·관계)로 저장해 둔다. LLM은 그래프 스키마를 보고 **Cypher 질의를 직접 쓰고**, DB가 관계 따라가기와 집계를 정확하게 계산한다. LLM은 결과 행만 보고 답을 쓴다.
대신 위험이 새로 생긴다. LLM이 없는 라벨을 쓰거나 관계 방향을 거꾸로 쓰거나 문법을 틀리면 결과가 비거나 오류가 난다. 쓰기 질의(CREATE·DELETE 등)를 만들 수도 있다. 그래서 두 구현 모두 생성된 Cypher를 출력하고, 같은 정규식 `\b(CREATE|MERGE|DELETE|SET|REMOVE|DROP)\b`(대소문자 무시)에 걸리면 실행 전에 막는다.
이 방식이 맞는 경우: 데이터가 이미 개체·관계로 정리돼 있고, 질문이 다단계 관계·집계·조건 조합일 때. 맞지 않는 경우: 서술형 문서의 뉘앙스를 묻는 질문(벡터 RAG가 낫다).

```mermaid
flowchart LR
  Q[질문] --> V[벡터 RAG: bge-m3 top 3 줄 청크] --> A1[ANSWER_PROMPT 답변]
  Q --> S[그래프 스키마 + CYPHER_PROMPT] --> C[LLM이 Cypher 생성]
  C --> G{쓰기 키워드?}
  G -- 예 --> X[실행 안 함]
  G -- 아니오 --> N[Neo4j 실행, 결과 행 최대 10] --> A2[GRAPH_ANSWER_PROMPT 답변]
```

## 실행
```
docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml up -d
PYTHONIOENCODING=utf-8 uv run python 04_rag/11_graph_rag/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/11_graph_rag/llamaindex/main.py
docker compose -f 03_database/09_graph_db_basics/shared/docker-compose.yml down
```
Ollama(`qwen3:8b`, `bge-m3`)와 APOC 플러그인이 켜진 Neo4j가 필요하다. compose에 `NEO4J_PLUGINS: '["apoc"]'`가 들어 있다. 두 구현 모두 시작할 때 그래프를 지우고 `03_database/09_graph_db_basics/shared/seed.cypher`를 다시 넣는다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 그래프 연결 | `Neo4jGraph`를 상속한 `ReadOnlyNeo4jGraph` | `Neo4jPropertyGraphStore` |
| seed 적재 | `graph.query(stmt)` | `graph_store.structured_query(stmt)` |
| 스키마 문자열 | `graph.refresh_schema()` → `chain.graph_schema` | `get_schema_str(refresh=True)` |
| Cypher 생성·실행 | `GraphCypherQAChain.from_llm(cypher_prompt=…, validate_cypher=True, top_k=10)` | `PropertyGraphIndex.from_existing` + `TextToCypherRetriever`를 상속한 `RowLimitedTextToCypherRetriever` |
| 코드 블록 제거 | 체인에 내장(`extract_cypher`) | `cypher_validator` 훅(`check_cypher`)에서 직접 처리 |
| 읽기 전용 검사 | `ReadOnlyNeo4jGraph.query` 오버라이드 | `cypher_validator` 훅(`check_cypher`) |
| 결과 행 제한 | `top_k=10`(체인 인자) | `retrieve_from_graph` 오버라이드에서 `[:MAX_ROWS]` |
| 답변 생성 | 체인 내부 `qa_prompt` | `get_response_synthesizer(text_qa_template=…)` + `RetrieverQueryEngine` |
| 벡터 기준선 | `InMemoryVectorStore` + `PromptTemplate \| ChatOllama \| StrOutputParser` | `VectorStoreIndex(TextNode…)`.`as_query_engine(similarity_top_k=3)` |

### 설계 차이
- **체인 하나 vs 검색기 + 합성기.** LangChain의 `GraphCypherQAChain`은 "Cypher 생성 → 실행 → 답변" 세 단계를 한 체인에 묶었고, 중간 결과는 `return_intermediate_steps`로 돌려받는다. LlamaIndex는 같은 일을 둘로 나눈다. 검색기(`TextToCypherRetriever`: 생성+실행 → 결과를 노드 하나로 감쌈)와 응답 합성기(답변)다. 그래프 질의 결과도 결국 "검색된 노드"로 다뤄서 벡터 RAG와 같은 query engine 틀에 들어간다. 이것이 LlamaIndex의 노드·인덱스 중심 사고방식이다.
- **끼어들 수 있는 지점.** LlamaIndex는 `cypher_validator`라는 공식 훅이 있어서, 실행 직전 Cypher를 검사하고 고칠 수 있다. LangChain 체인에는 그런 훅이 없다. 그래서 체인이 부르는 그래프 객체의 `query()`를 오버라이드해 막았다. `allow_dangerous_requests=True`는 위험을 알고 쓴다는 동의일 뿐, 검사가 아니다. 실서비스에서는 두 경우 모두 읽기 전용 DB 계정이 더 확실하다.
- **내장된 보정.** LangChain은 `validate_cypher=True`일 때 `CypherQueryCorrector`가 스키마와 비교해 관계 방향을 교정하고, 고칠 수 없으면 질의를 비운다. 이때는 실행하지 않고 빈 결과로 답한다. `extract_cypher`는 코드 블록 제거와 함께 공백이 든 이름에 백틱을 씌운다. LlamaIndex에는 둘 다 없어서, 방향을 틀린 Cypher는 그대로 실행돼 빈 결과가 날 수 있다. 코드 블록은 `check_cypher`에서 직접 제거했다.
- **답변 문맥 다루기.** LlamaIndex의 Text2Cypher 노드는 기본 템플릿이 Cypher까지 본문에 넣는다. `include_raw_response_as_metadata=True`로 붙인 metadata도 LLM 문맥에 따라 들어간다. 그래서 LlamaIndex 구현은 세 가지를 해서 "결과 행만, 최대 10행"을 맞췄다. `response_template="{response}"`, `excluded_llm_metadata_keys=["query","response"]`, 본문 `[:MAX_ROWS]` 자르기다. LangChain은 `context`에 결과 행 리스트만 넣고 `top_k`로 자른다.
- **스키마 문자열.** LangChain은 `from_llm`이 structured schema로 다시 만든 `chain.graph_schema`를, LlamaIndex는 `get_schema_str()`를 프롬프트에 넣는다. 둘 다 노드 속성·관계 속성·관계 목록을 담지만 문구는 다를 수 있다. 두 구현 모두 이 문자열을 출력하니, 실행해서 비교해 보면 된다. 두 라이브러리 모두 스키마를 조회할 때 APOC를 쓴다.
- **그 밖의 사소한 차이.** 프롬프트 문구는 두 구현이 같다. LlamaIndex 합성기는 변수 이름만 `{context_str}`/`{query_str}`로 쓴다. 출력되는 "결과 행 N개"는 LangChain이 잘린 뒤의 수, LlamaIndex가 잘리기 전의 전체 수다(출력은 최대 10행). LlamaIndex의 행 제한은 동기 경로(`use_async=False`)에만 걸려 있다.

### 실행 결과 비교
실행 미검증이라 결과가 없다. 위 실행 명령으로 돌린 뒤 질문별로 확인할 것은 다음과 같다.
1. "정하은의 상사의 상사" — 벡터 top 3에 정하은·박서연·이준호 관계 문장이 모두 들어오는가. 생성된 Cypher가 관계를 두 번 건너가는가.
2. "기술본부에 속한 팀 수" — 벡터 RAG가 문장들을 보고 직접 세는지, Graph RAG가 `count()`로 세는지.
3. "서울 리전 장애에 대응한 팀의 팀장" — 관계 두 개(대응, 팀장)를 잇는 Cypher를 만드는가. 관계 방향이 틀렸을 때 LangChain 교정기가 고치는지, LlamaIndex는 빈 결과가 나는지.

## 더 공부할 것
- Cypher 생성 품질 높이기: few-shot 예시(LangChain `examples`), 스키마를 줄이기(LlamaIndex `get_schema_str(include_types=…)`), 실패 시 오류를 넣어 다시 생성하기.
- 그래프를 손으로 만들지 않고 LLM으로 추출하기: `03_database/10_neo4j_vector_graph`(그래프 추출·벡터+그래프 확장).
- 벡터 검색과 그래프 질의를 함께 쓰는 하이브리드: LlamaIndex `PGRetriever`에 여러 sub-retriever 넣기.
- 운영: 읽기 전용 DB 계정, 질의 타임아웃, 결과 행 제한은 프롬프트가 아니라 DB나 코드에서 강제한다.
