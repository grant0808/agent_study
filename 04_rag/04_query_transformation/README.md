# 04 질의 변환 (Multi-query, HyDE, 질의 분해)

> **실행 미검증**: 사용자 결정으로 두 구현을 실행하지 않았다(Ollama 미연결). py_compile·import·inspect와 코드 읽기로만 검토했다. 아래에 결과 수치는 없다.

## 개념
사용자 질문은 짧고 구어체이며, 조건 여러 개가 한 문장에 섞여 있는 경우가 많다. 그대로 임베딩하면 문서 청크와 표현이 달라 관련 청크를 놓친다. 질의 변환은 검색 **전에** LLM으로 질문을 바꿔 이 차이를 줄인다.

- **Multi-query**: 질문을 표현만 다른 여러 질문으로 바꿔 각각 검색하고 합집합을 쓴다. 한 표현으로 놓친 청크를 다른 표현이 찾는다.
- **HyDE**(Hypothetical Document Embeddings): 질문 대신 "질문에 답하는 그럴듯한 가상 문단"을 임베딩한다. 의문문보다 답 문단이 문서 청크와 문체가 비슷해 벡터가 가까워진다는 가정이다. 가상 문단의 사실 여부는 상관없다. 검색에만 쓰고 답변은 실제 청크로 만든다.
- **질의 분해**: "재택근무 + 화상회의 + 기밀 자료"처럼 여러 주제가 섞인 질문을 하위 질문으로 나눠 따로 검색하고, 모은 청크로 원래 질문에 한 번 답한다.

세 방법 모두 검색 전에 LLM을 한 번 더 부르므로 지연과 비용이 늘고, LLM이 질문을 잘못 바꾸면 오히려 검색이 나빠진다. 그래서 이 주제는 각 방법을 원래 질문 검색(기준선)과 나란히 출력한다.

```mermaid
flowchart LR
    Q[원래 질문] --> B0[기준선: 그대로 top 3]
    Q --> MQ[LLM: 다른 표현 3개] --> MQS[원래+3개 각각 top 3] --> MQU[합치기 → 상위 5]
    Q --> H[LLM: 가상 답 문단] --> HS[가상 문단만 임베딩 top 3]
    Q --> D[LLM: 하위 질문 2~3개] --> DS[하위 질문마다 top 2] --> DU[중복 제거]
    B0 & MQU & HS & DU --> A[ANSWER_PROMPT + 원래 질문 → 답변]
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 04_rag/04_query_transformation/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/04_query_transformation/llamaindex/main.py
```
Ollama에 `qwen3:8b`, `bge-m3`이 있어야 한다. 말뭉치는 `data/chunking/it_security_handbook.md`, `data/parsing/remote_work_policy.txt`, `data/parsing/onboarding_guide.md`이고, 두 구현이 같은 청크를 쓰도록 문단 단위로 직접 나눈다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 청크·저장소 | `Document` + `InMemoryVectorStore` | `TextNode` + `VectorStoreIndex` (기본 인메모리 저장소) |
| 기준선 검색 | `similarity_search_with_score(k=3)` | `index.as_retriever(similarity_top_k=3).retrieve()` |
| A. Multi-query | `MultiQueryRetriever`(langchain_classic, `llm_chain=MQ_PROMPT \| llm \| StrOutputParser() \| RunnableLambda(clean_lines)`, `include_original=True`) + 점수 출력용 `PrintingRetriever`(`BaseRetriever` 하위 클래스) | `QueryFusionRetriever`를 상속한 `CleanQueryFusionRetriever`(`_get_queries` 덮어씀, `num_queries=4`, `mode="simple"`, `similarity_top_k=5`) |
| B. HyDE | LCEL `PromptTemplate \| ChatOllama \| StrOutputParser` → 가상 문단으로 `similarity_search_with_score` | `HyDEQueryTransform(include_original=False)` → `QueryBundle(custom_embedding_strs=[가상 문단])` → `retriever.retrieve(bundle)` |
| C. 질의 분해 | LCEL + `clean_lines` → 하위 질문마다 `similarity_search_with_score(k=2)` | `llm.complete` + `clean_lines` → `as_retriever(similarity_top_k=2)` |
| 답변 | `PromptTemplate.from_template(ANSWER_PROMPT) \| llm \| StrOutputParser()` | `llm.complete(ANSWER_PROMPT.format(...))` |

### 설계 차이

**1. Multi-query 결합 순서 (가장 큰 차이)**
같은 "여러 질의 → 합치기"인데 두 라이브러리가 합치는 방식이 다르다. 둘 다 라이브러리 기본 동작을 그대로 두었다.

| | LangChain `MultiQueryRetriever` | LlamaIndex `QueryFusionRetriever(mode="simple")` |
| --- | --- | --- |
| 원래 질문의 위치 | 생성 질의 **뒤**(`queries.append(query)`) | 생성 질의 **앞**(`queries = [query_bundle] + ...`) |
| 중복 제거 | `Document` 동등 비교, 첫 등장만 남김 | `node.hash` 기준, 같은 청크는 **최고 점수**로 갱신 |
| 순서 | 첫 등장 순서(검색 질의 순서) | 점수 내림차순 |
| 점수 | 사라짐(Document만 반환) | 남음(질의 중 최고 코사인) |
| 상위 5개 | 코드에서 `union[:5]` | `similarity_top_k=5` |

그래서 같은 검색 결과라도 최종 5개가 다를 수 있다. LangChain은 첫 번째 생성 질의의 결과가 앞을 채우고 원래 질문 결과는 맨 뒤라 잘릴 수 있다. LlamaIndex는 어느 질의에서 나왔든 점수가 높은 청크가 남는다. LangChain의 결합은 "검색기 결과를 모으는 목록 연산", LlamaIndex의 결합은 "점수를 가진 노드를 융합하는 연산"이다. LlamaIndex는 같은 클래스에서 `mode`만 바꿔 RRF(`reciprocal_rerank`)·상대 점수 융합으로 갈 수 있다.

**2. 질의 변환을 어디에 두는가**
- LangChain은 질의 변환을 **Runnable 체인**으로 표현한다. Multi-query의 질의 생성기도 `prompt | llm | parser`이고, HyDE 전용 구성 요소가 v1에 없어 같은 LCEL로 가상 문단을 만든 뒤 그 문자열로 검색한다. 변환과 검색은 별개 단계다.
- LlamaIndex는 질의 자체를 **`QueryBundle`** 객체로 다룬다. `query_str`(사람이 읽는 질문)과 `custom_embedding_strs`(실제로 임베딩할 문자열)를 따로 들고 있어서, HyDE는 "질문은 그대로 두고 임베딩 대상만 바꾼 QueryBundle"을 만드는 `QueryTransform`이 된다. 같은 retriever에 bundle을 넘기면 끝이다.

**3. 프롬프트를 바꾸는 방식**
- LangChain `MultiQueryRetriever`는 `llm_chain`(Runnable)을 통째로 받으므로 프롬프트·파서를 자유롭게 바꿀 수 있다. 기본 파서 `LineListOutputParser`는 빈 줄만 지워서, 번호 제거·개수 제한을 맞추려고 `clean_lines`를 체인 끝에 붙였다.
- LlamaIndex `QueryFusionRetriever`는 `query_gen_prompt`를 문자열로 받고 `{query}`·`{num_queries}` 변수 이름이 고정이다. 명세의 `{question}` 프롬프트를 쓰려고 `_get_queries`만 덮어썼다(검색·결합은 그대로). `HyDEQueryTransform`은 `{context_str}`을 쓰므로 `PromptTemplate(..., template_var_mappings={"context_str": "question"})`로 이름만 연결했다. LlamaIndex는 구성 요소 안쪽 프롬프트 변수 이름이 정해져 있고, 이름을 맞추는 장치(`template_var_mappings`)를 따로 제공한다.

**4. 질의 분해는 두 쪽 모두 직접 구현**
LlamaIndex `SubQuestionQueryEngine`은 하위 질문마다 도구(쿼리 엔진)를 고르고 하위 답변을 합성하는 구조라, "하위 질문마다 top 2 → 청크를 모아 한 번 답변"과 다르다. 같은 동작을 보장하려고 두 구현 모두 LLM 호출 + 줄 나누기(`clean_lines`)로 만들었다.

**5. 작은 차이**
- HyDE 가상 문단: LangChain은 `.strip()` 뒤 임베딩하고, LlamaIndex는 `predict` 결과를 그대로 임베딩한다. 앞뒤 공백 정도의 차이다.
- 기준선 출력 위치: LangChain은 각 방법 바로 앞, LlamaIndex는 처음에 세 질문을 몰아서 출력한다.

### 실행 결과 비교
실행 미검증이다. 실행하면 아래를 비교해 보면 된다.
- A: 두 구현의 생성 질의 3개(temperature=0이라도 LangChain은 `ChatOllama`, LlamaIndex는 `Ollama` 래퍼를 거쳐 다를 수 있음)와 최종 5개 id. 질의별 검색 결과가 같아도 위 결합 순서 차이로 5개가 다를 수 있다.
- B: 기준선 top 3와 HyDE top 3가 얼마나 겹치는지, 가상 문단이 실제 규정과 다른 내용을 지어냈을 때도 맞는 청크를 찾는지.
- C: 기준선 top 3가 한 주제(예: 재택근무)에 몰리는지, 하위 질문 검색이 화상회의·기밀 자료 청크까지 넓게 모으는지.

## 더 공부할 것
- `QueryFusionRetriever(mode="reciprocal_rerank")`로 RRF 결합을 써 보고, LangChain `MultiQueryRetriever` 결과와 순서를 비교하기.
- 질의 변환 결과는 LLM 출력이라 매번 검사해야 한다. 줄 정리 규칙(번호·기호 제거, 최대 개수)이 없으면 "다음은 질문 3개입니다:" 같은 줄까지 질의가 된다.
- 질의 변환은 검색 전 LLM 호출을 늘린다. 실무에서는 질문 유형별로 변환을 켜고 끄는 라우팅(→ `04_rag/09_adaptive_rag`, `04_rag/10_agentic_rag`)과 함께 쓴다.
- 재순위화와 조합: Multi-query로 후보를 넓히고 재순위화(→ `04_rag/03_reranking`)로 좁히는 구성.
