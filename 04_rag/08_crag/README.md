# Corrective RAG (CRAG)

> **실행 미검증**: 사용자 결정으로 main.py를 실행하지 않았고 Ollama에도 접속하지 않았다. 아래 내용은 py_compile·import·inspect, 설치된 라이브러리 소스 확인, 코드와 데이터 파일 읽기를 근거로 한다. 결과 예시와 수치는 싣지 않는다.

## 개념
일반 RAG는 검색 결과가 틀려도 그대로 LLM에 넘긴다. CRAG(Corrective RAG)는 검색과 생성 사이에 **평가기**를 둔다. LLM이 검색된 청크마다 `correct` / `ambiguous` / `incorrect`를 매기고, 그 결과로 흐름을 고른다.

- **CORRECT**: correct 청크가 하나라도 있으면 correct 청크만 근거로 답한다.
- **INCORRECT**: 모두 incorrect면 내부 결과를 버리고, 질문을 다시 써서 외부 출처를 검색해 그 결과만 쓴다.
- **AMBIGUOUS**: 그 외(correct는 없고 ambiguous가 있음)에는 ambiguous 청크에 외부 검색 결과를 더한다.

외부 검색에는 외부 출처에 맞게 **재작성한 질문**을 쓰고, 답변에는 **원래 질문**을 쓴다. 재작성은 검색을 위한 도구일 뿐이고 사용자가 물은 것은 원래 질문이기 때문이다.

```mermaid
flowchart LR
    Q[질문] --> R[retrieve<br/>내부 top 3]
    R --> G[grade<br/>청크별 correct/ambiguous/incorrect]
    G -->|CORRECT| GEN[generate]
    G -->|AMBIGUOUS / INCORRECT| RW[rewrite<br/>FAQ용 질문]
    RW --> E[external_search<br/>외부 FAQ top 2]
    E --> GEN
    GEN --> A[답변 + 근거 id]
```

### 웹 검색 대신 로컬 FAQ를 쓴 이유
원 논문은 내부 검색이 실패하면 웹 검색으로 보강한다. 여기서는 `data/parsing/benefits_faq.html`의 Q&A 3개를 "외부 출처"로 쓴다.
- **오프라인·무료**: 웹 검색 API(Tavily 등)는 키와 비용, 네트워크가 필요하다. 학습 환경은 Ollama만으로 돌아가야 한다.
- **재현성**: 웹 검색 결과는 날마다 바뀐다. 로컬 문서는 두 구현이 언제나 같은 외부 결과를 받으므로 라이브러리 차이만 비교할 수 있다.
- **보정 흐름이 보이는 데이터**: 내부 말뭉치(보안 핸드북·재택근무 정책·온보딩)에는 복리후생 내용이 없다. 그래서 "자기계발비" 질문은 내부 검색이 빗나가고(INCORRECT 기대) FAQ에서 답을 찾는 보정 경로를 볼 수 있다.
- 외부 출처를 내부와 **다른 저장소**에 둔 이유: 한 저장소에 섞으면 "보정 단계에서만 외부를 찾는다"는 CRAG의 구조가 사라진다.

FAQ 추출은 BeautifulSoup으로 `<main>` 직속 `<h2>` 중 `Q.`로 시작하는 것과 그 바로 다음 형제 요소(`<p>` 또는 `<ul>`)를 묶어 `"{질문}\n{답}"`으로 만든다(`<ul>`의 항목은 공백 하나로 이음, id `faq-00`~`faq-02`). nav·footer·script는 `<main>` 밖이라 자연히 빠진다.

## 실행
루트에서 실행한다. Ollama(`qwen3:8b`, `bge-m3`)가 필요하다.

```
PYTHONIOENCODING=utf-8 uv run python 04_rag/08_crag/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/08_crag/llamaindex/main.py
```

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 내부 청크 | `Document(id, page_content, metadata)` 직접 생성 | `TextNode(id_, text, metadata, excluded_embed_metadata_keys, excluded_llm_metadata_keys)` 직접 생성 |
| 외부 Q&A | `BeautifulSoup` → `Document` | `BeautifulSoup` → `TextNode` |
| 저장소 | `InMemoryVectorStore` 2개(내부·외부) + `OllamaEmbeddings` | `VectorStoreIndex` 2개 + `Settings.embed_model = OllamaEmbedding` |
| 흐름 정의 | `StateGraph(CRAGState)`, `add_node`, `add_edge` | `Workflow` 하위 클래스, `@step` 메서드 |
| 상태 전달 | `TypedDict` 공유 상태, 노드는 바꾼 키만 반환 | `Event` 하위 클래스(`RetrieveEvent`, `RewriteEvent`, `ExternalSearchEvent`, `GenerateEvent`)에 필요한 값을 실어 보냄 |
| retrieve | `store.similarity_search_with_score(q, k=3)` | `index.as_retriever(similarity_top_k=3).aretrieve(q)` |
| grade | `PromptTemplate \| llm.with_structured_output(Grade)` | `llm.astructured_predict(Grade, PromptTemplate(GRADE_PROMPT), ...)` |
| 분기 | `add_conditional_edges("grade", route, ["generate", "rewrite"])` | `grade`의 반환 타입 `GenerateEvent \| RewriteEvent` |
| rewrite | `PromptTemplate \| llm \| StrOutputParser()` | `llm.apredict(PromptTemplate(REWRITE_PROMPT), ...)` |
| external_search | `ext_store.similarity_search_with_score(rewritten, k=2)` | `external.as_retriever(similarity_top_k=2).aretrieve(rewritten)` |
| generate | `PromptTemplate(ANSWER_PROMPT) \| llm \| StrOutputParser()` | `llm.apredict(PromptTemplate(ANSWER_PROMPT), ...)` |
| 실행 | `app.invoke({"question": q})`(동기) | `await workflow.run(question=q)`(비동기), `timeout=600` |

### 설계 차이
- **그래프를 어디에 적는가.** LangGraph는 노드와 엣지를 그래프 객체에 **명시적으로 등록**한다. 분기는 상태를 보고 다음 노드 이름을 돌려주는 `route` 함수로 따로 드러난다. LlamaIndex Workflow는 엣지를 등록하지 않는다. 스텝의 타입 힌트(받는 Event → 돌려주는 Event)가 곧 엣지이고, 분기는 "어떤 Event를 돌려주느냐"로 표현한다. 그래서 LangChain은 판정(`grade`)과 길 고르기(`route`)가 나뉘고, LlamaIndex는 `grade` 스텝 하나가 판정과 분기를 함께 한다.
- **상태를 어떻게 넘기는가.** LangGraph는 모든 노드가 하나의 공유 dict를 읽고 고친다. CORRECT 경로에서 `external`이 비어 있어도 `generate`는 `state.get("external", [])`로 꺼내면 된다. Workflow는 공유 상태 없이 Event에 필요한 값을 실어 나른다. 그래서 `question`·`verdict`·`kept`를 `RewriteEvent` → `ExternalSearchEvent` → `GenerateEvent`로 계속 옮겨 담는다. 값이 어디서 오는지는 명확하지만 필드가 반복된다(공유 상태가 필요하면 Workflow `Context`를 쓸 수 있으나 이 구현은 쓰지 않았다).
- **CRAG 완성품.** 두 라이브러리 모두 코어에 CRAG 구성 요소가 없어 직접 짰다. LlamaIndex에는 `llama-index-packs-corrective-rag` 팩이 있지만 Tavily 웹 검색 전제이고 설치되어 있지 않다.
- **구조화 출력.** 둘 다 Ollama `format`에 `Grade`의 JSON 스키마를 넘겨 출력을 세 값 중 하나로 강제한다(LangChain `with_structured_output` 기본 `method="json_schema"`, LlamaIndex `Ollama.astructured_predict` 기본 모드). 파싱에 실패하면 둘 다 예외가 그대로 올라가 프로그램이 멈춘다. 재시도나 대체값은 없다. 실서비스라면 실패를 `incorrect`나 `ambiguous`로 처리하는 규칙을 정해야 한다.
- **timeout.** LlamaIndex `Workflow`는 기본 `timeout=45.0`초로 한 번의 `run` 전체를 끊는다. 질문당 LLM 호출이 최대 5번(평가 3, 재작성 1, 답변 1)이라 `timeout=600`으로 늘렸다. LangGraph `invoke`는 기본 전체 timeout이 없다.
- **같게 맞춘 것.** 청크 분할(라이브러리 분할기 없이 직접), FAQ 추출 코드, 세 프롬프트와 질문 문자열, 판정 규칙, context 형식(`"[id] text"`, 내부 청크 → 외부 Q&A 순), 평가 입력은 본문만. LlamaIndex는 metadata 키를 모두 제외해 임베딩·LLM 입력도 본문만 쓴다.
- **숨은 차이.** 두 `Grade` docstring이 달라 Ollama에 넘어가는 스키마의 `description`이 다르다(필드는 같음). 출력 형식(점수 종류 표기, 미리보기 줄바꿈, LlamaIndex의 답변 `.strip()`)이 조금 다르다.

### 실행 결과 비교
실행 미검증이라 결과는 싣지 않는다. 실행하면 다음을 나란히 보면 된다.
1. `[retrieve]` 내부 top 3: 같은 청크·같은 임베딩·코사인이므로 두 구현의 id 순서가 같아야 한다.
2. `[grade]` 청크별 평가와 판정: 기대는 질문 1 CORRECT, 질문 2 INCORRECT, 질문 3 CORRECT 또는 AMBIGUOUS. LLM 판단이라 두 구현이 다를 수 있다. 다르면 프롬프트 전달 방식(채팅 메시지 구성) 차이를 의심한다.
3. `[rewrite]`·`[external_search]`: 질문 2에서 재작성 질문으로 `faq-00`(자기계발비)이 1위로 나오는지.
4. `[generate]` 근거 id: CORRECT면 내부 id만, INCORRECT면 `faq-` id만, AMBIGUOUS면 둘이 섞여 있어야 한다.

## 더 공부할 것
- 원 논문(Yan et al., 2024)은 문서를 "지식 조각"으로 나눠 걸러내는 decompose-then-recompose 단계도 둔다. 이 구현은 청크 단위 평가만 한다.
- 평가기 비용: 청크마다 LLM을 한 번씩 부르므로 top k만큼 지연이 늘어난다. 가벼운 분류 모델이나 재순위화 점수 임계값(03_reranking)으로 대체할 수 있다.
- 07_self_rag(생성 후 평가)와 09_adaptive_rag(질문 종류에 따라 경로 선택)와 비교하면 "어느 시점에 무엇을 평가하는가"의 차이가 보인다.
- 실제 웹 검색으로 바꾸려면 `external_search` 노드/스텝만 교체하면 된다. 그래프 구조는 그대로다.
