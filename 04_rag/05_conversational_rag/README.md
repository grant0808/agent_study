# 05 대화형 RAG (질문 재작성 후 검색)

> **실행 미검증**: 사용자 결정으로 두 구현을 실행하지 않았다(Ollama 미연결). py_compile·import와 코드·라이브러리 소스 읽기로만 검토했다. 아래에 결과 수치는 없다.

## 개념
대화에서 두 번째 질문부터는 앞 대화에 기대는 경우가 많다. "그럼 신청은 언제까지 해야 하나요?"는 "재택근무 신청"이라는 말이 빠져 있어서, 그대로 임베딩해 검색하면 엉뚱한 "신청" 청크를 찾을 수 있다.

대화형 RAG는 검색 **전에** 대화 기록과 후속 질문을 LLM에 주고, 기록 없이도 이해되는 독립 질문으로 다시 쓴다(condense). 예를 들면 "재택근무 신청은 언제까지 해야 하나요?"가 된다. 검색은 이 독립 질문으로 하고, 답한 뒤 질문과 답을 기록에 쌓는다.

첫 턴은 기록이 없으므로 재작성하지 않는다. 비용은 턴마다 재작성 LLM 호출 한 번이다. 재작성이 틀리면(예: "그때"를 잘못 해석) 검색도 틀어진다. 그래서 두 구현 모두 재작성된 질문을 출력하고, 기록 없이 후속 질문만 검색한 기준선과 나란히 보여 준다.

```mermaid
flowchart LR
    H[(대화 기록)] --> C
    Q[후속 질문] --> C{기록 있음?}
    C -- 아니오 --> S[원래 질문]
    C -- 예 --> R[LLM: CONDENSE_PROMPT] --> S2[독립 질문]
    S & S2 --> V[벡터 검색 top 3] --> A[LLM: ANSWER_PROMPT → 답변]
    A --> H
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 04_rag/05_conversational_rag/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/05_conversational_rag/llamaindex/main.py
```
Ollama에 `qwen3:8b`, `bge-m3`이 있어야 한다. 말뭉치는 `data/chunking/it_security_handbook.md`, `data/parsing/remote_work_policy.txt`, `data/parsing/onboarding_guide.md`이고, 두 구현이 같은 청크를 쓰도록 문단 단위로 직접 나눈다. 대화는 3턴이다(재택 횟수 → "그럼 신청은 언제까지" → "그때 기밀 자료를 보려면").

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 청크·저장소 | `Document` + `InMemoryVectorStore` | `TextNode` + `VectorStoreIndex` (기본 인메모리 저장소) |
| 검색기 | `similarity_search_with_score(k=3)`를 감싼 `RunnableLambda` (점수를 metadata에 실음) | `index.as_retriever(similarity_top_k=3)` |
| 재작성 + 검색 | `create_history_aware_retriever(llm, retriever, prompt)` | `CondensePlusContextChatEngine`(`condense_prompt`) |
| 답변 | `create_stuff_documents_chain(document_prompt="[{id}] {page_content}", document_separator="\n\n")` + `create_retrieval_chain` | 같은 엔진(`context_prompt`), 내부적으로 `CompactAndRefine` |
| 대화 기록 저장 | 호출자가 들고 있는 파이썬 리스트(`HumanMessage`/`AIMessage`) | `ChatMemoryBuffer.from_defaults(token_limit=3000)`, 엔진이 `chat()` 끝에 `put` |
| 재작성 질문 꺼내기 | 검색 함수가 받은 질의를 `queries`에 기록 | `response.sources[0].raw_input["message"]` |

### 설계 차이

**1. 대화 기록을 누가 들고 있는가 (가장 큰 차이)**
- LangChain 체인은 **상태가 없다**. `create_retrieval_chain`이 만든 것은 dict를 받아 dict를 돌려주는 Runnable일 뿐이다. 그래서 기록은 호출하는 쪽의 리스트에 쌓고, 호출할 때마다 `chat_history`로 넘긴다. 답을 받은 뒤 기록에 추가하는 것도 호출자가 한다. 기록을 저장하는 위치(메모리, DB, LangGraph 체크포인터)는 체인 밖에서 정한다.
- LlamaIndex `CondensePlusContextChatEngine`은 **상태를 가진 객체**다. `memory`를 받아 두고, `chat(message)` 한 번 안에서 기록 읽기 → 재작성 → 검색 → 답변 → 질문·답변 `put`을 모두 한다. 호출자는 질문 문자열만 넘긴다. `ChatMemoryBuffer`는 토큰 한도를 넘으면 오래된 메시지부터 잘라 낸다.

**2. 답변 단계에 무엇이 들어가는가 (허용한 구조 차이)**
- LangChain: ANSWER_PROMPT 하나에 문맥과 **재작성된 독립 질문**만 넣는다. 답변 LLM은 대화 기록을 보지 않는다. 그래서 `{question}`에 원래 후속 질문("그럼 신청은…")을 넣으면 LLM이 "그럼"이 무엇을 가리키는지 모른다. 이 구현은 검색 함수가 기록한 질의를 `RunnablePassthrough.assign(question=...)`으로 넣는다. 재작성 LLM 호출은 `create_history_aware_retriever` 안에서 턴마다 한 번이다.
- LlamaIndex: 엔진이 ANSWER_PROMPT를 **시스템 메시지**로 넣고, 그 뒤에 대화 기록 메시지들과 **원래** 후속 질문(사용자 메시지)을 붙인다(`get_prefix_messages_with_context`). 재작성 질문은 검색에만 쓰고, 답변 LLM은 기록을 직접 보고 맥락을 잡는다. 시스템 메시지 안의 `{question}`도 원래 질문이다.
- 같은 ANSWER_PROMPT를 쓰지만 답변 LLM이 받는 입력은 다르다. LangChain은 "독립 질문 하나로 끝내는" 구조, LlamaIndex는 "검색만 독립 질문으로 하고 답변은 채팅으로 하는" 구조다.

**3. 프롬프트를 라이브러리에 맞추는 방식**
- LangChain `create_history_aware_retriever`는 프롬프트에 `input` 변수가 있어야 한다(없으면 ValueError). 그래서 CONDENSE_PROMPT의 `{question}`만 `{input}`으로 바꿨다. 렌더링되는 글자는 같다. 기록 문자열(`사용자: …`/`도우미: …`)은 호출자가 만들어 넘기므로 형식을 자유롭게 정할 수 있다.
- LlamaIndex 엔진은 변수 이름(`chat_history`·`question`, `context_str`·`query_str`)과 기록 형식(`user: …`/`assistant: …`)을 정해 두고 있다. 명세 문구를 그대로 두려고 `PromptTemplate(function_mappings=...)`로 `{context}`←`context_str`, `{question}`←`query_str`을 연결했다. 기록은 같은 `memory`를 다시 읽어 한국어 역할명으로 바꿨다. 엔진을 상속하지 않고 프롬프트만 바꾼 방식이다.

**4. context `[id] 본문` 만들기**
- LangChain: `document_prompt`(문서 하나의 형식)와 `document_separator`로 바로 만든다.
- LlamaIndex: 노드가 LLM에 보일 모습을 노드 자신이 정한다. `excluded_llm_metadata_keys`로 `id`만 남기고 `metadata_template="[{value}]"`, `text_template="{metadata_str} {content}"`를 주어 `get_content(LLM)`이 `[id] 본문`이 되게 했다. 임베딩용 제외 키는 세 개 모두라 검색 점수는 본문만 반영한다. 명세는 LLM용도 모든 키를 빼라고 했지만, 그러면 이 형식을 만들 수 없어서 생긴 차이다. 청크 연결은 `PromptHelper.repack`이 `"\n\n"`으로 한다.

**5. 재작성 질문을 꺼내는 방법**
- LangChain `create_history_aware_retriever`는 문서 리스트만 돌려주고 재작성 문자열은 밖으로 내보내지 않는다. 그래서 검색 함수가 받은 입력(=재작성 결과)을 기록했다. 따로 재작성 체인을 한 번 더 부르면 출력하는 질문과 실제 검색 질의가 달라질 수 있다(검토 F1에서 고침).
- LlamaIndex는 엔진이 검색 기록을 `ToolOutput`으로 응답에 붙이고, `raw_input["message"]`가 재작성 질문이다. `verbose=True`로 켜면 "Condensed question: …"도 출력된다.

### 실행 결과 비교
실행 미검증이다. 실행하면 아래를 비교해 보면 된다.
- 기준선(기록 없이 "그럼 신청은 언제까지 해야 하나요?") top 3와 2턴의 top 3: 재작성 뒤 재택근무 신청 청크로 바뀌는지.
- 두 구현의 2·3턴 재작성 질문: 같은 CONDENSE_PROMPT라도 LLM 래퍼(`ChatOllama` vs `Ollama`, 채팅 vs 완성 호출)가 달라 문장이 다를 수 있다. 3턴의 "그때"가 "재택근무할 때"로 풀리는지.
- 답변: LangChain은 독립 질문만 보고, LlamaIndex는 기록과 원래 질문을 함께 보고 답한다. 문맥이 같아도 답의 길이나 앞 대화 인용 여부가 다를 수 있다.
- 마지막 기록 출력: 둘 다 6개 메시지(사용자·도우미 × 3)여야 한다.

## 더 공부할 것
- 기록이 길어질 때: `ChatMemoryBuffer`의 token_limit 자르기와, LangChain에서 기록을 직접 자르거나 요약하는 방법(`trim_messages` 등)을 비교하기.
- LangChain에서 기록 저장을 체인 밖이 아니라 LangGraph 체크포인터(thread_id별 상태)로 옮기기. 에이전트 파트와 이어진다.
- 재작성이 필요 없는 질문까지 매번 재작성하면 비용이 든다. 질문 유형에 따라 재작성을 건너뛰는 라우팅(→ `04_rag/09_adaptive_rag`)과 같이 생각하기.
- 재작성 자체가 질의 변환의 한 종류다(→ `04_rag/04_query_transformation`). Multi-query나 HyDE와 조합할 수 있다.
