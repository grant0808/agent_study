# 부모-자식 청킹 (작게 검색, 크게 반환)

> **실행 미검증.** 사용자 결정으로 main.py를 실행하지 않았고 Ollama도 호출하지 않았다. `py_compile`, import, 코드 읽기로만 검토했다. 아래에 실행 결과 수치는 없다.

## 개념
청크 크기에는 트레이드오프가 있다. 작은 청크는 한 가지 내용만 담아 질문과 임베딩이 또렷하게 맞으므로 검색이 정확하다. 하지만 LLM에 주기에는 문맥이 모자란다. 큰 청크는 문맥이 풍부하지만 여러 내용이 섞여 임베딩이 흐려진다.
부모-자식 청킹은 두 크기를 함께 쓴다. 문서를 큰 부모 청크(800자)로 나누고, 부모를 다시 작은 자식 청크(200자)로 나눈다. 임베딩은 자식만 하고 부모는 id로 꺼낼 수 있게 보관한다. 검색은 자식으로 하고, LLM에는 걸린 자식의 부모(또는 합쳐진 큰 덩어리)를 준다.
답의 근거가 한 절 안에서 여러 문단에 흩어져 있을 때 쓸모가 있다. 테스트 질문 1의 "16자 이상·60일마다 변경·공유 금지"가 그런 경우다.

```mermaid
flowchart LR
  D[문서] -->|부모 분할 800자| P[부모 청크<br>docstore, 임베딩 안 함]
  P -->|자식 분할 200자| C[자식 청크<br>벡터 저장소, 임베딩]
  Q[질문] -->|유사도 검색| C
  C -->|자식→부모 id| R{반환 규칙}
  R -->|LangChain: 걸리면 항상| P2[부모 반환]
  R -->|LlamaIndex: 부모의 자식 중 절반 넘게 걸리면| P3[부모로 합침, 아니면 자식 그대로]
  P2 --> L[LLM 답변]
  P3 --> L
```

## 실행
```bash
PYTHONIOENCODING=utf-8 uv run python 02_chunking/03_parent_child/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 02_chunking/03_parent_child/llamaindex/main.py
```
루트에서 실행한다. Ollama(`qwen3:8b`, `bge-m3`)가 필요하다. 입력은 `data/chunking/it_security_handbook.md`(1,756자, `##` 절 6개)다.

출력은 세 단계다.
1. [분할] 부모·자식 수와 자식→부모 연결 앞 5개
2. [비교 검색] 질문마다 a(자식만 top_k=3)와 b(부모 반환·자동 병합)
3. [답변] b의 결과를 컨텍스트로 쓴 LLM 답변

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 로드 | `TextLoader` | `Document(text=...)` |
| 부모·자식 분할 | `RecursiveCharacterTextSplitter` 두 개(800/200, 글자 기준)를 `ParentDocumentRetriever`에 넘김 | `HierarchicalNodeParser.from_defaults(node_parser_ids=..., node_parser_map=...)` + `SentenceSplitter(tokenizer=list)` 두 개(800/200) |
| 자식→부모 연결 | 자식 `metadata["doc_id"]` = 부모 키 | 노드 관계 `node.parent_node` / `node.child_nodes` |
| 자식 저장 | `InMemoryVectorStore` | `VectorStoreIndex(get_leaf_nodes(...))` |
| 부모 저장 | `InMemoryStore` | `StorageContext.docstore` (부모·자식 모두 넣음) |
| 저장 실행 | `retriever.add_documents(docs)` 한 번에 분할·저장 | 분할 → `docstore.add_documents` → 인덱스 생성을 직접 이어 붙임 |
| a. 자식만 검색 | `vectorstore.similarity_search(q, k=3)` | `index.as_retriever(similarity_top_k=3)` |
| b. 큰 문맥 반환 | `ParentDocumentRetriever.invoke(q)` (`search_kwargs={"k": 3}`) | `AutoMergingRetriever(as_retriever(similarity_top_k=6), storage_context, simple_ratio_thresh=0.5)` |
| 답변 | `PromptTemplate \| ChatOllama(reasoning=False) \| StrOutputParser()` | `Settings.llm.complete(...)` (`Ollama(thinking=False)`) |

### 설계 차이
- **부모로 올리는 규칙이 다르다.** 이 주제의 핵심 차이다.
  - `ParentDocumentRetriever`는 규칙이 없다. 자식이 하나라도 걸리면 그 부모 전체를 돌려주고, 같은 부모는 한 번만 넣는다. 결과는 항상 부모 문서다.
  - `AutoMergingRetriever`는 부모마다 "걸린 자식 수 / 전체 자식 수"를 계산한다. 이 값이 `simple_ratio_thresh`를 **넘을 때만**(`>`, 같으면 안 합침) 걸린 자식들을 부모로 바꾼다. 그래서 결과에 부모와 합쳐지지 않은 자식이 섞일 수 있다. 합쳐진 부모의 점수는 걸린 자식 점수의 평균이다. LlamaIndex 구현이 결과마다 [부모]/[자식]을 표시하는 이유다.
- **부모-자식 관계를 어디에 두는가.**
  - LangChain은 관계를 따로 표현하지 않는다. 자식 Document의 metadata에 부모 키(`doc_id`) 하나를 적어 두고, retriever가 그 키로 key-value 저장소를 조회한다. 저장소 두 개(벡터·key-value)와 키 한 개로 끝나는 조립식 구조다.
  - LlamaIndex는 관계 자체를 노드의 일급 속성(`PARENT`/`CHILD` relationships)으로 둔다. 분할기(HierarchicalNodeParser)가 관계를 만들고, 검색기(AutoMergingRetriever)가 그 관계를 따라 docstore에서 부모를 꺼낸다. 단계가 더 깊어지면(예: 2048→512→128) 합치기를 반복해 더 위로 올라간다.
- **한 객체가 하는 일의 범위.** `ParentDocumentRetriever`는 분할, 두 저장소 쓰기, 검색을 한 객체에 묶는다(`add_documents` 한 번). LlamaIndex는 파서, docstore, 인덱스, 검색기가 각각 따로 있고 사용자가 이어 붙인다. 부모를 docstore에 직접 넣지 않으면 합칠 때 부모를 찾지 못한다.
- **저장된 자식을 나열하는 방법.** LangChain `InMemoryVectorStore`에는 저장된 문서를 모두 나열하는 공개 메서드가 없다. 그래서 구현은 [분할] 출력에서만 `.store` dict(밑줄은 없지만 문서화되지 않은 속성)를 읽는다. 검색 경로는 공개 API만 쓴다. LlamaIndex는 분할 결과(노드 목록)를 사용자가 직접 들고 있으니 이런 문제가 없다.

### 학습 포인트 (코드 읽기로 확인한 것)
- **기반 검색 수가 다르다: LangChain k=3, LlamaIndex similarity_top_k=6.** 의도한 차이다.
  - 이 문서는 짧아서 부모가 몇 개뿐이다(800자 기준으로 1,756자).
  - 규칙 없이 부모로 올리는 LangChain에서 k를 6으로 늘리면, 자식 6개가 거의 모든 부모에 흩어진다. 그러면 결과가 문서 전체에 가까워져 "크게 반환"의 비교가 무의미해진다.
  - 비율로 합치는 LlamaIndex에서 k를 3으로 줄이면 반대가 된다. 자식이 여러 개인 부모를 합치려면 3개가 모두 한 부모에서 나와야 해서, 합치기가 거의 일어나지 않는다.
  - 두 방식이 각각 의미 있게 동작하는 기반 검색 수가 다르다는 것 자체가 두 설계의 차이를 보여 준다.
  - a(자식만 검색)는 두 구현 모두 k=3이라 같은 조건이다.
- **부모 경계와 `##` 절 경계는 맞지 않는다.**
  - 두 구현 모두 부모를 800자 단순 분할로 만든다. 그래서 절 6개가 부모 몇 개로 묶이고, 한 절이 두 부모에 걸치거나 절 제목과 본문이 다른 부모로 갈라질 수 있다.
  - 부모를 "의미 단위"로 만들고 싶으면 부모 분할기를 제목 기준 분할기로 바꿔야 한다(예: LangChain `MarkdownHeaderTextSplitter`, LlamaIndex `MarkdownNodeParser`). 크기가 아니라 구조로 부모를 정하는 방식이다.
- **자식 경계도 두 구현이 다르다.**
  - LangChain `RecursiveCharacterTextSplitter`는 `\n\n`(문단) → `\n` → 공백 순서로 자른다. 그래서 자식이 대체로 문단 하나이고, 다음 절 제목이 앞 자식의 끝에 붙기 쉽다.
  - LlamaIndex `SentenceSplitter`는 문단 구분 기본값이 `\n\n\n`이다. 이 문서의 빈 줄 하나(`\n\n`)는 문단 경계로 보지 않고, 문장(NLTK punkt)을 200자까지 채워 담는다.
  - 그래서 같은 200자라도 한 사실이 LangChain에서는 한 자식에 있고 LlamaIndex에서는 두 자식으로 나뉠 수 있다. 그 반대도 있다. a 결과가 두 구현에서 다르게 나오는 주된 원인이 된다. 실제 경계는 실행 미검증이다.
- **크기 단위를 맞췄다.** LlamaIndex `SentenceSplitter`의 `chunk_size`는 원래 토큰 수다. `tokenizer=list`(1글자 = 1토큰)를 주어 LangChain의 글자 수(`len`)와 단위를 맞췄다. `from_defaults(chunk_sizes=[800, 200])`는 `node_parser_ids`와 함께 쓸 수 없어서(ValueError), 크기를 정한 분할기를 `node_parser_map`으로 넘겼다.
- **컨텍스트 구분자.** 답변 컨텍스트를 LangChain은 `\n\n---\n\n`, LlamaIndex는 `\n\n`으로 잇는다. 답변 차이에 영향이 작지만 완전히 같은 조건은 아니다.

### 실행 결과 비교
실행 미검증이다. 실행하면 질문마다 다음을 보면 된다.
- a(자식 200자 조각)와 b(부모 또는 합친 덩어리)의 글자 수 차이
- LlamaIndex b에서 `Merging N nodes into parent node` 메시지가 나왔는지, 결과에 [자식]이 남았는지
- 질문 1(두 문단에 걸친 관리자 비밀번호 규칙)에서 a만으로 답에 필요한 사실이 모두 들어오는지, b가 이를 채우는지

## 더 공부할 것
- 04_sentence_window: 부모를 미리 정하지 않고, 걸린 문장 앞뒤 창을 넓혀 문맥을 붙이는 다른 방식의 "작게 검색, 크게 반환"
- 부모를 제목 구조(`##`) 기준으로 나눠 절 단위로 반환하기
- `simple_ratio_thresh`와 기반 `similarity_top_k`를 바꿔 가며 합치기가 언제 일어나는지 관찰하기. 3단계 계층(예: 1600/800/200)에서 반복 합치기 확인하기
- 실무: 부모 저장소를 메모리가 아닌 영구 저장소로 두어야 재시작 후에도 부모를 찾을 수 있다(LangChain `docstore`/`byte_store`, LlamaIndex `StorageContext.persist`)
- 실무: 부모가 크면 LLM 컨텍스트가 빨리 찬다. 반환 부모 수 × 부모 크기가 모델 컨텍스트 한도 안에 드는지 확인한다
