# 기본 벡터 RAG

## 개념
LLM은 학습하지 않은 사내 문서 내용을 모른다. RAG(Retrieval-Augmented Generation)는 질문과 가까운 문서 조각을 먼저 찾아 프롬프트에 넣고, LLM이 그 문맥만 보고 답하게 한다.

흐름은 적재 → 청크 → 임베딩 → 저장 → 검색 → 프롬프트 → 생성이다. 이 주제에서는 문서를 빈 줄 기준 문단으로 직접 나누고(두 구현이 글자 단위로 같은 청크를 만들도록), `bge-m3`로 본문만 임베딩해 인메모리 저장소에 넣는다. 질문마다 코사인 유사도 상위 3개를 찾아 `"[id] 본문"` 형식으로 이어 붙이고, "문맥만 근거로 답하라, 없으면 '문서에서 찾을 수 없습니다'"라는 프롬프트로 답을 만든다.

마지막 질문(주차장)은 문서에 없는 내용이다. 검색은 무언가를 항상 돌려주므로 관련 없는 청크 3개가 문맥에 들어간다. 이때 답을 지어내지 않게 막는 것은 검색이 아니라 프롬프트의 지시다.

```mermaid
flowchart LR
    F[말뭉치 3파일] --> C[문단 분할: 제목은 section, 20자 미만 버림]
    C --> E[bge-m3 임베딩: 본문만]
    E --> S[인메모리 벡터 저장소]
    Q[질문] --> R[코사인 top_k=3]
    S --> R
    R --> P["ANSWER_PROMPT: [id] 본문 + 질문"]
    P --> L[qwen3:8b] --> A[답변 + 근거 id]
```

## 실행
루트에서 실행한다. Ollama(`qwen3:8b`, `bge-m3`)가 켜져 있어야 한다.

```
PYTHONIOENCODING=utf-8 uv run python 04_rag/01_vector_rag/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 04_rag/01_vector_rag/llamaindex/main.py
```

출력: 1) 청크 개수와 앞 3개 미리보기 2) 저장 3) 질문마다 검색된 청크 id·코사인 점수·본문 앞 60자 4) 답변 5) 질문별 답변과 근거 id 요약.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 청크 단위 | `Document(page_content, metadata)` | `TextNode(id_, text, metadata, ...)` |
| 청크 분할 | 직접 쓴 `split_file` (라이브러리 분할기 없음) | 직접 쓴 `split_paragraphs` (같은 규칙) |
| 모델 설정 | `ChatOllama(reasoning=False)`, `OllamaEmbeddings`를 객체로 넘김 | `Settings.llm = Ollama(thinking=False, request_timeout=120.0)`, `Settings.embed_model = OllamaEmbedding` (전역) |
| 임베딩·저장 | `InMemoryVectorStore(embedding=...)` + `add_documents(ids=...)` | `VectorStoreIndex(nodes)` (기본 `SimpleVectorStore`) |
| 본문만 임베딩 | `page_content`만 임베딩되므로 따로 할 일 없음 | `excluded_embed_metadata_keys=["id","source","section"]` |
| 검색 + 점수 | `similarity_search_with_score`를 `@chain`으로 감싼 retriever (점수를 metadata에 붙임) | 엔진 안 retriever, 점수는 `response.source_nodes`의 `NodeWithScore.score` |
| context 조립 | 직접 쓴 `format_context`: `"[id] 본문"`을 `"\n\n"`로 연결 | 노드 템플릿 `metadata_template="[{value}]"`, `text_template="{metadata_str} {content}"` + `excluded_llm_metadata_keys=["source","section"]`, 연결은 compact 모드의 `PromptHelper.repack`(`"\n\n"`) |
| 프롬프트 | `PromptTemplate.from_template(ANSWER_PROMPT)` (`{context}`, `{question}`) | `PromptTemplate(ANSWER_PROMPT)` (`{context_str}`, `{query_str}`) → `text_qa_template` |
| 전체 묶음 | LCEL: `{"docs": retriever, "question": RunnablePassthrough()} \| RunnablePassthrough.assign(answer=... \| prompt \| llm \| StrOutputParser())` | `index.as_query_engine(similarity_top_k=3, text_qa_template=...)` → `query()` |

### 설계 차이
- **조립하는 쪽 vs 조립된 것을 설정하는 쪽.** LangChain은 retriever, prompt, llm, parser가 모두 `invoke()` 가능한 Runnable이고, RAG는 이것들을 파이프로 이은 결과다. 문맥 문자열을 어떻게 만들지는 코드에 그대로 보인다(`format_context`). LlamaIndex는 `QueryEngine`이 검색 → 문맥 조립 → 프롬프트 → LLM을 한 객체로 가지고 있고, 학습자는 그 안의 동작을 인자와 템플릿으로 바꾼다.
- **문맥 형식을 바꾸는 위치.** LangChain은 체인 중간의 함수 하나를 바꾸면 된다. LlamaIndex는 문맥을 ResponseSynthesizer가 만들기 때문에 형식을 바꾸려면 노드 쪽(`metadata_template`, `text_template`, `excluded_llm_metadata_keys`)을 건드린다. 이 주제에서는 그 방법으로 LLM에 들어가는 프롬프트를 LangChain과 글자 단위로 같게 맞췄다(id만 LLM 문맥에 남기는 것이 명세의 "모든 metadata 키 제외"와 다른 의도된 차이).
- **metadata의 기본 역할.** LangChain의 metadata는 기본적으로 임베딩·프롬프트에 들어가지 않는 부가 정보다. LlamaIndex는 기본으로 metadata를 `"key: value"` 줄로 본문 앞에 붙여 임베딩과 LLM 입력에 모두 넣는다. 그래서 LlamaIndex에서는 "무엇을 빼느냐"를 노드마다 지정한다.
- **점수의 위치.** LlamaIndex는 검색 결과가 처음부터 `NodeWithScore`라 점수가 따라온다. LangChain의 `as_retriever()`는 Document만 돌려주고 점수를 버리므로, 점수를 보려면 retriever를 직접 감싸야 한다.
- **모델 설정 범위.** LangChain은 모델 객체를 필요한 곳에 넘긴다. LlamaIndex는 `Settings`에 전역 기본 모델을 두고, 지정하지 않으면 OpenAI를 찾는다.
- **검색 결과 재사용.** LangChain 체인은 `docs`를 결과 딕셔너리에 남겨 근거 id를 꺼낸다. LlamaIndex는 `query()` 한 번의 응답 객체에 `source_nodes`가 들어 있어 검색을 두 번 하지 않는다.

### 실행 결과 비교
**실행 미검증**: 사용자 결정으로 두 main.py를 실행하지 않았다(Ollama 호출·모델 다운로드 없음). 검토는 py_compile, import, inspect, 코드 대조, 더미 노드로 라이브러리 템플릿 동작을 확인하는 데까지만 했다. 결과 수치는 없다.

코드로 확인한 동등성:
- 두 분할 함수는 경계 사례(제목 줄만 있는 문단, 제목 바로 다음 줄의 본문, 20자 미만, 파일별 순번)에서 같은 청크와 id를 만든다.
- `QUESTIONS`와 `ANSWER_PROMPT`(변수 이름 제외)가 글자 단위로 같다.
- 같은 청크 3개를 넣었을 때 LlamaIndex compact 모드가 만드는 최종 프롬프트가 LangChain 프롬프트와 같다(더미 노드로 확인).

실행하면 볼 것:
- 같은 임베딩 모델·같은 본문·같은 코사인 유사도이므로 검색 id와 점수는 같아야 한다. 다르면 LlamaIndex에서 metadata가 임베딩에 섞였는지부터 본다.
- 주차장 질문에 두 구현 모두 "문서에서 찾을 수 없습니다"라고 답하는지, 그때 검색 점수가 다른 질문보다 낮은지.
- LlamaIndex는 컨텍스트 길이를 Ollama 서버에서 읽는다. 문맥이 그보다 길면 compact 모드가 나눠서 refine 호출을 하므로 LangChain과 답이 달라질 수 있다.

## 더 공부할 것
- 02_hybrid_search: 키워드(BM25)와 벡터 검색을 섞어 고유명사·숫자 질문을 보완한다.
- 03_reranking: top_k를 넉넉히 뽑고 재순위 모델로 다시 고른다.
- 실무 주의: 문서에 없는 질문도 검색은 항상 top_k개를 돌려준다. 점수 임계값이나 프롬프트 지시가 없으면 관련 없는 문맥으로 답을 지어낸다.
- LlamaIndex를 쓸 때는 metadata가 임베딩·LLM 입력에 기본으로 들어간다는 점을 먼저 확인한다.
