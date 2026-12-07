# Sentence Window 검색

> **실행 미검증**: 사용자 결정으로 main.py를 실행하지 않았다(Ollama 미호출). 아래 내용은 코드 읽기, py_compile·import, 임베딩 없는 문장 분리 대조를 근거로 한다. 검색 점수와 답변 예시는 싣지 않는다.

## 개념
청크가 크면 임베딩에 여러 주제가 섞여 검색이 흐려지고, 작으면 LLM이 답에 필요한 앞뒤 맥락을 못 받는다. Sentence Window는 이 두 단위를 나눈다.
- **검색 단위는 문장 하나**: 문장만 임베딩하므로 질문과 딱 맞는 문장이 정확히 잡힌다.
- **답변 컨텍스트는 window**: 찾은 문장의 앞뒤 `window_size`개 문장을 붙여 LLM에 준다.
- window는 분할할 때 메타데이터로 미리 만들어 두고, 임베딩에서는 뺀다. 검색이 끝난 뒤 본문을 window로 바꿔 끼운다.

이 예제의 핸드북에서 "로그인에 5번 연속 실패하면 계정이 30분 동안 잠긴다."가 검색되지만, 해제 방법인 "IT지원팀(내선 2040)"은 다음 문장에 있다. window가 있어야 답이 완성된다. 문단 경계가 흐린 문서나 답이 인접 문장에 걸치는 FAQ·규정 문서에 잘 맞는다.

```mermaid
flowchart LR
    A[문서] --> B[문장 분리]
    B --> C["문장 + metadata.window<br/>(앞 2 + 문장 + 뒤 2)"]
    C -->|문장만 임베딩| D[(벡터 저장소)]
    Q[질문] --> D
    D -->|top_k=2 문장| E[본문을 window로 교체]
    E --> F[LLM 답변]
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 02_chunking/04_sentence_window/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 02_chunking/04_sentence_window/llamaindex/main.py
```
Ollama에 `qwen3:8b`(LLM)와 `bge-m3`(임베딩)가 있어야 한다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 문장 분리 | `split_sentences` (직접 작성) | `split_sentences` (같은 함수)를 `sentence_splitter`로 주입 |
| 문장 + window 만들기 | `build_sentence_documents` (직접 작성, `Document.metadata["window"]`) | `SentenceWindowNodeParser.from_defaults(window_size=2, window_metadata_key="window", original_text_metadata_key="original_text")` |
| window를 임베딩에서 빼기 | 설정 불필요 (`page_content`만 임베딩) | 파서가 `excluded_embed_metadata_keys`·`excluded_llm_metadata_keys`에 자동 등록 |
| 저장·검색 | `InMemoryVectorStore.from_documents` → `similarity_search_with_score(k=2)` | `VectorStoreIndex(nodes)` → `as_retriever(similarity_top_k=2)` |
| window로 바꿔 끼우기 | `replace_with_window` (직접 작성, 새 `Document` 생성) | `MetadataReplacementPostProcessor(target_metadata_key="window")` |
| 답변 | `ChatPromptTemplate | ChatOllama | StrOutputParser` (LCEL), 2단계 검색 결과 재사용 | `as_query_engine(node_postprocessors=[replacer], text_qa_template=...)`, 엔진이 다시 검색 |
| 문장만 답변(비교용) | 같은 체인에 원래 문장 컨텍스트 | postprocessor 없는 query engine |

### 설계 차이
- **LlamaIndex는 "노드 + 후처리 파이프라인"으로 표현한다.** window는 Node 메타데이터이고, 메타데이터를 임베딩·LLM 입력에 넣을지는 Node가 가진 `excluded_*_metadata_keys`가 정한다. 검색 후 변환은 node postprocessor라는 정해진 자리에 끼운다. 그래서 Sentence Window가 파서 하나 + postprocessor 하나로 끝난다.
- **LangChain은 "Document + 내 함수"로 표현한다.** Document는 `page_content`(임베딩·LLM에 쓰이는 본문)와 `metadata`(어디에도 자동으로 섞이지 않음)로 단순하게 나뉜다. 이 단순함 덕에 window를 metadata에 넣기만 하면 임베딩에서 저절로 빠지지만, 분할과 교체는 직접 짜야 한다. 검색 결과를 받아 리스트를 바꾸는 평범한 함수라 동작이 그대로 보인다.
- **교체 방식**: LlamaIndex postprocessor는 검색 결과 노드의 본문을 제자리에서 바꾼다(원래 문장은 `metadata["original_text"]`에 남는다). 검색마다 docstore에서 노드 복사본을 꺼내므로 저장된 노드는 바뀌지 않는다. LangChain 구현은 새 Document를 만들어 원본을 건드리지 않는다.
- **답변 단계**: LangChain은 이미 받은 검색 결과로 컨텍스트를 만들고, LlamaIndex는 query engine이 검색→후처리→합성을 한 번에 다시 돈다. 같은 인덱스·같은 top_k라 받는 문장은 같고, 두 엔진의 차이는 postprocessor 유무뿐이다. 질문 임베딩 호출이 더 생기는 비용 차이만 있다.
- **프롬프트 모양**: LangChain은 system(지시+컨텍스트)과 human(질문) 두 메시지, LlamaIndex는 `text_qa_template` 하나다. 지시 문구는 거의 같지만 답변 문장이 조금 다를 수 있다.

### 실행 결과 비교
실행 미검증이라 결과를 싣지 않는다. 실행 없이 확인한 사실은 다음과 같다.
- 두 구현의 문장 분리 결과는 44개로 같고, 44개 문장과 window 텍스트가 모두 일치한다.
- 제목 줄(`#`, `##`)도 한 문장으로 들어가므로 window가 절 경계를 넘어 다음 절 제목이나 이전 절 문장을 포함할 수 있다. 두 구현 모두 같다.

실행할 때 볼 것:
- 질문 1에서 window 답변에는 "내선 2040"이 들어가고 문장만 답변에는 빠지는가.
- 두 구현의 top-2 문장(질문 2는 SMS 문장, 질문 3은 "내선 9119" 문장 예상)이 같은가.

## 더 공부할 것
- `03_parent_child`와 비교: 둘 다 "작게 검색, 크게 답변"이지만, parent-child는 고정 부모 청크를, sentence window는 문장마다 움직이는 window를 준다.
- window가 절 경계를 넘지 않게 하려면 절(`##`)마다 Document를 나눠 파싱한다.
- top_k 문장들의 window가 겹치면 같은 문장이 컨텍스트에 두 번 들어간다. 실무에서는 겹치는 window를 합치거나 중복을 제거한다.
- 한국어 문장 분리는 `.?!` 정규식만으로는 약어·숫자("1.")에서 틀릴 수 있다. 문서 형식에 맞춘 분리 규칙이 검색 품질을 좌우한다.
