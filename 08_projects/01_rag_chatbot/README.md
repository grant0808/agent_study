# 01_rag_chatbot — 문서 기반 대화형 RAG 챗봇 (LangChain + Gradio)

> **실행 미검증**: 사용자 결정에 따라 이 프로젝트는 실행하지 않았다(Gradio 서버 기동, 인덱싱, Ollama 호출 모두 안 함). 확인은 py_compile, import, 설치본 소스(gradio 6.33, langchain_core) 읽기까지만 했다. 실행 결과와 수치는 없다.

## 기능
- 시작할 때 사내 문서 3개(MAIN_CORPUS: IT 보안 핸드북, 재택근무 규정, 온보딩 가이드)를 04_rag 공통 청크 규칙으로 나눠 `InMemoryVectorStore`(bge-m3 임베딩, 코사인 유사도)에 넣는다.
- **대화형 질문**: 대화 기록이 있으면 `CONDENSE_PROMPT`로 독립 질문을 한 번 만들고, 그 값 하나를 top 4 검색, `ANSWER_PROMPT`, 화면 표시에 함께 쓴다.
- **근거 표시**: 채팅 아래에 `근거: [id] (source) 본문 앞 80자` 줄을 보여 준다. 재작성된 독립 질문은 접힌 Accordion에 들어 있다.
- **파일 업로드**: .md/.txt/.pdf를 같은 인덱스에 추가한다. PDF는 페이지마다 청크를 만들고 id는 `{stem}-p{page}-{n:02d}` 형식이다(page는 1부터). 허용하지 않은 확장자나 10MB를 넘는 파일은 거부 메시지를 보여 준다. 이 검사는 UI가 아닌 `rag.add_file` 안에 있다(신뢰 경계).
- **같은 이름 재업로드**: 같은 파일 이름으로 다시 올리면 그 문서를 통째로 바꾼다. 같은 id는 덮어쓰고, 새 버전에 없는 옛 청크는 지운다.
- **대화 초기화**: 대화, 근거, 재작성 질문만 지운다. 올린 파일의 청크는 인덱스에 남는다.
- **오류 표시**: 업로드 오류는 결과 칸에 `거부: ...` 또는 `실패: ...`로 보여 준다. 질문 처리 오류(Ollama 미연결 등)는 `gr.Error` 팝업(`답변 실패: 예외명: 메시지`)으로 보여 준다.

## 구조
| 파일 | 역할 |
| --- | --- |
| `rag.py` | UI와 무관한 로직. `split_text`/`load_chunks`(청크), `get_store`(지연 인덱싱), `add_file(path) -> int`, `answer(question, history) -> dict(answer, standalone, sources)` |
| `app.py` | Gradio Blocks UI. 입력을 받아 `rag` 함수를 부르고 결과를 보여 주기만 한다. 대화 기록은 `gr.State`에 `{"role","content"}` 리스트로 보관한다 |

```mermaid
flowchart TD
    U[사용자 질문] --> H{대화 기록 있음?}
    H -- 예 --> C["condense_chain<br/>(CONDENSE_PROMPT | ChatOllama | StrOutputParser)"]
    H -- 아니오 --> S[standalone = 질문]
    C --> S
    S --> R["InMemoryVectorStore<br/>similarity_search_with_score k=4"]
    R --> A["answer_chain<br/>(ANSWER_PROMPT | ChatOllama | StrOutputParser)"]
    A --> UI[Chatbot 답변 / 근거 Textbox / 재작성 질문 Accordion]
    F[파일 업로드] --> V{확장자·10MB 검사}
    V -- 거부 --> M[거부 메시지]
    V -- 통과 --> L["load_chunks<br/>(.md/.txt 규칙 1~4, .pdf는 PyPDFLoader 페이지별)"]
    L --> ADD[add_documents 후 같은 source의 옛 청크 delete]
    ADD --> R
```

## 실행
루트에서 실행한다. MAIN_CORPUS 경로가 루트 기준 상대 경로이기 때문이다. Ollama에 `qwen3:8b`과 `bge-m3`가 있어야 한다.

```bash
PYTHONIOENCODING=utf-8 uv run python 08_projects/01_rag_chatbot/app.py
# → http://127.0.0.1:7860
```

Gradio는 기본으로 사용 통계를 보낸다. 끄려면 `GRADIO_ANALYTICS_ENABLED=False`를 앞에 붙인다.

```bash
GRADIO_ANALYTICS_ENABLED=False PYTHONIOENCODING=utf-8 uv run python 08_projects/01_rag_chatbot/app.py
```

환경 변수 `LLM_MODEL`, `EMBED_MODEL`, `OLLAMA_BASE_URL`로 모델과 서버 주소를 바꿀 수 있다.

## 재사용한 이전 주제
- `04_rag/01_vector_rag`: 공통 청크 규칙, `InMemoryVectorStore` 벡터 검색, `ANSWER_PROMPT`와 `[id] 본문` 문맥 형식.
- `04_rag/05_conversational_rag`: 대화 기록으로 독립 질문을 만드는 방식, 재작성 질문을 한 번만 만들어 검색과 표시에 같이 쓰는 수정 방식. 다만 여기서는 `create_history_aware_retriever` 대신 LCEL 체인(`prompt | llm | StrOutputParser()`) 두 개를 직접 부른다. 재작성 결과를 체인 밖에서 그대로 꺼내 쓰기 위해서다.
- 다른 주제의 main.py는 import하지 않고 코드 패턴만 가져왔다.

## 한계
- **동시성**: 인덱스는 프로세스 전체에 하나(모듈 전역 `_store`)이고 잠금이 없다. Gradio 기본 `default_concurrency_limit=1`이라 질문끼리, 업로드끼리는 차례로 처리된다. 하지만 질문과 업로드는 동시에 돌 수 있다. 또 한 브라우저 세션이 올린 파일이 모든 사용자의 검색에 섞인다. 대화 기록(`gr.State`)만 세션별로 따로 있다.
- **id 겹침**: stem이 같고 확장자만 다른 파일(`a.md`와 `a.txt`)은 id가 같다(`a-00`…). 나중 파일이 앞 파일의 청크를 덮어쓰고, 앞 파일의 나머지 청크는 source가 달라 지워지지 않으므로 두 파일 내용이 섞일 수 있다. 업로드 파일 이름이 MAIN_CORPUS 파일과 같으면 그 기본 문서가 교체된다.
- **내부 dict 의존**: 옛 청크를 찾으려고 `InMemoryVectorStore.store`(공개 API가 아닌 내부 dict)를 직접 읽는다. langchain_core 버전이 바뀌면 깨질 수 있다.
- **휘발성**: 인덱스는 메모리에만 있어서 서버를 다시 띄우면 올린 파일이 사라진다.
- **PDF**: 텍스트 레이어가 없는 스캔 PDF는 청크가 0개가 된다(OCR 없음). 페이지마다 청크 규칙을 따로 적용하므로 section은 페이지마다 처음부터 다시 잡힌다.
- **근거 표시**: 근거 칸에는 가장 최근 답변의 근거만 남는다. 예전 답변의 근거는 다시 볼 수 없다.

## 확장 아이디어
- 인덱스를 Chroma 같은 파일 기반 저장소로 바꿔 재시작해도 남게 한다(03_database 참고). 세션별 인덱스나 사용자별 metadata 필터로 업로드 문서를 분리한다.
- id에 확장자를 넣거나 source 기준으로 문서를 관리해 id 겹침을 없앤다.
- 04_rag/02(하이브리드 검색)나 04_rag/03(재순위화)을 검색 단계에 붙인다.
- 05_evaluation(RAGAS)으로 업로드 문서에 대한 답변 품질을 측정한다.
- `answer_chain.stream`으로 답변을 스트리밍해 Chatbot에 조금씩 보여 준다.
