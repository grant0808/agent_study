# RAG를 MCP 서버로 감싸기

> 실행 미검증: 사용자 결정으로 서버 기동, MCP 접속, Ollama 호출을 하지 않았다. 문법 검사, import(소켓을 막은 상태), FastMCP 등록 내용 확인(inspect), 설치된 `mcp` 1.30.0·langchain_core·llama-index-llms-ollama 소스 확인만 했다. 아래 동작 설명은 소스를 읽고 정리한 것이다.

## 개념
04_rag에서 만든 RAG 파이프라인은 그 파이썬 프로그램 안에서만 쓸 수 있다. 이 파이프라인을 MCP 서버의 도구로 내놓으면, 어떤 MCP 클라이언트(다른 라이브러리의 에이전트, IDE, 데스크톱 앱)든 같은 검색·답변 기능을 부를 수 있다. 클라이언트는 서버가 LangChain으로 만들어졌는지 LlamaIndex로 만들어졌는지 모른다. 도구 이름·설명·inputSchema만 본다.

이 주제에서는 라이브러리마다 서버 하나(`server.py`)와 클라이언트 하나(`main.py`)를 둔다. 두 서버는 같은 도구 두 개를 내놓는다.

| 도구 | 인자 | 하는 일 | 반환 |
| --- | --- | --- | --- |
| `search_docs` | `query: str`, `top_k: int = 3` (1~10으로 자름) | 벡터 검색 | 청크마다 `[{id}] (score={코사인:.4f}) {본문}`, 빈 줄로 구분 |
| `ask_docs` | `question: str` | top 3 검색 → ANSWER_PROMPT로 LLM 1회 호출 | `{답}\n\n근거: {id1}, {id2}, {id3}` |

두 서버의 도구 이름·설명·inputSchema는 글자 하나까지 같다(inspect로 dict를 비교해 확인했다). 07_mcp/04와 08_projects/03이 이 이름에 의존하므로 바꾸지 않는다.

서버를 만들 때 정할 것이 두 가지 있다.
- **인덱스를 언제 만드나.** 도구를 호출할 때마다 만들면 호출마다 말뭉치 전체를 다시 임베딩한다. 모듈 전역에서 만들면 import만 해도(다른 주제의 검사, inspect) Ollama가 불린다. 그래서 두 서버 모두 FastMCP의 `lifespan`에서 한 번 만든다. 설치본 저수준 `Server.run`은 lifespan에 먼저 들어간 뒤 세션을 처리한다. 그래서 클라이언트가 받는 initialize 응답은 인덱스 구축이 끝난 뒤에 온다. lifespan이 yield한 값은 도구 안에서 `ctx.request_context.lifespan_context`로 꺼낸다.
- **stdout을 쓰면 안 된다.** stdio 전송에서는 stdout이 JSON-RPC 통로다. print가 섞이면 클라이언트가 메시지를 해석하지 못한다. 로그는 모두 stderr로 보낸다.

```mermaid
sequenceDiagram
    participant C as main.py (ClientSession)
    participant S as server.py (FastMCP, 자식 프로세스)
    participant O as Ollama
    C->>S: 프로세스 기동(sys.executable)
    S->>O: lifespan: 청크 임베딩(bge-m3), 인덱스 1회 구축
    C->>S: initialize
    S-->>C: serverInfo (여기까지가 "서버 시작 시간")
    C->>S: tools/list
    C->>S: tools/call search_docs(query, top_k=3)
    S->>O: 질문 임베딩
    S-->>C: [id] (score=...) 본문 ...
    C->>S: tools/call ask_docs(question)
    S->>O: 질문 임베딩 + qwen3:8b 1회
    S-->>C: 답 + 근거 id
```

## 실행
```bash
PYTHONIOENCODING=utf-8 uv run python 07_mcp/03_rag_as_mcp/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 07_mcp/03_rag_as_mcp/llamaindex/main.py
```
- Ollama가 떠 있고 `qwen3:8b`, `bge-m3`가 받아져 있어야 한다. PowerShell에서는 먼저 `$env:PYTHONIOENCODING="utf-8"`을 실행한다.
- `main.py`가 같은 폴더의 `server.py`를 `sys.executable`로 직접 띄운다. 서버를 따로 켤 필요는 없다. 서버의 stderr 로그는 같은 터미널에 섞여 나온다.
- 출력 순서: 서버 이름과 시작 시간(연결부터 initialize 완료까지, 인덱스 구축 포함) → list_tools 요약(`이름(인자: 타입 = 기본값): 설명`) → 질문 2개마다 `search_docs(top_k=3)`, `ask_docs` 결과와 호출별 시간·isError.
- 서버만 띄우는 명령은 `uv run python 07_mcp/03_rag_as_mcp/{langchain|llamaindex}/server.py`이다. stdio로 입력을 기다리며 화면에는 아무것도 나오지 않는다. MCP Inspector로 보려면 `uv run mcp dev 07_mcp/03_rag_as_mcp/langchain/server.py`를 쓴다(Node.js의 npx 필요, 01_mcp_server_basics 참고).

## 두 라이브러리 비교
두 `main.py`는 docstring만 다르고 본문은 같다. mcp SDK(`stdio_client`, `ClientSession`)만 쓰고 LangChain이나 LlamaIndex를 import하지 않는다. 그래서 비교 대상은 서버뿐이다.

| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| MCP 서버 | `FastMCP("langchain-rag", lifespan=lifespan)` | `FastMCP("llamaindex-rag", lifespan=lifespan)` |
| 청크 | 공통 `eval_common.split_into_chunks` → `Document(page_content, metadata)` | 공통 `eval_common.split_into_chunks` → `TextNode(id_, text, metadata, excluded_embed_metadata_keys=전부)` |
| 임베딩·저장소 | `OllamaEmbeddings` + `InMemoryVectorStore.add_documents(ids=...)` | `OllamaEmbedding` + `VectorStoreIndex(nodes, embed_model=...)`(내부 `SimpleVectorStore`) |
| lifespan이 넘기는 상태 | dict `{"store", "chain", "n_chunks"}` | `@dataclass RagState(index, llm)` |
| 검색 | `store.similarity_search_with_score(query, k)` → `(Document, 점수)` | `index.as_retriever(similarity_top_k=k).aretrieve(query)` → `NodeWithScore` |
| 점수 | 코사인 유사도(`_cosine_similarity`) | 코사인 유사도(SimpleVectorStore 기본) |
| 답변 | `ChatPromptTemplate.from_template(ANSWER_PROMPT) \| ChatOllama(reasoning=False) \| StrOutputParser()`, `.invoke(...).strip()` | `Ollama(thinking=False).acomplete(ANSWER_PROMPT.format(...))`, `.text.strip()` |
| 도구 함수 | 동기 `def` | `async def` |
| Context 주입 | `ctx: Context`(기본값 없음) | `ctx: Context = None` |

### 설계 차이
- **답변 단계의 추상화.** LangChain은 프롬프트, 모델, 파서를 `|`로 이은 Runnable 체인을 lifespan에서 한 번 만들어 두고 도구에서 `invoke`한다. LlamaIndex는 `as_query_engine`의 기본 프롬프트 대신 명세 프롬프트를 쓰려고 쿼리 엔진을 거치지 않는다. 문자열을 직접 채워 LLM을 부른다. 겉모습은 달라도 모델이 받는 것은 같다. 두 쪽 모두 user 메시지 하나를 chat API로 보낸다(LlamaIndex `acomplete`도 내부에서 `achat`으로 바뀐다). 검색도 같은 벡터 top 3이다.
- **청크 단위.** LangChain의 `Document`는 본문과 metadata만 가진다. 그래서 id는 저장소의 `ids=`와 metadata 양쪽에 둔다. LlamaIndex의 `TextNode`는 `id_`를 스스로 가지므로 `node.node_id`를 근거 id로 그대로 쓴다. 대신 LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다. 그래서 모든 키를 `excluded_embed_metadata_keys`로 빼야 LangChain과 같은 "본문만 임베딩"이 된다.
- **동기와 비동기.** FastMCP는 async 도구는 `await`하고 동기 도구는 이벤트 루프에서 바로 호출한다. LangChain 서버의 도구는 동기라서 검색과 LLM 호출이 도는 동안 루프가 멈춘다. 클라이언트가 하나이고 요청을 차례로 보내는 이 예제에서는 결과가 같다. 여러 클라이언트를 받는 서버라면 LangChain 쪽도 `ainvoke`·`asimilarity_search_with_score`를 쓰는 async 도구로 바꾸는 것이 맞다. LlamaIndex 쪽은 처음부터 `aretrieve`·`acomplete`를 쓴다.
- **로그.** LangChain 서버는 도구 호출마다 stderr에 한 줄(요청 top_k와 실제로 쓴 값, 근거 id)을 남긴다. LlamaIndex 서버는 인덱스 구축 완료만 남긴다. 둘 다 stdout에는 아무것도 쓰지 않는다.

### 실행 결과 비교
실행 미검증. 위 "실행" 명령으로 두 클라이언트를 돌려 다음을 비교해 보면 좋다.
- 서버 시작 시간(인덱스 구축 포함)과 이후 도구 호출 시간의 차이. 인덱스를 시작할 때 한 번만 만드는 효과가 여기서 보인다.
- 같은 질문에서 두 서버의 `search_docs` 청크 id와 순서, 점수. 같은 청크·같은 임베딩 모델·같은 코사인이므로 거의 같아야 한다. 다르면 임베딩 입력(metadata 포함 여부)부터 의심한다.
- `ask_docs`의 근거 id가 `search_docs(top_k=3)` 결과와 같은지.

## 더 공부할 것
- 07_mcp/04: LangChain `langchain-mcp-adapters`, LlamaIndex `llama-index-tools-mcp`로 이 서버들을 에이전트 도구로 붙인다. 라이브러리를 엇갈려 붙여 봐도(LangChain 에이전트 + LlamaIndex 서버) 동작해야 한다는 것이 이 주제의 요점이다.
- 도구 설명이 곧 모델이 도구를 고르는 근거다. 설명과 인자 이름을 바꾸면 이 서버를 쓰는 모든 클라이언트의 동작이 바뀔 수 있다.
- 실무에서는 인덱스를 서버 시작 시 임베딩하지 않고 영속 벡터 DB(03_database)에서 불러온다. 그러면 시작 시간이 짧아진다.
- `top_k` 자르기처럼, MCP 도구 인자는 외부 입력이므로 서버에서 검증한다.
