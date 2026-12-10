# LangChain API 메모 (v1 기준)

설치 버전 확인: `uv pip show langchain langchain-core langgraph`. 공식 문서: https://docs.langchain.com

## 쓰지 않는 옛 API
`LLMChain`, `RetrievalQA`, `ConversationalRetrievalChain`, `initialize_agent`, `AgentExecutor`, `langchain.llms.*`. 예제나 블로그에 자주 나오지만 v1에서 제거·이동됐다.

## 모델
```python
from langchain_ollama import ChatOllama, OllamaEmbeddings
llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
```
구조화 출력: `llm.with_structured_output(PydanticModel)`.

## 주제별 시작점
| 주제 | 시작점 |
| --- | --- |
| 체인 구성 | LCEL: `prompt \| llm \| StrOutputParser()` (`langchain_core`) |
| 로더 | `langchain_community.document_loaders` (`TextLoader`, `PyPDFLoader`, `PyMuPDFLoader` 등) |
| 청킹 | `langchain_text_splitters` (`RecursiveCharacterTextSplitter`), 의미 분할은 `langchain_experimental.text_splitter.SemanticChunker` |
| 벡터 저장소 | `langchain_core.vectorstores.InMemoryVectorStore`. DB 통합: `langchain-chroma`, `langchain-qdrant`, `langchain-milvus`, `langchain-weaviate`, `langchain-postgres`(PGVector), FAISS·LanceDB는 `langchain_community.vectorstores` |
| 하이브리드 | `langchain_community.retrievers.BM25Retriever` + `EnsembleRetriever` |
| 재순위화 | `langchain_classic.retrievers.ContextualCompressionRetriever` + `langchain_classic.retrievers.document_compressors.CrossEncoderReranker` + `langchain_community.cross_encoders.HuggingFaceCrossEncoder` (community 지원 종료 경고는 대체 경로가 없어 감수). 리랭커는 점수를 돌려주지 않으므로 점수가 필요하면 `HuggingFaceCrossEncoder.score()` 직접 호출 |
| 로컬 임베딩 | `langchain_huggingface.HuggingFaceEmbeddings` |
| 에이전트 | `from langchain.agents import create_agent` (내부적으로 LangGraph) |
| 커스텀 흐름 (Self-RAG, CRAG, Adaptive) | `langgraph.graph.StateGraph` — 노드·조건부 엣지로 분기 표현 |
| 메모리·HITL | LangGraph checkpointer (`InMemorySaver`), `interrupt()` |
| 멀티 에이전트 | `langgraph-supervisor` 또는 StateGraph로 직접 구성 |
| 그래프 DB | `langchain-neo4j`: `Neo4jGraph`, `Neo4jVector`, `GraphCypherQAChain`. FalkorDB·Memgraph는 `langchain_community.graphs` |
| GraphRAG | `LLMGraphTransformer` (`langchain_experimental.graph_transformers`) |
| MCP 클라이언트 | `langchain-mcp-adapters`의 `MultiServerMCPClient` → `await client.get_tools()` |
| 추적 | Arize Phoenix: `phoenix.otel.register` + `openinference.instrumentation.langchain.LangChainInstrumentor` (05_evaluation/04_tracing). Langfuse `CallbackHandler`도 가능 |
