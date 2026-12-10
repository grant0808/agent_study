# LlamaIndex API 메모 (0.12+ 기준)

설치 버전 확인: `uv pip show llama-index-core`. 공식 문서: https://docs.llamaindex.ai

## 쓰지 않는 옛 API
`ServiceContext`, `GPTVectorStoreIndex`, `OpenAIAgent`, `llama_index.core.agent.ReActAgent`의 옛 `chat()` 방식, `from llama_index import ...`(0.10 이전 경로).

## 모델
```python
from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
Settings.llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, request_timeout=120.0)
Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
```
구조화 출력: `llm.as_structured_llm(PydanticModel)` 또는 `llm.structured_predict(...)`.

## 주의
- LLM이 필요 없는 주제는 `Settings.llm = None`으로 둔다. 기본값이 OpenAI라 키 오류가 난다.
- LlamaIndex는 metadata를 본문 앞에 붙여 임베딩·재순위화한다. 점수에 섞이면 안 되는 키(줄 번호, id 등)는 `Document(..., excluded_embed_metadata_keys=[...], excluded_llm_metadata_keys=[...])`로 뺀다. 빼지 않으면 같은 모델이라도 LangChain과 점수가 달라진다.
- 로컬 임베딩은 `llama_index.embeddings.huggingface.HuggingFaceEmbedding`, 재순위화는 `llama_index.core.postprocessor.SentenceTransformerRerank`.

## 주제별 시작점
| 주제 | 시작점 |
| --- | --- |
| 로더 | `SimpleDirectoryReader`, PDF 레이아웃은 `llama-index-readers-file`(PyMuPDF) 또는 docling 리더 |
| 청킹 | `llama_index.core.node_parser`: `SentenceSplitter`, `SemanticSplitterNodeParser`, `HierarchicalNodeParser`, `SentenceWindowNodeParser` |
| 인덱스·검색 | `VectorStoreIndex.from_documents()` → `.as_retriever()` / `.as_query_engine()` |
| 벡터 DB | `StorageContext.from_defaults(vector_store=...)`에 연결. 패키지: `llama-index-vector-stores-{chroma,faiss,lancedb,qdrant,milvus,weaviate,postgres}` |
| 부모·자식 | `HierarchicalNodeParser` + `AutoMergingRetriever` |
| 하이브리드 | `llama-index-retrievers-bm25`의 `BM25Retriever` + `QueryFusionRetriever` |
| 재순위화 | `SentenceTransformerRerank` (postprocessor) |
| 질의 변환 | `HyDEQueryTransform`, `QueryFusionRetriever(num_queries=...)` |
| 대화형 RAG | `index.as_chat_engine(chat_mode="condense_plus_context")` |
| 에이전트 | `from llama_index.core.agent.workflow import FunctionAgent, ReActAgent, AgentWorkflow` (비동기 `await agent.run(...)`) |
| 커스텀 흐름 (Self-RAG, CRAG, Adaptive) | `llama_index.core.workflow`: `Workflow`, `@step`, `Event`, `StartEvent`, `StopEvent` |
| 메모리·HITL | `Context` 상태, `llama_index.core.memory.Memory`, HITL은 `InputRequiredEvent`/`HumanResponseEvent` |
| GraphRAG | `PropertyGraphIndex` (기본 저장소는 메모리 `SimplePropertyGraphStore`) |
| 그래프 DB | `llama-index-graph-stores-neo4j`의 `Neo4jPropertyGraphStore`, 그 밖에 `llama-index-graph-stores-{falkordb,memgraph}` |
| MCP 클라이언트 | `llama-index-tools-mcp`의 `BasicMCPClient` + `McpToolSpec(...).to_tool_list_async()` |
| 추적 | Arize Phoenix: `phoenix.otel.register` + `openinference.instrumentation.llama_index.LlamaIndexInstrumentor` (05_evaluation/04_tracing) |
