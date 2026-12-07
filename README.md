# AI Agent · RAG · MCP 학습 저장소

같은 과제를 **LangChain**과 **LlamaIndex**로 각각 구현해 비교하며 공부한다.
LLM과 임베딩은 모두 로컬 **Ollama**를 쓴다.

## 폴더 규칙

```
{파트}/{주제}/
├── langchain/     # LangChain 구현
├── llamaindex/    # LlamaIndex 구현
├── shared/        # (선택) 라이브러리와 무관한 코드: MCP 서버, 평가 데이터 등
└── README.md      # 개념 정리 + 두 구현 비교 노트
```

공용 예제 문서는 `data/`에 둔다. 모든 스크립트는 저장소 루트에서 실행한다.

## 준비

```powershell
winget install Ollama.Ollama
```

```powershell
ollama pull qwen3:8b
```

```powershell
ollama pull bge-m3
```

```powershell
uv sync
```

```powershell
uv run python 04_rag/01_vector_rag/langchain/main.py
```

모델을 바꾸려면 `.env.example`을 `.env`로 복사해 수정한다.

## 학습 로드맵

완료한 주제는 체크한다.

### 00_basics — 기초
- [ ] 01_llm_and_prompt — 챗 모델 호출, 프롬프트 템플릿, 스트리밍
- [ ] 02_structured_output — Pydantic으로 구조화된 출력 받기
- [ ] 03_embeddings_vectorstore — 임베딩, 유사도, 벡터 저장소 기본
- [x] 04_bi_vs_cross_encoder — Bi-encoder(질문·문서 따로 임베딩해 빠른 검색)와 Cross-encoder(질문·문서 쌍을 함께 넣어 정밀 점수화)의 원리, 정확도·속도 비교, "Bi-encoder로 후보 검색 → Cross-encoder로 재순위화" 2단계 구조

### 01_parsing — 문서 파싱
- [ ] 01_loaders — txt/md/html/pdf 로더
- [ ] 02_pdf_layout_tables — 레이아웃·표를 살리는 PDF 파싱 (pymupdf4llm, docling)
- [ ] 03_metadata_extraction — 메타데이터 추출과 필터링

### 02_chunking — 청킹
- [ ] 01_fixed_and_recursive — 고정 길이·재귀 분할, overlap
- [ ] 02_semantic — 의미 단위 분할
- [ ] 03_parent_child — 부모·자식 청크 (Parent Document / Auto-merging)
- [ ] 04_sentence_window — 문장 윈도우 검색

### 03_database — 벡터 DB · 그래프 DB
- [ ] 01_index_algorithms — Flat, IVF, HNSW, PQ 원리와 속도·정확도(recall) 트레이드오프 (FAISS로 실험)
- [ ] 02_embedded_db — 설치 없이 파일로 쓰는 DB: Chroma, FAISS, LanceDB
- [ ] 03_qdrant — 필터링·payload 인덱스, 로컬 모드 → Docker 서버 모드
- [ ] 04_milvus — Milvus Lite → Docker 서버, 컬렉션·파티션 구조
- [ ] 05_weaviate — 스키마 기반 DB, 내장 하이브리드 검색
- [ ] 06_pgvector — PostgreSQL 확장으로 SQL과 벡터 검색 함께 쓰기
- [ ] 07_filter_and_hybrid — 메타데이터 필터, DB 내장 sparse/BM25 하이브리드 비교
- [ ] 08_vector_db_benchmark — 같은 데이터로 인덱싱 시간·검색 지연·recall 비교
- [ ] 09_graph_db_basics — 그래프 데이터 모델(노드·관계·속성)과 Cypher 기초, Neo4j(Docker)
- [ ] 10_neo4j_vector_graph — 문서에서 추출한 지식 그래프를 Neo4j에 저장하고, 내장 벡터 인덱스 검색과 그래프 탐색을 함께 쓰기
- [ ] 11_graph_store_options — 메모리 그래프 저장소(LlamaIndex SimplePropertyGraphStore, NetworkX) vs FalkorDB vs Memgraph

### 04_rag — RAG 패턴
- [ ] 01_vector_rag — 기본 벡터 검색 RAG
- [ ] 02_hybrid_search — BM25 + 벡터, RRF 결합
- [ ] 03_reranking — 크로스 인코더 재순위화
- [ ] 04_query_transformation — Multi-query, HyDE, 질의 분해
- [ ] 05_conversational_rag — 대화 기록을 반영한 RAG
- [ ] 06_react_rag — ReAct(생각→행동→관찰) 루프로 검색
- [ ] 07_self_rag — 검색 필요성·답변 근거를 스스로 평가
- [ ] 08_crag — Corrective RAG: 검색 결과 평가 후 보정
- [ ] 09_adaptive_rag — 질문 난이도에 따라 전략 라우팅
- [ ] 10_agentic_rag — 에이전트가 검색 도구를 골라 쓰는 RAG
- [ ] 11_graph_rag — 지식 그래프 기반 RAG (03_database/09~11의 그래프 DB 사용)

### 05_evaluation — 평가·관측
- [ ] 01_retrieval_metrics — Hit rate, Recall@k, MRR, nDCG: 벤치마크 점수를 읽기 위한 기초
- [ ] 02_ragas_basic — Faithfulness, Answer Relevancy, Context Precision/Recall
- [ ] 03_synthetic_testset — RAGAS로 평가용 질문 세트 생성
- [ ] 04_tracing — Langfuse / Arize Phoenix로 실행 추적
- [ ] 05_benchmark_global — 공개 벤치마크(작은 부분 집합으로 실행)
  - 검색: BEIR(SciFact, FiQA 등), MS MARCO
  - RAG·멀티홉: HotpotQA, MultiHop-RAG, FRAMES
  - 에이전트·도구 호출: BFCL, τ-bench
- [ ] 06_benchmark_korean — 한국어 특화 벤치마크
  - 검색: Ko-StrategyQA, AutoRAG 한국어 검색셋, MIRACL(ko), MTEB 한국어 태스크
  - RAG·QA: Allganize RAG-Evaluation-Dataset-KO, KorQuAD
  - LLM 이해·추론: KMMLU, HAE-RAE Bench, KoBEST, LogicKor
  - 에이전트·도구 호출: FunctionChat-Bench(카카오)

### 06_agent — 에이전트
- [ ] 01_tool_calling — 도구 정의와 호출
- [ ] 02_react_agent — ReAct 에이전트
- [ ] 03_memory — 단기·장기 메모리
- [ ] 04_workflow_graph — LangGraph vs LlamaIndex Workflows
- [ ] 05_human_in_the_loop — 사람 승인 단계
- [ ] 06_plan_and_execute — 계획 후 실행
- [ ] 07_multi_agent — 감독자(supervisor)·핸드오프 멀티 에이전트

### 07_mcp — Model Context Protocol
- [ ] 01_mcp_server_basics — FastMCP로 tools/resources/prompts 서버 만들기
- [ ] 02_mcp_client — 두 라이브러리에서 MCP 도구 불러오기
- [ ] 03_rag_as_mcp — RAG 파이프라인을 MCP 서버로 노출
- [ ] 04_mcp_agent — 여러 MCP 서버를 쓰는 에이전트

### 08_projects — 종합 프로젝트
- [ ] 01_rag_chatbot — 문서 기반 대화형 챗봇 (Gradio UI)
- [ ] 02_research_agent — 검색·요약·보고서 작성 에이전트
- [ ] 03_mcp_assistant — MCP 서버들을 묶은 개인 비서 에이전트
