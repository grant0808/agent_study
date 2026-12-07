## 하네스: AI Agent·RAG·MCP 학습 (LangChain vs LlamaIndex)

**목표:** 같은 학습 과제를 LangChain과 LlamaIndex로 각각 구현·검증하고 비교 노트로 정리한다.

**호출 조건:** 로드맵(`README.md`) 주제의 구현, 종합 프로젝트, 기존 주제의 수정·재실행을 요청받으면 `study-orchestrator` 스킬을 사용한다. 개념만 묻는 짧은 질문에는 직접 답해도 된다.

**변경 이력:**
| 날짜 | 변경 내용 | 대상 | 사유 |
| --- | --- | --- | --- |
| 2026-12-07 | Harness v2로 처음 구성 | 전체 | - |
| 2026-12-07 | 03_vector_db 파트 추가(이후 파트 번호 +1), 05_evaluation에 검색 지표·global/korean 벤치마크 추가. 벡터 DB·벤치마크 작성 규칙과 실행 환경 확인 조건 추가 | README 로드맵, study-orchestrator, study-code-conventions, .gitignore | 사용자 요청: 벡터 DB 종류와 한국어 분리 벤치마크 학습 |
| 2026-12-07 | 03_vector_db → 03_database로 이름 변경, 그래프 DB 주제(Neo4j, 메모리 그래프·FalkorDB·Memgraph) 추가. 그래프 DB 작성 규칙과 Neo4j 접속 환경 변수 추가 | README 로드맵, study-orchestrator, study-code-conventions, .env.example | 사용자 요청: GraphRAG에 필요한 DB 학습 |
