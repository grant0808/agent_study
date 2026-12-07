---
name: study-orchestrator
description: "AI Agent·RAG·MCP 학습 저장소에서 한 주제를 LangChain과 LlamaIndex로 각각 구현하고 검증해 비교 노트까지 만드는 작업 흐름. '04_rag의 self_rag 공부하자', 'CRAG 구현해줘', '청킹 비교 코드 만들어줘', 'MCP 클라이언트 예제', 'ragas 평가 해보자', 'Qdrant랑 Milvus 비교', 'Neo4j로 그래프 DB 해보자', 'HNSW 실험', '한국어 벤치마크로 평가', 'BEIR로 검색 성능 재보자', '다음 주제 진행', 'RAG 챗봇 프로젝트 만들어줘'처럼 로드맵 주제나 종합 프로젝트를 요청하면 사용한다. '{주제} 다시 실행', 'LlamaIndex 쪽만 수정', '비교 노트 보완', '이전 결과를 바탕으로 개선', '로드맵에 주제 추가' 같은 후속 요청에도 사용한다. 개념만 묻는 짧은 질문에는 쓰지 않고 직접 답한다."
---

# 학습 오케스트레이터

## 실행 모드: 서브에이전트 위임

두 라이브러리 구현은 서로 대화할 필요 없이 같은 명세로 독립 작업하고, 검토자는 결과만 받으면 된다. 그래서 `Agent` 도구로 단발 호출한다(`name` 없음).

| 에이전트 | `subagent_type` | 역할 |
| --- | --- | --- |
| 작성자 | `study-implementer` | 명세를 지정된 라이브러리 하나로 구현 |
| 검토자 | `study-reviewer` | 실행·동등성 검증, 주제 README 작성 |

흐름: 명세(메인) → 작성자 ×2 병렬 → 검토자 → (fix면) 해당 작성자 재호출 → 검토자 재검토 → 로드맵 체크

## 0단계: 기존 작업 확인

주제 작업 폴더 `_workspace/{part}__{topic}/`를 확인한다.

- 없음 → 1단계부터 처음 실행한다.
- 있고 일부 수정 요청("LlamaIndex 쪽만", "README만 보완") → 해당 에이전트만 재호출한다. 피드백은 프롬프트에 그대로 넣는다.
- 있고 명세 자체를 바꾸는 요청 → 기존 폴더를 `_workspace/{part}__{topic}__{YYYYMMDD-HHMM}/`로 옮기고 처음부터 실행한다.

주제를 지정하지 않고 "다음 주제"를 요청하면 루트 `README.md` 로드맵에서 체크되지 않은 첫 주제를 고른다.

## 1단계: 명세 작성 (메인이 직접)

1. 루트 `README.md` 로드맵에서 주제의 폴더 이름을 확인한다. 로드맵에 없는 주제면 알맞은 파트에 `[추가]` 표시와 함께 먼저 추가한다.
2. 주제에 필요한 실행 환경만 확인한다. 필요 없는 확인 때문에 멈추지 않는다(예: Bi/Cross-encoder 비교처럼 LLM이 없는 주제는 Ollama 불필요).
   - LLM·Ollama 임베딩을 쓰면 Ollama: `curl -s http://localhost:11434/api/tags`
   - 벡터 DB 서버 모드를 쓰면 Docker: `docker info`
   - 안 되면 사용자에게 알리고, 해당 부분을 "실행 미검증"으로 진행할지 묻는다.
3. `_workspace/{part}__{topic}/00_main_spec.md`를 쓴다.

```markdown
# {주제} 명세
- 구현 대상: langchain + llamaindex | shared + langchain + llamaindex | {단일 라이브러리}(프로젝트)
- 학습 목표: {이 주제에서 꼭 체감해야 할 것 2~3개}
- 입력 데이터: {data/ 경로. 없으면 작성자가 만들 문서의 내용과 분량}
- 단계: {파이프라인 단계 목록 — 두 구현이 같은 단계를 거치도록}
- 파라미터: {chunk 크기(단위 포함), overlap, top_k, 모델 등}
- 테스트 질문: {2~3개, 기법의 효과가 드러나는 질문 포함}
- 기대 출력: {무엇을 print해야 하는지}
- shared 범위: {shared가 있을 때만: 공용 코드가 맡을 일}
```

명세는 학습 효과가 드러나게 짠다. 예를 들어 CRAG라면 검색 결과가 부실해 보정이 일어나는 질문을 반드시 넣는다.

## 2단계: 구현

**구현 대상에 shared가 있으면** 먼저 작성자를 `library: shared`로 한 번 호출해 `{part}/{topic}/shared/`를 만든다(예: MCP 서버, RAGAS 평가셋, 벤치마크 로더, 벡터 DB `docker-compose.yml`). 끝난 뒤 두 라이브러리로 진행한다. 주제 자체가 shared뿐이면(예: `07_mcp/01_mcp_server_basics`) shared 구현 하나로 끝내고 검토자는 단일 구현으로 검토한다.

**두 라이브러리 구현**: 한 메시지에서 `Agent`를 두 번 호출한다.

```
Agent(subagent_type: "study-implementer", description: "{topic} LangChain 구현",
      prompt: "library: langchain\n명세: _workspace/{part}__{topic}/00_main_spec.md\n출력 폴더: {part}/{topic}/langchain/")
Agent(subagent_type: "study-implementer", description: "{topic} LlamaIndex 구현",
      prompt: "library: llamaindex\n명세: ...\n출력 폴더: {part}/{topic}/llamaindex/")
```

두 작성자가 동시에 `uv add`를 실행하면 `pyproject.toml`·`uv.lock`이 충돌할 수 있다. 새 패키지가 필요할 것 같으면 명세 작성 후 메인이 먼저 `uv add`로 설치하고 명세에 적는다.

**벡터·그래프 DB(03_database)**: 두 라이브러리 모두 해당 DB의 공식 통합 패키지(예: `langchain-qdrant`·`llama-index-vector-stores-qdrant`, `langchain-neo4j`·`llama-index-graph-stores-neo4j`)로 구현한다. 인덱스 알고리즘처럼 라이브러리가 감싸지 않는 주제는 shared에서 DB 클라이언트로 직접 실험하고, 두 라이브러리는 같은 DB를 붙이는 방법만 보여 준다.

**벤치마크(05_evaluation/05~06)**: shared 로더가 `study-code-conventions`의 공통 형식으로 부분 집합을 만든 뒤, 두 라이브러리가 같은 검색·RAG 설정으로 점수를 낸다. 명세에 데이터셋 ID, 부분 집합 크기, 지표(Recall@k, nDCG@10 등)를 적는다. 한국어 벤치마크 결과는 global 결과와 다른 표로 보고한다.

**프로젝트(08_projects)**: 사용자에게 라이브러리를 묻고(하나 또는 둘 다), 앞서 공부한 주제 폴더 중 재사용할 것을 명세에 적는다. UI가 필요하면 Gradio를 쓴다.

## 3단계: 검토

두 작성자가 끝나면 검토자를 호출한다.

```
Agent(subagent_type: "study-reviewer", description: "{topic} 검증·비교",
      prompt: "명세: _workspace/{part}__{topic}/00_main_spec.md\n구현: {part}/{topic}/\n작성자 노트: _workspace/{part}__{topic}/01_implementer-*_notes.md")
```

`fix` 판정이 나오면 해당 라이브러리 작성자만 보고서 경로를 넣어 재호출하고, 검토자를 다시 호출한다. 이 수정 반복은 **최대 2회**다. 그래도 `fix`면 남은 문제를 사용자에게 보고하고 멈춘다. 작은 모델(qwen3:8b)의 출력 품질 문제는 코드로 해결되지 않을 수 있으므로, 같은 원인으로 반복되면 모델 변경을 제안한다.

## 4단계: 마무리

1. 두 라이브러리가 `pass`이고 README가 생겼는지 직접 확인한다.
2. 루트 `README.md` 로드맵에서 해당 주제를 `[x]`로 체크한다.
3. 사용자에게 보고한다: 만든 파일, 실행 명령, 비교 노트의 핵심 차이 2~3줄, 미검증 항목.
4. `_workspace/`는 남긴다(`.gitignore` 대상).

## 오류 처리

- 에이전트 실패 → 한 번 재시도하고, 또 실패하면 해당 구현 없이 진행하되 보고에 누락을 밝힌다.
- 사용량 한도·권한 거부처럼 재시도해도 같은 실패는 재시도하지 않는다. 부분 산출물을 직접 열어 진행 정도를 확인하고 `_workspace/{part}__{topic}/99_main_errors.md`에 기록한 뒤 보고한다. 에이전트가 남기지 않은 판단은 추측으로 채우지 않는다.
- Ollama 미연결 → 코드 작성과 정적 검사까지만 하고 "실행 미검증"으로 표시한다. 체크박스는 체크하지 않는다.
- 모델이 도구 호출을 못 하는 등 모델 한계 → 사용자에게 `ollama pull`로 다른 모델을 받아 `.env`의 `LLM_MODEL`을 바꾸자고 제안한다.

## 테스트 시나리오

### 정상 흐름
요청: "04_rag 기본 벡터 RAG 공부하자"
1. `_workspace/04_rag__01_vector_rag/` 없음 → 명세 작성(data/ 예제 문서, chunk 500자/토큰 차이 명시, top_k 3, 질문 3개)
2. 작성자 2회 병렬 호출 → `04_rag/01_vector_rag/langchain/main.py`, `llamaindex/main.py`
3. 검토자 → 둘 다 `pass`, `04_rag/01_vector_rag/README.md` 작성
4. 로드맵 체크, 실행 명령과 비교 요약 보고

### 오류 흐름
요청: "CRAG 해보자", Ollama는 실행 중
1. 검토자가 LlamaIndex 구현을 `fix`(검색 결과 평가 단계 누락) 판정
2. LlamaIndex 작성자만 보고서 경로와 함께 재호출 → 수정
3. 검토자 재검토 → `pass` → README 작성 → 로드맵 체크
4. 2회 수정 후에도 `fix`였다면 남은 문제를 보고하고 체크하지 않은 채 멈춘다.
