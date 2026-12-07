---
name: study-code-conventions
description: "이 저장소(AI Agent·RAG·MCP 학습, LangChain vs LlamaIndex 비교)의 학습 코드 작성 규칙: 폴더 위치, 파일 템플릿, 한국어 주석, Ollama 설정, 의존성 추가, 실행 방법. 이 저장소에 학습 코드나 프로젝트 코드를 쓰거나 검토할 때 반드시 사용한다. 라이브러리별 최신 API 메모는 references/에 있다."
---

# 학습 코드 작성 규칙

목표는 "읽으면 이해되고, 루트에서 바로 실행되는" 코드다. 운영용 코드 품질보다 개념이 잘 보이는 것을 우선한다.

## 위치

```
{part}/{topic}/{library}/main.py     # library: langchain | llamaindex
{part}/{topic}/shared/                # 라이브러리와 무관한 코드 (MCP 서버, 평가셋 등)
data/                                 # 여러 주제가 함께 쓰는 예제 문서
```

- 폴더 이름은 루트 `README.md` 로드맵의 이름을 그대로 쓴다. 로드맵에 없는 주제면 같은 형식(`NN_snake_case`)으로 짓는다.
- 한 주제를 단계별로 보여 줘야 하면 `01_xxx.py`, `02_xxx.py`로 나눈다. 단계가 하나면 `main.py` 하나로 끝낸다.
- 예제 문서가 필요하면 `data/`에 짧은 한국어 문서를 만든다. 이미 있는 문서를 먼저 재사용한다.

## 파일 템플릿

```python
"""
[주제] 기본 벡터 RAG — LangChain

학습 목표
- 문서를 청크로 나누고 임베딩해 벡터 저장소에 넣는다.
- 질문과 가까운 청크를 찾아 LLM 답변의 근거로 쓴다.

핵심 개념
- Retriever: 질문 → 관련 문서 목록
- LCEL: `prompt | llm | parser`처럼 단계를 파이프로 잇는 방식

실행: uv run python 04_rag/01_vector_rag/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os

from dotenv import load_dotenv

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def main() -> None:
    ...


if __name__ == "__main__":
    main()
```

- 설정은 매 파일에서 위처럼 환경 변수로 읽는다. 공용 config 모듈을 만들지 않는다. 파일 하나만 열어도 전체 흐름이 보여야 하기 때문이다.
- 주석은 "무엇을"보다 "왜 이 단계가 필요한가"를 쓴다. 라이브러리 고유 용어(Node, Runnable 등)는 처음 나올 때 한 줄로 설명한다.
- 실행 결과가 눈에 보이도록 중간 결과(검색된 청크, 점수, 도구 호출)를 `print`한다. 학습 코드에서는 로그가 곧 설명이다.
- 경로는 루트 기준 상대 경로(`Path("data/...")`)를 쓴다. 모든 스크립트는 루트에서 실행한다.
- 저장되는 인덱스·DB는 `storage/{part}__{topic}__{library}/`에 둔다(`.gitignore` 대상).

## 모델과 의존성

- LLM·임베딩은 Ollama만 쓴다. 기본값: LLM `qwen3:8b`(도구 호출 지원), 임베딩 `bge-m3`(다국어).
- 재순위화처럼 Ollama로 할 수 없는 기능은 로컬 HuggingFace 모델을 쓰고, 유료 API 키가 필요한 서비스는 쓰지 않는다.
- 패키지는 `uv add {패키지}`로 추가한다. `pip install`을 쓰지 않는다. 의존성이 `pyproject.toml`에 남아야 다른 주제에서도 재현된다.
- 실행 확인: `uv run python {경로}`. Ollama 연결 확인: `curl -s http://localhost:11434/api/tags`.
- 콘솔 출력에 한글이 있으므로 Windows에서는 `PYTHONIOENCODING=utf-8`을 붙여 실행한다.

## 벡터 DB (03_database 및 이후 주제)

- 설치 없이 돌아가는 모드를 먼저 쓴다: Chroma·LanceDB 파일 모드, FAISS, Qdrant 로컬 모드(`QdrantClient(path=...)`), Milvus Lite. 학습자가 바로 실행할 수 있어야 하기 때문이다.
- 서버가 필요한 주제(서버 모드 비교, Weaviate, pgvector)는 `{part}/{topic}/shared/docker-compose.yml`에 둔다. 이미지 버전을 고정하고, 포트는 기본값을 쓰며, 데이터 볼륨은 `storage/` 아래에 둔다. README에 `docker compose -f ... up -d`와 종료 명령을 적는다.
- Docker가 꺼져 있으면 서버 모드 부분은 "실행 미검증"으로 표시하고, 로컬 모드 부분은 끝까지 실행한다.
- DB끼리 비교할 때는 같은 임베딩 결과를 한 번 계산해 재사용한다. 임베딩 시간이 섞이면 DB 성능 비교가 흐려진다.

## 그래프 DB (03_database/09~ , 04_rag/11_graph_rag)

- 기본은 Neo4j다. 두 라이브러리 모두 공식 통합이 가장 성숙하고, 벡터 인덱스를 내장해 벡터+그래프 검색을 DB 하나로 보여 줄 수 있기 때문이다.
- Neo4j는 `shared/docker-compose.yml`로 띄우고 APOC 플러그인을 켠다(`NEO4J_PLUGINS='["apoc"]'`). LangChain의 그래프 스키마 조회가 APOC를 쓴다. 접속 정보는 `.env`의 `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`로 읽고, 학습용 비밀번호는 `.env.example`에만 둔다.
- Docker 없이 개념만 볼 때는 메모리 그래프 저장소를 쓴다.
- 그래프 추출(문서 → 노드·관계)은 LLM을 부르므로 문서를 작게 유지한다. 로컬 8B 모델은 추출 품질이 낮을 수 있으니 추출 결과(노드·관계 수, 예시 트리플)를 print해 눈으로 확인하게 한다.

## 벤치마크 데이터셋 (05_evaluation)

- 원본은 `data/benchmarks/global/{dataset}/`, `data/benchmarks/korean/{dataset}/`에 받는다(`.gitignore` 대상). 한국어 벤치마크는 global과 섞지 않는다. 평가 결과를 언어별로 따로 비교하기 위해서다.
- 내려받기·부분 집합 추출·공통 형식 변환은 `{part}/{topic}/shared/`의 로더 하나가 맡는다. 두 라이브러리 구현은 그 결과만 읽는다. 데이터 처리 차이가 라이브러리 비교를 오염시키지 않게 하기 위해서다.
- 공통 형식: `corpus.jsonl`(`{"id", "text", "title"}`), `queries.jsonl`(`{"id", "text"}`), `qrels.jsonl`(`{"query_id", "doc_id", "score"}`), 생성형 QA는 `answers.jsonl`(`{"query_id", "answer"}`).
- 로컬 CPU에서 돌도록 질문 100개, 그 질문의 정답 문서와 무작위 문서를 합쳐 corpus 수천 개 이내로 자른다. 시드를 고정하고 크기를 환경 변수로 바꿀 수 있게 한다.
- HuggingFace 데이터셋 ID와 라이선스를 README에 적는다. ID가 바뀌었거나 로그인이 필요하면 추측하지 말고 노트에 남긴다.

## 라이브러리별 API

구현 전에 해당 라이브러리 메모를 읽는다.

- LangChain: `references/langchain.md`
- LlamaIndex: `references/llamaindex.md`

메모의 API가 설치된 버전과 다르면 설치된 버전과 공식 문서를 따르고, 메모를 갱신하자고 노트에 적는다.
