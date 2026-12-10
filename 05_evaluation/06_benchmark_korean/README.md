# 06 한국어 벤치마크 (Ko-StrategyQA 검색, KorQuAD 1.0 RAG·QA)

> **실행 미검증:** 사용자 결정으로 main.py, 로더, 지표 함수를 실행하지 않았다. 데이터셋도 내려받지 않았고 Ollama에도 접속하지 않았다. py_compile, import(main 미호출), 설치본 소스와 HF 메타데이터·KorQuAD 공식 평가 스크립트 대조까지만 확인했다. 그래서 아래에 결과 수치는 없다.

## 개념
영어 벤치마크(`../05_benchmark_global`)에서 쓴 방식을 한국어 데이터에 그대로 적용한다. 결과는 global 표와 섞지 않고 **"한국어 벤치마크" 표로 따로** 보고한다. 언어마다 임베딩 모델 성능과 답변 지표 계산 방식이 다르기 때문이다.

- **검색: Ko-StrategyQA** (`taeminlee/Ko-StrategyQA`). StrategyQA를 한국어로 옮긴 MTEB 형식 검색셋이고 corpus, queries, qrels 세 부분으로 되어 있다. qrels는 `dev` split을 쓴다. MTEB 미러 `mteb/Ko-StrategyQA`가 dev만 두기 때문이다. 질의 50개를 고르고, 그 정답 문서에 방해 문서 500개를 더해 말뭉치를 만든다(seed 42). 지표는 Recall@10과 nDCG@10이다.
- **RAG·QA: KorQuAD 1.0** (`KorQuAD/squad_kor_v1`, validation). context가 서로 다른 질문 20개를 뽑고, 그 문단 20개를 말뭉치로 쓴다. 문단 id는 질문 id를 그대로 쓴다. 질문마다 top 3 문단을 검색하고 `KO_QA_PROMPT`로 답을 생성한다. 지표는 세 가지다.
  - 검색 적중률: 자기 문단이 top 3 안에 들었는지
  - EM
  - 문자 단위 F1

```mermaid
flowchart LR
  Q[질문] --> R[top 3 검색] --> H{자기 문단 포함?} --> HIT[적중률]
  R --> P[KO_QA_PROMPT] --> L[qwen3:8b] --> S[strip] --> M[EM / 문자 F1]
```

### 한국어 정규화가 영어와 다른 점
`shared/ko_bench_loader.py`의 `ko_exact_match`와 `ko_f1`은 KorQuAD 공식 `evaluate-v1.0.py`를 그대로 옮겼다. 원문과 줄 단위로 대조했다.

| | 영어 SQuAD (05 global) | 한국어 KorQuAD (여기) |
| --- | --- | --- |
| 정규화 | 소문자, 구두점 제거, 관사(a/an/the) 제거, 공백 정리 | 따옴표·`《》<>〈〉()‘’`를 공백으로 바꿈, 소문자, ASCII 구두점 제거, 공백 정리. 관사 제거와 조사 제거는 없음 |
| EM | 정규화 후 완전 일치 | 정규화 후 완전 일치. **공백은 남긴다** ("서울 시" ≠ "서울시") |
| F1 단위 | 공백으로 나눈 토큰 | **문자**. 공백은 비교에서 빠진다 |
| 예 "서울에서" vs "서울" | 토큰이 달라 F1 0 | 문자 F1 ≈ 0.667 |

한국어는 조사가 단어에 붙는다. 그래서 토큰 F1을 쓰면 조사 하나 때문에 0점이 된다. 문자 F1은 이런 경우에 부분 점수를 준다. 대신 EM은 조사나 띄어쓰기가 하나만 달라도 0이 되므로, 한국어에서는 EM보다 F1을 더 중요하게 본다.

명세 초안에는 "EM은 공백·구두점을 지운 뒤 비교"라고 되어 있었다. 공식 스크립트는 공백을 지우지 않으므로 공식 방식을 따랐다.

## 실행
```
uv run python 05_evaluation/06_benchmark_korean/langchain/main.py
uv run python 05_evaluation/06_benchmark_korean/llamaindex/main.py
```
- 크기 조절(선택): `KO_STRATEGYQA_QUERIES`(50), `KO_STRATEGYQA_DISTRACTORS`(500), `KORQUAD_N`(20). seed는 42로 고정이다.
- 첫 실행 때 HF 데이터셋을 `data/benchmarks/korean/`에 내려받는다. 이 폴더는 gitignore 대상이다.
- 지표 자기 점검: `uv run python 05_evaluation/06_benchmark_korean/shared/ko_bench_loader.py`

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 데이터·지표 | shared `load_ko_strategyqa`, `load_korquad`, `recall_at_k`, `ndcg_at_k`, `ko_exact_match`, `ko_f1` | 같음 |
| 문서 단위 | `Document(id=..., page_content=...)` | `TextNode(id_=..., text=...)`, metadata 없음 |
| 인덱스 | `InMemoryVectorStore` + `OllamaEmbeddings` | `VectorStoreIndex` + `Settings.embed_model = OllamaEmbedding` |
| 검색 | `store.similarity_search(k=10)`, `store.as_retriever(search_kwargs={"k": 3})` | `index.as_retriever(similarity_top_k=...)` → `retrieve()` |
| 검색 결과 id | `doc.id` | `node_with_score.node.id_` |
| 답변 생성 | `PromptTemplate.from_template(KO_QA_PROMPT) \| ChatOllama \| StrOutputParser()` | `llm.complete(KO_QA_PROMPT.format(...))` (`Ollama`) |

### 설계 차이
- **검색과 생성의 연결:** LangChain은 처음부터 부품을 하나씩 이어 붙이는 방식이다. 검색 결과의 id를 직접 써야 해서 retriever는 체인 밖에서 부르고, 프롬프트·모델·파서만 LCEL 파이프로 묶었다.
- LlamaIndex는 원래 `QueryEngine`이 검색과 생성을 한 번에 맡는다. 여기서는 그 엔진을 쓰지 않고 retriever와 `llm.complete()`를 직접 이었다. 이유는 두 가지다.
  - `QueryEngine`의 프롬프트 변수 이름이 `{context_str}`/`{query_str}`이라 `KO_QA_PROMPT`를 글자 그대로 쓸 수 없다.
  - 문맥이 길면 엔진이 refine으로 넘어가 영어 기본 프롬프트로 추가 호출을 할 수 있다.
- 평가처럼 프롬프트를 정확히 통제해야 하는 경우에는 LlamaIndex도 결국 저수준 부품을 쓰게 된다.
- **같은 LLM 호출:** 설치본의 `Ollama.complete`는 내부에서 chat 호출로 바뀐다. 따라서 두 구현 모두 프롬프트 한 덩어리를 user 메시지 하나로 보낸다.
- **임베딩 입력 맞추기:** LlamaIndex는 metadata를 본문 앞에 붙여 임베딩한다. 그래서 id를 metadata가 아니라 `id_`에만 두었다. 이렇게 하면 `get_content()`가 본문만 돌려주므로 LangChain과 임베딩 입력이 같아진다. 본문은 둘 다 `title + "\n" + text`이다. Ko-StrategyQA의 title은 영어 위키 제목이지만 bge-m3가 다국어 모델이라 그대로 두었다.

### 실행 결과 비교
실행 미검증이라 결과가 없다. 위 실행 명령으로 두 구현을 돌린 뒤 같은 표 항목끼리 비교한다.
- 데이터, 임베딩 입력, 프롬프트, 후처리(strip만)가 같으므로 검색 지표는 거의 같게 나와야 한다.
- 답변 EM/F1의 차이는 LLM 출력의 미세한 차이에서 올 것으로 예상한다.
- 이 점수는 부분 집합 점수라 MTEB 리더보드 수치와 직접 비교할 수 없다.

## 더 공부할 것
구현하지 않은 한국어 벤치마크(무엇을 재는지 한 줄씩):
- AutoRAG 한국어 검색셋: 한국어 문서·질문으로 RAG 파이프라인의 검색 단계 성능을 잰다.
- MIRACL (ko): 위키백과 기반 다국어 검색 벤치마크의 한국어 부분으로, 질의-문단 검색 성능(nDCG 등)을 잰다.
- Allganize RAG-Evaluation-Dataset-KO: 금융·공공·의료 같은 도메인 문서(PDF)를 근거로 답하는 한국어 RAG 답변 정확도를 잰다.
- KMMLU: 한국 시험 기반 전문 분야 객관식 문항으로 LLM의 한국어 지식·추론을 잰다.
- HAE-RAE Bench: 어휘·역사·일반 상식 등 한국 문화·언어 지식을 LLM이 얼마나 아는지 잰다.
- KoBEST: 한국어 자연어 이해 과제 모음(추론·문맥 판단·감성 등)으로 언어 이해 능력을 잰다.
- LogicKor: 추론·수학·글쓰기·코딩·이해·문법 분야의 한국어 멀티턴 생성 품질을 LLM 심판으로 채점한다.
- FunctionChat-Bench: 한국어 대화에서 도구(함수) 호출의 정확성과 대화 응답 품질을 잰다.

실무에서 주의할 점:
- 한국어 EM은 띄어쓰기에 민감하다. 모델 비교에는 문자 F1과 사람의 표본 검토를 함께 쓴다.
- KorQuAD 라이선스 표기는 HF 메타데이터(cc-by-nd-4.0)와 데이터 카드 본문(CC BY-ND 2.0 KR)이 다르다. 데이터를 재배포하기 전에 원문을 확인한다.
