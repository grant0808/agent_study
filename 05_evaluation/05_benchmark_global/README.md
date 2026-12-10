# 공개 벤치마크 부분 집합 평가 (BEIR SciFact, HotpotQA distractor)

## 개념
앞 주제들은 직접 만든 사내 문서로 평가했다. 이번에는 남들이 쓰는 공개 벤치마크로 같은 지표를 계산한다. 목표는 점수를 내는 것보다 점수 읽는 법을 익히는 것이다.

- **검색 벤치마크(BEIR SciFact)**: 과학 주장(질의)에 맞는 논문 초록(문서)을 찾는다. 정답은 qrels(질의 → 정답 문서 id)로 주어진다. LLM은 쓰지 않는다.
  - **Recall@10**: 정답 문서 중 top 10 안에 들어온 비율. "놓치지 않았나"를 본다.
  - **nDCG@10**: 정답이 위쪽에 있을수록 점수가 높다(순위 i의 정답은 `1/log2(i+1)`만큼 기여, 이상적인 순서로 나눔). Recall이 같아도 정답이 1위인지 9위인지를 가른다.
- **RAG·멀티홉 벤치마크(HotpotQA distractor)**: 질문마다 문단 10개(정답 근거 2 + 방해 8)가 주어진다. 두 문단을 이어 읽어야 답이 나오는 질문이 많다.
  - **EM**: SQuAD 방식으로 정규화(소문자, 구두점·관사 a/an/the 제거, 공백 정리)한 뒤 정답과 완전히 같으면 1. 한 단어만 더 붙어도 0이라, 프롬프트에서 "짧은 구로만" 답하게 한다.
  - **F1**: 정규화한 토큰 단위 F1. EM이 0이어도 부분적으로 맞으면 점수가 난다. EM과 F1의 차이가 크면 "답은 알지만 형식이 어긋난다"는 신호다.
  - **Supporting recall@4**: 정답 근거 문단 제목 중 top 4 검색에 들어온 비율. 답이 틀렸을 때 검색 탓(근거를 못 찾음)인지 생성 탓(찾고도 틀림)인지 나눠 볼 수 있다.

**같아야 하는 점수와 달라도 되는 점수.** 두 구현은 같은 shared 로더(같은 질의·말뭉치·문항)와 같은 지표 함수, 같은 임베딩(bge-m3)을 쓴다. 그래서 검색 점수(Recall@10, nDCG@10, supporting recall)는 라이브러리와 무관하게 같아야 한다. 다르면 문서 본문 구성이나 metadata 임베딩 같은 처리 차이를 찾는 단서다. EM·F1은 같은 프롬프트라도 LLM 요청 옵션 차이로 조금 다를 수 있다.

**부분 집합의 한계.** 이 주제는 SciFact test 질의 50개와 말뭉치 약 550문서(정답 문서 + 무작위 방해 500개), HotpotQA validation 20문항만 쓴다. 원래 SciFact 말뭉치는 5,183문서라, 말뭉치가 작아지면 헷갈릴 문서가 줄어 검색이 쉬워진다. 질문 20개는 한 문항이 평균을 5%p 움직일 만큼 표본이 작다. HotpotQA 원래 설정은 근거 문장 단위 평가와 joint 점수까지 본다. 그래서 **여기서 나온 점수는 BEIR·HotpotQA 리더보드 점수와 직접 비교할 수 없다.** 같은 부분 집합(같은 seed)에서 설정을 바꿔 가며 상대 비교하는 데만 쓴다.

```mermaid
flowchart LR
    subgraph A[SciFact 검색]
        L1[load_scifact: 50질의, 약 550문서] --> E1["bge-m3 임베딩: title + \n + text"]
        E1 --> S1[질의별 top 10] --> M1[Recall@10, nDCG@10]
    end
    subgraph B[HotpotQA RAG]
        L2[load_hotpotqa: 20문항] --> I2[질문마다 10문단 인메모리 인덱스: 본문만 임베딩]
        I2 --> S2[top 4] --> P2["HOTPOT_PROMPT: [title] text"] --> Q2[qwen3:8b 짧은 답]
        Q2 --> M2[EM, F1]
        S2 --> M3[Supporting recall@4]
    end
```

## 실행
루트에서 실행한다. Ollama(`qwen3:8b`, `bge-m3`)가 켜져 있어야 한다.

```
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/05_benchmark_global/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/05_benchmark_global/llamaindex/main.py
```

- 첫 실행 때 HF `datasets`가 데이터셋을 기본 HF 캐시로 내려받는다. SciFact는 수 MB, HotpotQA distractor는 train split까지 받아 수백 MB라 수 분이 걸릴 수 있다.
- SciFact 말뭉치 약 550문서 임베딩은 CPU Ollama에서 수 분 걸린다. HotpotQA는 문항마다 문단 임베딩 + 질의 임베딩 + LLM 1회다.
- 답변 지표 자기 점검(데이터·모델 접근 없음): `uv run python 05_evaluation/05_benchmark_global/shared/bench_loader.py`

출력: 1) SciFact 말뭉치 수·질의 수 2) Recall@10·nDCG@10 표 3) HotpotQA 질문 수 4) EM·F1·supporting recall@4 표 5) 질문 3개의 질문/정답/예측.

사용한 데이터셋(HF): `BeIR/scifact`(config `corpus`·`queries`), `BeIR/scifact-qrels`(split `test`), `hotpotqa/hotpot_qa`(config `distractor`, split `validation`).

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 데이터·지표 | `bench_loader.load_scifact`, `load_hotpotqa`, `recall_at_k`, `ndcg_at_k`, `exact_match`, `f1` (공통) | 같음 |
| 모델 | `ChatOllama(temperature=0, reasoning=False)`, `OllamaEmbeddings` | `Settings.llm = Ollama(temperature=0, thinking=False)`, `Settings.embed_model = OllamaEmbedding(embed_batch_size=32)` |
| SciFact 문서 | `Document(id=doc_id, page_content=title + "\n" + text)` | `TextNode(id_=doc_id, text=title + "\n" + text)` |
| SciFact 색인 | `InMemoryVectorStore(emb)` + 64개씩 `add_documents` | `VectorStoreIndex(nodes)` (기본 `SimpleVectorStore`) |
| SciFact 검색 | `store.similarity_search(q, k=10)` → `d.id` | `index.as_retriever(similarity_top_k=10).retrieve(q)` → `sn.node.id_` |
| HotpotQA 문단 | `Document(page_content=text, metadata={"title"})` | `TextNode(text, metadata={"title"}, excluded_embed_metadata_keys=["title"], metadata_template="[{value}]", text_template="{metadata_str} {content}")` |
| HotpotQA 색인 | 질문마다 `InMemoryVectorStore.from_documents` | 질문마다 `VectorStoreIndex(nodes)` |
| 검색 + 답변 | `similarity_search(k=4)` → 문맥 직접 조립 → `PromptTemplate.from_template(HOTPOT_PROMPT) \| llm \| StrOutputParser()` | `index.as_query_engine(similarity_top_k=4, text_qa_template=PromptTemplate(HOTPOT_PROMPT, template_var_mappings=...))` → `query()` |
| 검색된 제목 | `hits`의 `metadata["title"]` | `response.source_nodes`의 `metadata["title"]` |

### 설계 차이
- **검색과 생성을 나누는가.** LangChain은 검색(`similarity_search`)과 생성(LCEL 체인)을 따로 부르고, 그 사이에서 문맥 문자열 `"[title] text"`를 코드로 직접 만든다. LlamaIndex는 `QueryEngine.query()` 한 번이 검색 → 문맥 조립 → 프롬프트 → LLM을 모두 한다. 검색 결과는 응답 객체의 `source_nodes`에서 거꾸로 꺼낸다. 평가에서는 "무엇을 검색했나"가 따로 필요하므로 이 차이가 중요하다.
- **문맥 형식을 어디서 정하는가.** LangChain은 f-string 한 줄이다. LlamaIndex는 노드가 자기 표현을 들고 있다. `metadata_template`·`text_template`이 LLM에 보낼 모양(`[title] text`)을 정하고, `excluded_embed_metadata_keys`가 임베딩에서 제목을 뺀다. 빼지 않으면 기본값으로 `title: ...`가 본문 앞에 붙어 임베딩되고, 같은 bge-m3라도 LangChain과 supporting recall이 달라진다.
- **프롬프트 변수 이름.** LlamaIndex QueryEngine은 정해진 이름 `{context_str}`·`{query_str}`로 값을 넘긴다. 명세 프롬프트(`{context}`·`{question}`)를 고치지 않고 `template_var_mappings`로 이름만 연결했다. LangChain은 템플릿 변수를 그대로 `invoke`의 키로 쓴다.
- **QueryEngine이 LLM을 몇 번 부르는가.** 기본 응답 모드 `compact`는 검색된 청크를 `"\n\n"`으로 이어 문맥 창에 맞게 다시 묶는다. 4문단은 수백 토큰이라 한 묶음이 되고, refine 없이 LLM을 1회 부른다(설치본 소스로 확인). 문단이 많거나 길어 문맥 창을 넘으면 refine 호출이 늘어나 LangChain 체인과 조건이 달라진다.
- **숨은 요청 옵션 차이.** LlamaIndex `Ollama`는 매 요청에 `num_ctx`(모델 최대 문맥 길이, Ollama에 물어서 얻음)를 보낸다. `ChatOllama`는 보내지 않아 Ollama 서버 기본값을 쓴다. 이번 프롬프트는 짧아 잘리지 않지만 메모리 사용량과 속도는 다를 수 있다. 임베딩 배치 크기도 다르다(64 / 32). 점수에는 영향이 없어야 하지만 부동소수 끝자리 차이로 동점 근처 순위가 드물게 바뀔 수 있다.

### 실행 결과 비교
**실행 미검증**: 사용자 결정으로 main.py·로더·지표 함수를 실행하지 않았고, 데이터셋도 내려받지 않았으며 Ollama에도 접속하지 않았다. 검토는 py_compile, 모듈 import(main 미호출), 설치본 소스 inspect, HF 데이터셋 페이지(형식 확인) 대조까지만 했다. 결과 수치는 없다.

코드로 확인한 동등성:
- 두 구현이 같은 로더 기본값(SciFact 50질의 + 방해 500, HotpotQA 20문항, seed 42)과 같은 지표 함수를 쓴다.
- SciFact 문서 본문(`title + "\n" + text`)과 top 10, HotpotQA 임베딩 입력(문단 본문만)과 LLM 문맥(`"[title] text"`를 빈 줄로 연결), top 4가 같다.
- `HOTPOT_PROMPT`가 글자 그대로 같다. 예측은 둘 다 `strip()`만 한다.
- supporting recall은 둘 다 `|top 4 제목 ∩ 정답 근거 제목| / |정답 근거 제목|`의 질문 평균이다.

실행하면 볼 것:
- 두 구현의 Recall@10·nDCG@10·supporting recall@4가 같은지(다르면 임베딩 입력부터 의심한다).
- EM과 F1의 차이. F1만 높으면 답 형식(문장으로 답함, 단위·수식어 추가) 문제다.
- supporting recall이 1.0이 아닌 질문에서 EM이 0인지. 근거 한쪽만 찾으면 멀티홉 질문에 답하기 어렵다.

## 더 공부할 것
- seed를 바꾸거나 `n_queries`·`n_distractors`·`n`을 늘려 점수가 얼마나 흔들리는지 보기. 부분 집합 점수의 분산을 직접 느낄 수 있다.
- 구현하지 않은 공개 벤치마크(로컬 8B·부분 집합 학습 범위를 넘어 이번에는 제외):
  - **MS MARCO**: 실제 Bing 검색 질의에 맞는 웹 문단을 찾는 대규모 passage 검색(MRR@10이 대표 지표).
  - **FiQA**: 금융 분야 질문에 맞는 답변 글을 찾는 도메인 특화 검색(BEIR 포함, nDCG@10).
  - **MultiHop-RAG**: 뉴스 기사 여러 개를 이어야 답이 나오는 질의로 RAG의 다중 문서 검색·추론을 잰다.
  - **FRAMES**: 위키 문서 여러 개에 걸친 사실 확인·수치 계산·시간 추론까지 RAG 답변의 정확도를 end-to-end로 잰다.
  - **BFCL (Berkeley Function Calling Leaderboard)**: 함수 이름·인자를 정확히 고르고 채우는지, 도구 호출 능력을 잰다.
  - **τ-bench**: 사용자 시뮬레이터와 여러 턴 대화하며 도구·정책을 지켜 업무를 끝내는지, 에이전트의 일관성을 잰다.
- 한국어 벤치마크는 다음 주제 `06_benchmark_korean`에서 다룬다.
