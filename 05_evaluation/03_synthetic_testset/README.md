# 합성 평가셋 생성 (RAGAS TestsetGenerator)

> 실행 미검증: 사용자 결정으로 두 구현을 실행하지 않았다. py_compile, 모듈 import(main 미호출), ragas 0.4.4 설치본 소스 읽기로만 확인했다. 아래에 결과 수치는 없다.

## 개념
평가셋을 사람이 직접 만들면 비용이 크고 규모를 늘리기 어렵다. RAGAS `TestsetGenerator`는 문서에서 질문·정답·근거 문맥(reference_contexts) 세트를 LLM으로 만들어 이 비용을 줄인다.

1. 문서를 KnowledgeGraph의 DOCUMENT 노드로 넣는다.
2. 기본 transforms가 LLM으로 그래프를 채운다. 헤드라인을 뽑아 CHUNK로 나누고, 요약·주제·개체를 추출하고, 질문을 만들기 어려운 청크를 걸러 내고, 개체 겹침과 요약 유사도로 관계를 만든다.
3. 요약에서 "질문하는 사람" 페르소나를 만든다.
4. 질의 합성기가 (노드, 페르소나, 용어, 문체, 길이) 시나리오마다 질문과 정답을 만든다.

reference_contexts가 곧 정답 근거라서, 생성된 세트를 01 주제의 검색 지표(hit rate, MRR)에 정답으로 바로 쓸 수 있다. 다만 사람이 만든 EVAL_SET보다 질문이 길고 페르소나 말투가 섞이므로, 실제 사용자 질문과 분포가 다를 수 있다는 점을 비교 표로 확인한다.

```mermaid
flowchart LR
    D[MAIN_CORPUS 3파일 → Document 1개] --> T[default_transforms<br/>헤드라인·분할·요약·필터·NER·관계]
    T --> KG[KnowledgeGraph]
    KG --> P[Persona 생성]
    KG --> S[SingleHopSpecificQuerySynthesizer]
    P --> S
    S --> TS[Testset<br/>user_input / reference / reference_contexts]
    TS --> J[testset.jsonl]
    TS --> C[EVAL_SET과 비교 표]
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/03_synthetic_testset/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/03_synthetic_testset/llamaindex/main.py
```
Ollama에 `qwen3:8b`, `bge-m3`가 필요하다. 결과는 `storage/05_evaluation__03_synthetic_testset__{library}/testset.jsonl`에 저장된다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 문서 | `langchain_core.documents.Document(page_content=..., metadata={"source": "MAIN_CORPUS"})` | `llama_index.core.Document(text=..., metadata={"source": "MAIN_CORPUS"})` |
| 모델 | `ChatOllama(reasoning=False)`, `OllamaEmbeddings` | `Ollama(thinking=False, request_timeout=120.0)`, `OllamaEmbedding` |
| 생성기 | `TestsetGenerator.from_langchain(llm, embeddings)` | `TestsetGenerator.from_llama_index(llm, embeddings)` |
| 생성 | `generator.generate_with_langchain_docs(...)` | `generator.generate_with_llamaindex_docs(...)` |
| 합성기 | `SingleHopSpecificQuerySynthesizer(llm=generator.llm)` | 같음 |
| 실행 설정 | `RunConfig(timeout=300, max_workers=1)` | 같음 |
| 결과 | `testset.to_pandas()`, `testset.to_list()` → utf-8 jsonl | 같음 |
| 그래프 관찰 | `generator.knowledge_graph`, `generator.persona_list` | 같음 |

공통 상수: `TESTSET_SIZE = 6`, 단일 홉 합성기만 쓴다. 다중 홉 합성기는 클러스터링에 scikit-network가 필요한데 설치하지 않았다.

### 설계 차이
이 주제에서 실제로 일하는 쪽은 두 라이브러리가 아니라 RAGAS다. LangChain과 LlamaIndex가 다른 곳은 입구 두 군데뿐이다.

- **모델 어댑터:** `from_langchain`은 `LangchainLLMWrapper`/`LangchainEmbeddingsWrapper`로, `from_llama_index`는 `LlamaIndexLLMWrapper`/`LlamaIndexEmbeddingsWrapper`로 감싸 RAGAS 공통 인터페이스(`BaseRagasLLM`, `BaseRagasEmbeddings`)에 맞춘다. 그래서 합성기에는 원본 모델이 아니라 감싼 `generator.llm`을 넘긴다.
- **문서 어댑터:** LangChain은 `page_content`, LlamaIndex는 `text` 필드를 쓴다. `generate_with_llamaindex_docs`는 길이 판정용으로 LlamaIndex 문서를 LangChain `Document(page_content=doc.text)`로 바꿔 `default_transforms`에 넘긴다. 즉 RAGAS 내부 기준은 LangChain 문서 모델이다. 노드로 바꿀 때는 두 경로 모두 `page_content`와 `document_metadata` 속성을 가진 RAGAS `Node`가 된다.
- 그 뒤의 지식 그래프, 페르소나, 합성, Testset은 RAGAS 고유 추상화다. 이 단계에서는 LangChain의 Runnable도, LlamaIndex의 Node/Index도 쓰지 않는다. 두 라이브러리는 "모델과 문서를 공급하는 쪽"으로만 등장한다.

### 실행 결과 비교
실행 미검증이라 결과를 비교하지 않았다. 위 실행 명령으로 돌리면 다음 순서로 출력된다.
1. 지식 그래프 요약: 노드 종류별 개수, 관계 5개 예시, 페르소나
2. 생성 질문 표
3. 저장 경로
4. 사람 3개와 생성 3개를 이어 붙인 비교 표

두 구현은 같은 RAGAS 경로를 타므로 차이는 LLM 래퍼와 비결정성(페르소나 생성은 temperature=1.0, 시나리오 샘플링은 무작위)에서만 생길 것으로 본다.

## 위험 (설치본 ragas 0.4.4 소스로 확인)
- **왜 문서 1개로 합쳤나:** 파일 3개를 따로 넣으면 500토큰 넘는 문서(보안 핸드북)가 1/3이라 HeadlineSplitter 경로를 탄다. 그런데 `HeadlinesExtractor`는 500토큰 넘는 문서에만 `headlines`를 붙이고, `HeadlineSplitter`는 모든 문서에 돈다. 그래서 짧은 두 문서에서 `ValueError("'headlines' property not found in this node")`가 나 생성 전에 끝난다(`transforms/default.py`, `splitters/headline.py`). 합친 문서(약 2,500자, 토큰 수는 세지 않음)는 500토큰을 넘을 것으로 보고, 유일한 문서라 `headlines`가 붙는다. 추출 결과가 비어도 빈 리스트라서 이 예외는 사라진다.
- **100토큰 이하 문서:** 모든 문서가 100토큰 이하이면 `default_transforms`가 `ValueError("Documents appears to be too short ...")`를 낸다. 합친 문서는 해당하지 않는다.
- **요약은 500토큰 초과 문서에만:** 요약·요약 임베딩은 500토큰을 넘는 DOCUMENT에만 붙는다. 페르소나는 `summary_embedding`이 있는 노드에서만 만들어지므로 문서 1개에서 페르소나 1명(`min(3, 1)`)이 나온다. 요약 유사도 관계도 문서가 하나라 생기지 않고, 관계는 청크 사이의 개체 겹침(`entities_overlap`)과 분할의 child/next뿐이다.
- **분할 품질:** `HeadlineSplitter`는 `text.find(headline)`로 경계를 찾는다. 8B 모델이 헤드라인을 원문과 다르게 쓰면 그 경계는 버려진다. 500토큰 미만 조각은 합치고 1000토큰 초과 조각은 단어 단위로 자른다. 청크가 1개만 나오면 CHUNK 노드가 없어 합성 단계가 실패한다.
- **청크 필터와 NER:** `CustomNodeFilter`가 청크마다 LLM 점수를 매겨 2 이하이면 뺀다. 청크가 모두 빠지거나 NER이 실패하면 `ValueError("No nodes found with the `entities` property.")`가 난다.
- **출처 정보:** 합쳤기 때문에 청크가 파일 경계를 넘을 수 있고, metadata도 `MAIN_CORPUS` 하나다. reference_contexts만으로는 원래 파일을 알 수 없다.
- **8B 모델의 JSON 구조화 출력 실패:** 헤드라인·요약·필터 점수·NER·페르소나·질문 단계 어디서든 실패할 수 있어, 생성 개수가 `TESTSET_SIZE`보다 줄거나 예외가 날 수 있다. 두 구현 모두 예외를 잡아 원인과 그때까지의 그래프를 print하고 끝낸다. 단 transforms 단계에서 실패하면 `generator.knowledge_graph`가 대입되기 전이라 빈 그래프로 나온다.
- **tiktoken:** 토큰 수는 `tiktoken.get_encoding("cl100k_base")`로 센다. 캐시(`%TEMP%/data-gym-cache`)가 없으면 첫 실행 때 인코딩 파일을 내려받는다. 이 PC에는 캐시가 있다.
- **저장:** `Testset.to_jsonl()`은 encoding 없이 파일을 열어 Windows(cp949)에서 한글이 깨질 수 있다. 그래서 두 구현 모두 `to_list()`를 utf-8로 직접 기록한다. 형식은 `to_jsonl`과 같다.

## 더 공부할 것
- 미리 자른 청크를 넣는 `generate_with_chunks` + `default_transforms_for_prechunked`: 04_rag 청크 규칙과 같은 단위로 평가셋을 만들 수 있다. 이렇게 하면 reference_contexts가 실제 검색 청크와 맞아 지표 계산이 쉬워진다.
- 다중 홉 합성기(MultiHopAbstract/Specific): scikit-network를 설치해야 하고, 관계가 풍부한 그래프가 필요하다.
- 생성된 세트를 01 주제 지표에 넣기: reference_contexts를 검색 청크 id로 바꾸는 매핑이 필요하다(구절 포함 방식이 한 방법).
- 실무에서는 생성된 질문을 사람이 검수하고, 실제 사용자 질의 로그와 분포를 비교한다.
