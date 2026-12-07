# Bi-encoder vs Cross-encoder

## 개념
검색에서 "질문과 문서가 얼마나 관련 있는가"를 재는 모델은 두 가지 구조로 나뉜다.

- **Bi-encoder**: 질문과 문서를 **따로** 벡터로 만들고 코사인 유사도로 비교한다. 문서 벡터는 질문과 무관하므로 미리 계산해 벡터 저장소에 넣어 둘 수 있고, 질문 시점에는 질문 하나만 임베딩하면 된다. 빠르지만 두 텍스트가 서로를 보지 못해 "단어·주제는 겹치지만 답이 아닌" 문서(hard negative)를 잘 걸러내지 못한다.
- **Cross-encoder**: (질문, 문서) 쌍을 **한 입력으로** 모델에 넣어 관련도 점수 하나를 낸다. 두 텍스트의 토큰이 서로를 직접 참조하므로 더 정밀하다. 대신 질문이 와야 계산할 수 있어 미리 계산이 불가능하고, 질문마다 문서 수(N)만큼 모델을 돌려야 한다.
- **실무 2단계**: Bi-encoder로 수백만 문서 중 후보 k개를 싸게 고르고, 그 k개만 Cross-encoder로 다시 매겨 상위 n개를 쓴다. Cross-encoder 호출이 N번에서 k번으로 줄어든다.

```mermaid
flowchart LR
    Q[질문] --> BE[Bi-encoder<br/>질문 임베딩]
    D[(미리 임베딩한<br/>문서 벡터)] --> S[코사인 유사도<br/>top_k=5]
    BE --> S
    S --> CE[Cross-encoder<br/>질문+후보 5쌍 점수화]
    Q --> CE
    CE --> R[상위 top_n=3]
```

## 실행
```
uv run python 00_basics/04_bi_vs_cross_encoder/langchain/main.py
uv run python 00_basics/04_bi_vs_cross_encoder/llamaindex/main.py
```
LLM·Ollama가 필요 없다. 모델은 로컬 HuggingFace(`BI_ENCODER_MODEL`, `CROSS_ENCODER_MODEL` 환경 변수로 변경 가능). Windows 콘솔에서 한글이 깨지면 `PYTHONIOENCODING=utf-8`을 붙인다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 문서 객체 | `Document(page_content, metadata={"line": i})` | `Document(text, metadata={"line_no": i}, excluded_embed_metadata_keys=[...])` |
| Bi-encoder 모델 | `HuggingFaceEmbeddings` | `HuggingFaceEmbedding` |
| 인덱싱 | `InMemoryVectorStore.from_documents` | `VectorStoreIndex.from_documents` |
| Bi 검색 | `vector_store.similarity_search_with_score(q, k=5)` | `index.as_retriever(similarity_top_k=5).retrieve(q)` |
| Cross-encoder 모델 | `HuggingFaceCrossEncoder` | `SentenceTransformerRerank`(모델 로드 포함) |
| Cross 단독(12쌍) | `cross_encoder.score(pairs)` 직접 호출 | `SentenceTransformerRerank(top_n=12).postprocess_nodes(전체 Node)` |
| 2단계 | `ContextualCompressionRetriever(base_retriever, CrossEncoderReranker(top_n=3))` | `retriever.retrieve` → `SentenceTransformerRerank(top_n=3).postprocess_nodes` |

### 설계 차이
- **재순위화의 위치**: LangChain은 재순위화를 "retriever를 감싸는 retriever"로 표현한다. `ContextualCompressionRetriever`가 기본 retriever와 compressor(`CrossEncoderReranker`)를 묶어 하나의 `invoke(질문) → 문서 목록` 인터페이스로 만든다. LlamaIndex는 검색 뒤에 붙는 **Node Postprocessor**로 표현한다. retriever가 낸 `NodeWithScore` 목록을 postprocessor가 받아 다시 정렬하는, 파이프라인의 별도 단계다.
- **모델과 래퍼의 분리**: LangChain은 모델(`HuggingFaceCrossEncoder`)과 재순위화 로직(`CrossEncoderReranker`)이 나뉘어 있어, 점수가 필요하면 모델 래퍼의 `score()`를 바로 부를 수 있다. 반면 `CrossEncoderReranker`와 압축 retriever는 `Document`만 돌려주고 점수는 버린다(그래서 4단계 점수는 3단계 값을 재사용해 표시). LlamaIndex의 `SentenceTransformerRerank`는 모델 로드와 재순위화를 한 객체가 맡고, 결과가 `NodeWithScore`라 점수가 그대로 남는다. 대신 `top_n`이 생성자 인자라 top_n이 다른 두 용도(12개 전체, 3개)를 위해 객체를 두 개 만들고 모델도 두 번 로드한다.
- **메타데이터 처리**: LlamaIndex는 기본적으로 메타데이터를 본문 앞에 붙여 임베딩·재순위화한다. 줄 번호가 점수에 섞이지 않도록 `excluded_embed_metadata_keys`로 빼야 했다. LangChain은 `page_content`만 모델에 들어가므로 이런 설정이 없다. 두 구현의 점수가 같은 것은 이 설정 덕분이다.
- **인덱스 구성**: `VectorStoreIndex.from_documents`는 기본 노드 변환(SentenceSplitter, 토큰 단위)을 거쳐 Document를 Node로 바꾼다. 여기서는 문단이 짧아 1:1이지만, 긴 문서였다면 LangChain(`from_documents`는 분할 없음)과 문서 단위가 달라졌을 것이다.

### 실행 결과 비교
두 구현은 같은 모델·같은 입력 텍스트를 쓰므로 Bi·Cross 점수가 소수 넷째 자리까지 같았다. 세 질문 모두 정답 문단이 세 방식(Bi top5, Cross 단독, 2단계) 전부에서 1위였기 때문에, 차이는 순위가 아니라 **정답과 hard negative 사이의 점수 간격**에서 드러난다.

| 질문 (정답 줄) | Bi 정답 / 최강 오답 | Bi 간격 | Cross 정답 / 최강 오답 | Cross 간격 |
| --- | --- | --- | --- | --- |
| 보조배터리 (1) | 0.5420 / 0.3336 (줄 11 지하철) | 0.21 | 2.57 / -3.73 (줄 3 위탁 수하물) | 6.31 |
| 감기·항생제 (4) | 0.7116 / 0.4993 (줄 6 감기 예방) | 0.21 | 0.39 / -4.26 (줄 6) | 4.65 |
| 리스트·튜플 (7) | 0.5645 / 0.5562 (줄 8 리스트 메서드) | **0.008** | 6.58 / 0.23 (줄 8) | 6.34 |

- **Bi-encoder는 겨우 이겼다.** 리스트·튜플 질문에서 정답(줄 7)과 hard negative(줄 8, "파이썬 리스트" 단어만 겹침)의 차이는 0.008로, 문장 표현이 조금만 바뀌어도 뒤집힐 수 있는 수준이다. Bi-encoder는 "파이썬 리스트에 관한 글"이라는 주제 유사성은 잡지만, 질문이 묻는 "리스트와 튜플의 차이"에 답하는지는 구분하지 못한다.
- **Bi-encoder는 무관한 문단도 끌어올린다.** 보조배터리 질문에서 2위는 hard negative도 아닌 "서울 지하철 2호선"(0.33)이었다. 짧은 문장끼리의 벡터 유사도는 이런 잡음이 섞인다. Cross-encoder는 이 문단을 8위(-6.59)로 내렸다.
- **Cross-encoder는 정답과 나머지를 크게 벌린다.** 세 질문 모두 정답과 2위의 차이가 4.6~6.3이다. 질문과 문단을 함께 읽어 "답을 담고 있는가"를 판단하기 때문이다.
- **점수 척도는 서로 다르다.** Bi 점수는 코사인 유사도(-1~1), Cross 점수는 보정되지 않은 logit이라 범위 제한이 없다. 감기 질문의 정답 Cross 점수가 0.39에 불과한 것처럼 절대값에는 의미가 없고, 같은 질문 안에서의 상대 순서와 간격만 의미가 있다. 두 방식의 간격 숫자를 직접 비교할 때도 "Bi는 척도 대비 작고, Cross는 척도 대비 크다" 정도로 읽어야 한다.
- **2단계 결과는 Cross 단독의 상위 3개와 같았다.** 세 질문 모두 Cross 단독 1~3위 문단이 Bi top5 안에 들어 있었기 때문이다. 즉 이 데이터에서는 후보를 5개로 줄여도 손실이 없었다. 2단계가 실패하는 경우는 정답이 Bi top_k 밖으로 밀려날 때뿐이므로, top_k는 "Bi가 놓치지 않을 만큼 넉넉하게" 잡는다.
- **시간** (CPU, 3질문 합계, 모델 로드 제외): Bi 검색 0.035~0.039s, Cross 단독(12쌍×3) 0.233s, 2단계(5쌍×3) 0.165~0.201s. 문단이 12개뿐이고 쌍을 배치로 한 번에 넣어서 Cross 단독과 2단계 차이가 작다. Cross 단독 비용은 문서 수에 비례하므로, 문서가 수천·수만 개가 되면 2단계와의 차이가 그만큼 커진다. 인덱싱은 LangChain 0.070s, LlamaIndex 0.349s로 달랐는데, LlamaIndex가 노드 변환·docstore 구성을 함께 하기 때문으로 보인다(원인은 따로 측정하지 않았다).

## 더 공부할 것
- 다음 주제: RAG 파이프라인에 재순위화 단계 넣기(`ContextualCompressionRetriever` / `node_postprocessors=[...]`를 query engine에 연결).
- top_k와 top_n 조절: top_k를 늘리면 재현율은 오르지만 Cross-encoder 비용이 선형으로 늘어난다. 평가셋으로 둘의 균형을 잡는다.
- Cross-encoder 점수는 질문마다 척도가 달라 "점수 X 이상만 사용" 같은 고정 임계값을 두기 어렵다. 필요하면 sigmoid로 0~1로 바꾸거나 질문별 상대 기준을 쓴다.
- 문서가 길면 Cross-encoder 입력 길이 제한(이 모델은 512 토큰)에 걸려 뒷부분이 잘린다. 청킹 크기와 함께 정한다.
- ColBERT 같은 late interaction 모델은 두 방식의 중간(문서 토큰 벡터를 미리 계산하고 질문 시점에 토큰 단위로 비교)이다.
