# 검색 지표 (Hit rate, Recall@k, MRR, nDCG@k)

## 개념
RAG의 답이 틀렸을 때 먼저 볼 곳은 검색이다. 정답이 든 청크를 못 가져왔다면 LLM은 맞힐 수 없다. 검색 지표는 "질문마다 정답 청크가 검색 결과의 몇 위에 있었나"를 숫자로 만든다. 이후 벤치마크(05·06) 점수도 이 지표로 읽는다.

정답(gold) 청크는 청크 id를 직접 적지 않고 **정답 구절을 본문에 포함한 청크**로 정한다(`gold_ids`). 청크 규칙이 바뀌어 id가 밀려도 평가셋을 고칠 필요가 없다. 관련도는 이진(정답 1, 아니면 0)이다.

| 지표 | 정의 (retrieved는 순위 목록, gold는 정답 집합) | 보는 것 |
| --- | --- | --- |
| Hit rate@k | top k 안에 정답이 하나라도 있으면 1 | 찾았나 |
| Recall@k | top k 안에 든 정답 수 / 정답 수 | 몇 개나 찾았나(정답이 여러 개일 때 Hit과 갈린다) |
| MRR | 첫 정답 순위 r의 1/r, 없으면 0 | 첫 정답이 얼마나 위에 있나 |
| nDCG@k | DCG = Σ 1/log2(r+1) (정답인 순위 r만), IDCG = 정답 min(정답 수, k)개가 맨 앞일 때의 DCG, nDCG = DCG/IDCG | 정답 전체의 순위 |

표의 MRR 열은 `mrr(retrieved[:k], gold)`, 곧 **MRR@k**다(k 밖의 정답은 0). Hit·Recall은 k가 커지면 줄지 않는다. MRR@k와 nDCG@k는 순위까지 반영하므로, 정답을 찾았어도 아래쪽이면 점수가 작다.

```mermaid
flowchart LR
    D[MAIN_CORPUS 3개 파일] --> C[shared split_into_chunks: 청크 dict]
    C --> I[Document / TextNode, bge-m3 인메모리 인덱스]
    E[EVAL_SET 8개] --> G[gold_ids: 정답 구절을 포함한 청크 id]
    E --> S[질문마다 top 10 한 번 검색]
    I --> S
    S --> K["k=1,3,5,10: 앞 k개로 잘라 4지표"]
    G --> K
    K --> T[질문 평균 표]
    S -.LlamaIndex만.-> R[RetrieverEvaluator top 5와 k=5 대조]
```

### 손계산 예 (가상의 검색 결과)
두 청크 질문 "재택근무는 누가 신청할 수 있고, 일주일에 몇 번까지 가능한가요?"의 정답은 `remote_work_policy-00`, `-01` 두 개다(청크 규칙을 손으로 따라간 결과). 검색 결과가 `[X, remote_work_policy-01, Y, remote_work_policy-00, Z, ...]`였다고 **가정**하면(실제 결과 아님):

| k | Hit | Recall | MRR@k | nDCG@k |
| --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 0 | 0 |
| 3 | 1 | 1/2 | 1/2 | (1/log2 3) / (1 + 1/log2 3) = 0.631 / 1.631 ≈ 0.387 |
| 5 | 1 | 1 | 1/2 | (1/log2 3 + 1/log2 5) / 1.631 = 1.062 / 1.631 ≈ 0.651 |
| 10 | 1 | 1 | 1/2 | 0.651 (k 5~10에 정답이 더 없으면 그대로) |

- k=3: Hit은 1이지만 Recall은 1/2이다. 정답이 둘인 질문에서만 두 지표가 갈린다.
- k=3의 IDCG는 정답 2개(min(2, 3))가 1·2위에 있을 때인 1 + 1/log2 3 ≈ 1.631이다.
- k=5에서 정답을 모두 찾았는데도 nDCG가 1이 아닌 것은 정답이 2·4위에 있기 때문이다.

## 실행
루트에서 실행한다. Ollama(`bge-m3`)가 켜져 있어야 한다. 이 주제는 LLM을 쓰지 않는다.

```
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/01_retrieval_metrics/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 05_evaluation/01_retrieval_metrics/llamaindex/main.py
uv run python 05_evaluation/01_retrieval_metrics/shared/eval_common.py   # 지표 assert 자기 점검
```

출력: 1) 청크 수 2) 질문별 top 10 검색 id와 정답 id(LangChain은 순위·코사인 점수·정답 `*`) 3) k=1,3,5,10 × 4지표 표(질문 8개 평균) 4) LlamaIndex만: 질문별·평균 `내장 / shared` 대조표와 "검색 목록 같음/다름".

`shared/eval_common.py`는 05_evaluation 02~04와 벤치마크 로더가 재사용한다(MAIN_CORPUS, EVAL_SET, `split_into_chunks`, `gold_ids`, 지표 4개).

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 청크 → 라이브러리 객체 | shared dict → `Document(page_content, metadata)` | shared dict → `TextNode(id_=청크 id, excluded_embed/llm_metadata_keys=모든 키)` |
| 인덱스 | `InMemoryVectorStore(OllamaEmbeddings)` + `add_documents(ids=청크 id)` | `VectorStoreIndex(nodes)` (기본 `SimpleVectorStore`), `Settings.embed_model = OllamaEmbedding` |
| top 10 검색 | `similarity_search_with_score(q, k=10)` | `index.as_retriever(similarity_top_k=10).retrieve(q)` |
| 검색 결과의 id | `doc.metadata["id"]` | `n.node.node_id` |
| k별 4지표 | shared 함수 | shared 함수(같은 코드) |
| 내장 검색 평가기 | 없음 | `RetrieverEvaluator.from_metric_names(["hit_rate","recall","mrr","ndcg"], retriever=top 5)` → `evaluate(query, expected_ids=gold)` → `metric_vals_dict` |

### 설계 차이
- **평가가 라이브러리 안에 있는가.** LangChain(`langchain_classic.evaluation`)의 평가기는 criteria, qa, embedding/string distance처럼 답변 문자열을 보는 것들이고, 검색 순위 지표는 없다. 그래서 LangChain 쪽은 검색만 하고 지표는 모두 shared 함수로 계산한다. LlamaIndex는 `llama_index.core.evaluation`에 검색 평가(`RetrieverEvaluator`)와 응답 평가가 함께 있다. 인덱스·검색기·평가기가 한 패키지 안에서 node id로 이어진다.
- **k를 어디서 정하는가.** shared 함수는 k를 인자로 받아 한 번 검색한 top 10을 잘라 쓴다. LlamaIndex 내장 지표에는 k 인자가 없다. 검색기의 `similarity_top_k`가 곧 k이고, 지표는 검색기가 돌려준 목록 전체에 대해 계산한다. 그래서 k=1,3,5,10을 내장 평가기로 보려면 검색기를 k마다 따로 만들어야 한다. 이 주제에서는 k=5 하나만 대조한다.
- **id를 어떻게 맞추는가.** 지표는 id 비교라서 검색 결과의 id가 평가셋의 정답 id와 같은 체계여야 한다. LangChain은 `add_documents(ids=...)`와 metadata의 `id`로, LlamaIndex는 `TextNode(id_=...)`로 청크 id를 노드 id 자체로 만든다. LlamaIndex는 id를 지정하지 않으면 UUID가 붙어 `expected_ids`와 맞지 않는다.
- **본문만 임베딩.** LangChain `Document`는 `page_content`만 임베딩한다. LlamaIndex `TextNode`는 기본으로 metadata를 본문 앞에 붙여 임베딩하므로 모든 키를 `excluded_embed_metadata_keys`에 넣어 조건을 맞췄다.

### LlamaIndex 내장 지표와 shared 정의 (llama-index-core 0.14.26 소스 확인)
| 지표 | 내장 정의 | shared와 |
| --- | --- | --- |
| `hit_rate` | 기본: 하나라도 맞으면 1 (`use_granular_hit_rate=True`면 맞힌 수 / 정답 수) | 기본값이면 같음 |
| `recall` | set 기준 \|검색 ∩ 정답\| / \|정답\| | 같음 |
| `mrr` | 기본: 첫 정답 역순위 (`use_granular_mrr=True`면 맞힌 정답들의 역순위 평균) | 기본값이면 같음 |
| `ndcg` | `mode="linear"`, 이진이면 DCG = Σ 1/log2(r+1). **IDCG = 정답 전체(len(expected_ids))가 맨 앞일 때** | DCG 같음, IDCG 다름 |

- **nDCG의 IDCG 차이.** shared는 IDCG를 min(정답 수, k)개로 자르고, LlamaIndex는 자르지 않는다. 정답이 k보다 많으면 LlamaIndex 값이 더 작다. 예: 정답 3개, k=2, top 2가 모두 정답이면 shared는 (1 + 1/log2 3) / (1 + 1/log2 3) = 1.0, LlamaIndex는 1.631 / (1 + 0.631 + 0.5) ≈ 0.765. "top 2로는 더 잘할 수 없는데 1이 아니다"가 LlamaIndex 정의의 성질이다. 이 평가셋은 정답이 최대 2개이고 k=5라서 두 값이 같아야 한다.
- 내장 지표는 정답이나 검색 결과가 비면 `ValueError`를 낸다(shared는 0을 돌려준다). LlamaIndex 구현은 그 전에 `assert gold`로 멈춰 원인(정답 구절이 문서에서 바뀜)을 보여 준다.
- 내장 평가기는 질문마다 **따로** top 5를 검색한다. 같은 인덱스·같은 질문이면 top 10의 앞 5개와 같아야 하므로 대조표에 "검색 목록 같음/다름"을 함께 찍는다. 다르면 값 차이의 원인은 지표가 아니라 검색 쪽이다.

### 실행 결과 비교
**실행 미검증**: 사용자 결정으로 두 main.py와 shared 함수(자기 점검 포함)를 실행하지 않았다(Ollama 호출 없음). 검토는 py_compile, 모듈 import(main 미호출), inspect, 설치본 소스와 코드 대조, 데이터 파일 grep, 손계산까지만 했다. 결과 수치는 없다.

코드로 확인한 것:
- EVAL_SET 8개는 파일별 3·3·2개이고, 두 청크 질문이 1개다. gold_substrings 9개는 모두 MAIN_CORPUS에 글자 그대로 있다(grep, 각 17~25자).
- 두 구현은 같은 shared 청크·정답·지표 함수를 쓰고, 질문마다 top 10을 한 번 검색해 k별로 앞에서 자른다. 그래서 같은 임베딩이 나오면 두 지표 표는 같아야 한다. 다르면 임베딩 호출 경로(`OllamaEmbeddings` vs `OllamaEmbedding`)나 동점 순서를 의심한다.
- LlamaIndex 대조표의 네 지표는 위 정의 비교대로 이 평가셋에서 같은 값이어야 한다.

직접 실행할 때 볼 것: k가 커질 때 Hit·Recall이 어디서 1에 닿는지, 두 청크 질문에서 Hit과 Recall이 언제 갈리는지, MRR@k가 k=3 이후 거의 안 바뀌는지(첫 정답이 이미 위에 있으면 k를 늘려도 그대로다).

## 더 공부할 것
- 05_evaluation/02_ragas_basic: 검색 지표(id 비교) 대신 LLM이 문맥·답변을 판단하는 context precision/recall, faithfulness. 같은 EVAL_SET을 쓴다.
- 05·06 벤치마크: qrels의 `score`가 2·1처럼 등급이면 이진이 아닌 nDCG(`mode="exponential"`의 2^rel − 1 등)가 된다. 라이브러리·논문마다 IDCG를 k로 자르는지가 달라 같은 이름의 지표도 값이 다를 수 있다.
- 정답을 "구절 포함"으로 정하면 같은 내용이 다른 청크에도 있을 때 그 청크도 정답이 된다. 반대로 청크 경계가 구절을 가르면 정답이 사라진다(LlamaIndex 구현의 `assert gold`가 이 경우를 잡는다).
- 평가셋 8개는 질문 하나가 평균을 1/8씩 움직인다. 지표 차이를 결론으로 삼으려면 질문 수를 늘린다(03_synthetic_testset).
