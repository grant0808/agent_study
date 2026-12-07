# 벡터 인덱스 알고리즘 — Flat, IVF, HNSW, PQ

## 개념
벡터 검색은 질문 벡터와 가장 가까운 k개를 찾는 일이다. 모든 벡터와 비교하면(Flat) 정확하지만 데이터 수에 비례해 느려진다. 근사 최근접 이웃(ANN) 인덱스는 정확도를 조금 내주고 속도나 메모리를 얻는다.

- **Flat**: 모든 벡터와 내적을 계산한다. 항상 정확해서 다른 인덱스의 recall 기준(정답)으로 쓴다.
- **IVF(Inverted File)**: k-means로 공간을 `nlist`개 칸으로 나누고(train), 각 벡터를 가장 가까운 칸에 넣는다. 검색 때는 질문과 가까운 `nprobe`개 칸만 뒤진다. 정답 이웃이 이웃 칸에 있으면 놓친다.
- **HNSW**: 벡터마다 이웃 `M`개를 잇는 다층 그래프를 만들고, 위층(듬성)에서 아래층(촘촘)으로 탐욕적으로 내려간다. `efSearch`는 검색 중 유지하는 후보 목록 크기다. train 단계는 없지만 add하면서 그래프를 만든다.
- **PQ(Product Quantization)**: 벡터를 `m`개 조각으로 나누고 조각마다 2^`nbits`개 대표값(코드북) 중 하나의 번호만 저장한다. d=128 float32(512바이트)가 m=16, nbits=8이면 16바이트가 된다. 거리는 근사값이 된다. 이 예제는 IVF와 묶은 `IndexIVFPQ`를 쓴다.

```mermaid
flowchart LR
    Q[질문 벡터] --> F[Flat: 전체 N개 비교]
    Q --> I[IVF: 가까운 칸 nprobe개 선택] --> IS[칸 안 벡터만 비교]
    Q --> H[HNSW: 그래프 위층 진입] --> HS[이웃 따라 탐욕 탐색, 후보 efSearch개]
    Q --> P[IVFPQ: 칸 nprobe개 선택] --> PS[PQ 코드로 근사 거리 계산]
```

## 실행
루트에서 실행한다(벤치마크 주제의 `bench_data.py`를 상대 경로로 import하기 때문).

```
PYTHONIOENCODING=utf-8 uv run python 03_database/01_index_algorithms/shared/main.py
N=10000 D=64 PYTHONIOENCODING=utf-8 uv run python 03_database/01_index_algorithms/shared/main.py
```

- 데이터: `03_database/08_vector_db_benchmark/shared/bench_data.py`의 `make_data` — 가우시안 군집 50개에서 뽑은 난수 벡터(시드 42), 정규화해 내적 = 코사인. 기본 N=50,000, d=128, 질문 200개. Ollama 임베딩은 쓰지 않는다.
- `D`는 PQ 조각 수 16으로 나누어떨어져야 한다.
- 저장 파일 없음(메모리 인덱스만).

## 구현 구성 (shared 단일 구현)
LangChain·LlamaIndex의 FAISS 통합은 이미 만든 인덱스를 벡터 저장소로 감쌀 뿐, 알고리즘은 FAISS가 수행한다. 그래서 이 주제는 FAISS를 직접 써서 알고리즘만 본다.

| 단계 | FAISS 클래스 | 바꿔 보는 파라미터 |
| --- | --- | --- |
| 1. 정답 | `IndexFlatIP` | - |
| 2. IVF | `IndexIVFFlat` (quantizer `IndexFlatIP`, nlist=256) | nprobe 1, 4, 16, 64 |
| 3. HNSW | `IndexHNSWFlat` (M=32, efConstruction=40) | efSearch 16, 64, 256 |
| 4. PQ | `IndexIVFPQ` (nlist=256, m=16, nbits=8) | nprobe 16 고정 |
| 5. 요약 | 생성 s, 질문당 ms, recall@10, 벡터당 바이트 표 | |

측정 방법:
- **recall@10** = 근사 top-10과 Flat top-10의 교집합 크기 / 10 의 평균.
- **질문당 ms** = 질문 200개를 한 번에 배치 검색한 시간 / 200. FAISS 기본 멀티스레드라 단건 지연이 아니라 배치 처리량 기준 평균이다. 예열(warm-up) 없이 한 번 잰 값이라 작은 차이는 잡음일 수 있다.
- **벡터당 바이트** = 이론값(Flat 4*d, PQ m*nbits/8)과 실측값(`faiss.serialize_index` 크기 / N)을 함께 본다. 실측에는 IVF의 벡터 ID(8B)와 칸 중심점, PQ 코드북, HNSW의 이웃 링크가 더해져 이론값보다 크다.

## 실행 결과
**실행 미검증.** 사용자 결정으로 main.py를 실행하지 않았다(py_compile, import, FAISS 클래스·속성 존재만 확인). 위 명령으로 직접 실행해 숫자를 확인한다.

일반적으로 알려진 경향(이 코드로 확인한 값이 아님):
- IVF: nprobe를 늘리면 recall이 오르고 검색 시간도 늘어난다. nprobe = nlist이면 Flat과 같아진다.
- HNSW: efSearch를 늘리면 recall이 오르고 느려진다. 같은 recall에서 검색이 빠른 편이지만 생성이 느리고 링크만큼 메모리가 는다.
- IVFPQ: 메모리가 크게 줄지만 근사 거리 때문에 같은 nprobe의 IVFFlat보다 recall이 낮다.

언제 무엇을 쓰나:
- **Flat**: 수만 개 이하, 또는 정확도가 꼭 필요할 때. 평가의 기준.
- **IVFFlat**: 생성이 빠르고 nprobe 하나로 속도와 정확도를 조절. 데이터 분포가 바뀌면 다시 train해야 한다.
- **HNSW**: 대부분의 벡터 DB 기본 인덱스. 메모리 여유가 있고 검색 지연이 중요할 때.
- **IVFPQ**: 수억 개 규모처럼 메모리가 병목일 때. 실전에서는 PQ로 후보를 넉넉히 뽑고 원본 벡터로 다시 정렬(re-rank)하는 경우가 많다.

## 더 공부할 것
- HNSW의 `M`, `efConstruction`을 바꿨을 때 생성 시간·메모리·recall 변화.
- `IndexHNSWPQ`, `IndexIVFPQ` + re-rank(`IndexRefineFlat`)처럼 압축과 그래프·재정렬을 조합하는 방식.
- 실제 임베딩(bge-m3, 1024차원)은 군집 구조가 난수와 달라 결과 경향이 바뀔 수 있다.
- 벡터 DB들이 이 알고리즘을 어떻게 기본값으로 노출하는지는 `03_database/08_vector_db_benchmark`에서 비교한다.
