# 의미 기반 분할(Semantic Chunking)

## 개념
고정·재귀 분할은 글자 수로 자른다. 의미 분할은 **주제가 바뀌는 곳**에서 자른다.

1. 원문을 문장으로 나눈다.
2. 문장마다 앞뒤 `buffer_size`개 문장을 붙인 묶음을 임베딩한다. 짧은 문장 하나 때문에 거리가 튀는 것을 줄이려는 것이다.
3. 이웃한 묶음 사이 코사인 거리(1 - 유사도)를 계산한다.
4. 모든 거리 가운데 N번째 백분위수를 임계값으로 삼고, 그보다 큰 거리가 나온 자리에서 자른다.

백분위수가 낮을수록 자르는 곳이 많아 청크가 많고 작아진다. 높을수록 "아주 큰 전환"에서만 잘라 청크가 적고 커진다. 크기 제한이 없으므로 청크 길이가 들쭉날쭉해지고, 문장 임베딩을 계산하는 비용이 든다. 주제가 뚜렷하게 바뀌는 긴 문서에서 쓸모가 있다. 이미 `##` 제목 같은 구조가 있는 문서라면 구조 기반 분할과 비교해 보고 고른다.

```mermaid
flowchart LR
    A[원문] --> B[정규식으로 문장 분리]
    B --> C[문장 + 앞뒤 buffer_size 문장 임베딩]
    C --> D[이웃 묶음 사이 코사인 거리]
    D --> E{거리 > N 백분위수?}
    E -- 예 --> F[여기서 자름]
    E -- 아니오 --> G[같은 청크에 이어 붙임]
```

입력: `data/chunking/it_security_handbook.md`(한국어 정보보안 핸드북, 1,756자, `##` 절 6개). 임베딩: Ollama `bge-m3`.

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 02_chunking/02_semantic/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 02_chunking/02_semantic/llamaindex/main.py
```
Ollama가 켜져 있고 `bge-m3`가 받아져 있어야 한다. 백분위수마다 문장 임베딩을 다시 계산한다(두 라이브러리 모두 거리 목록을 재사용하는 API가 없다).

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 임베딩 모델 | `OllamaEmbeddings(model="bge-m3")` | `OllamaEmbedding(model_name="bge-m3")`, `Settings.llm = None` |
| 의미 분할기 | `SemanticChunker(embeddings, buffer_size=1, breakpoint_threshold_type="percentile", breakpoint_threshold_amount=p)` | `SemanticSplitterNodeParser.from_defaults(embed_model=..., buffer_size=1, breakpoint_percentile_threshold=p)` |
| 문장 분리 | `sentence_split_regex=r"(?<=[.?!])\s+"`(기본값과 같음) | `sentence_splitter=split_korean_sentences`(같은 정규식, 문장마다 공백 1개 덧붙임) |
| 실행 | `create_documents([text], metadatas=...)` → `Document` | `get_nodes_from_documents([doc])` → Node |
| 재귀 기준선(300자) | `RecursiveCharacterTextSplitter(separators=["\n## ", "\n\n", "\n", ". ", " ", ""])` | `SentenceSplitter(paragraph_separator="\n\n", tokenizer=list)` |
| 길이 편차 | `statistics.pstdev` | `statistics.pstdev` |

### 설계 차이
- **같은 알고리즘, 다른 설정 이름.** 두 분할기는 문장 묶음 임베딩, 코사인 거리, `np.percentile` 임계값, `>` 비교로 자르는 같은 알고리즘이다(LangChain 소스는 Greg Kamradt의 노트북을 출처로 적어 둔다). LangChain은 `breakpoint_threshold_type`으로 percentile, standard_deviation, interquartile, gradient 중 하나를 고르고 `breakpoint_threshold_amount`로 값을 준다. LlamaIndex는 백분위수 하나만 `breakpoint_percentile_threshold`로 받는다.
- **문장 분리를 무엇으로 바꾸는가.** LangChain은 정규식 문자열(`sentence_split_regex`)을 받고 기본값이 이미 `r"(?<=[.?!])\s+"`다. LlamaIndex는 함수(`sentence_splitter: Callable[[str], list[str]]`)를 받고, 기본값은 NLTK punkt(영어 학습) 기반 `split_by_sentence_tokenizer`다. 한국어에서 두 구현의 문장 단위를 같게 하려면 LlamaIndex 쪽에 같은 정규식으로 만든 함수를 넘겨야 한다.
- **문장을 다시 잇는 방식.** LangChain은 `" ".join`, LlamaIndex는 `"".join`으로 문장을 잇는다. `re.split`은 구분 공백을 버리므로 LlamaIndex 구현은 문장마다 공백 하나를 덧붙여 LangChain과 같은 청크 텍스트가 되게 했다. 두 쪽 모두 원문의 `\n\n`이 공백 하나로 바뀌므로, 청크 텍스트로 원문 위치를 찾는 `add_start_index`는 믿을 수 없다(LangChain 구현은 쓰지 않았다).
- **빈 문장 처리.** `SemanticChunker`는 `re.split` 결과의 빈 문자열을 거르지 않는다. 원문이 `다.\n`으로 끝나면 끝에 빈 문장이 하나 생겨 거리 분포가 하나 늘어난다. LangChain 구현은 원문을 `strip()`해서 막았고, LlamaIndex 구현은 분리 함수에서 빈 문장을 거른다. 그래서 두 쪽 모두 문장 43개, 인접 거리 42개다(임베딩 없이 확인).
- **크기 단위와 메타데이터.** 재귀 기준선에서 LlamaIndex `SentenceSplitter`는 기본 단위가 토큰이라 `tokenizer=list`로 글자 단위로 맞췄다. 또 메타데이터 문자열 길이만큼 `chunk_size`를 줄이므로 `excluded_embed_metadata_keys`/`excluded_llm_metadata_keys`로 `source`를 뺐다. 빼지 않으면 같은 300이어도 10청크, 최대 252자가 된다(빼면 8청크, 최대 296자). 반면 의미 분할은 문장 묶음 텍스트만 임베딩하므로 메타데이터의 영향을 받지 않는다.

### 학습 포인트
- **"## 1."이 제목 이름과 떨어진다.** 정규식 `(?<=[.?!])\s+`는 제목 번호 `1.` 뒤의 공백에서도 자른다. 첫 문장은 `"# 한빛클라우드 정보보안 핸드북\n\n## 1."`이 되고, `## 2.`~`## 6.`은 각각 독립 문장이 된다. 그래서 첫 제목은 청크 시작이 될 수 없어 의미 분할의 제목 적중은 최대 5/6이다. 경계가 `## 2.`와 제목 이름 사이에 생기면 앞 청크가 `## 2.`로 끝나는 일도 생긴다. 마크다운 문서라면 제목 줄을 먼저 떼어 내는 전처리(또는 구조 기반 분할 후 의미 분할)가 필요하다.
- **재귀 기준선에서 `##`로 시작하는 청크는 LangChain 6개, LlamaIndex 0개다**(임베딩 없이 확인한 값). LangChain은 구분자 목록 맨 앞에 `"\n## "`을 두어 절 경계를 가장 먼저 쓴다. LlamaIndex `SentenceSplitter`는 문단 → 문장 → 단어 순서가 정해져 있고 `##`를 따로 우선하지 않는다. 그래서 300자에 들어가는 한 짧은 제목 문단을 앞 청크 끝에 붙인다(예: 한 청크가 `"...울 수 있다.⏎⏎## 4. 데이터 등급과 취급"`으로 끝난다). 같은 "재귀 분할"이라도 구분자를 사용자가 정하는 범용 분할기(LangChain)와 순서가 고정된 문장 분할기(LlamaIndex)는 절 경계를 다르게 지킨다. LlamaIndex에서 절 단위로 나누려면 `MarkdownNodeParser`를 써야 한다.
- **절 경계 지표의 한계.** "청크 시작이 `## `인 비율"은 청크 수가 늘면 분모가 커져 낮아진다. 그래서 두 구현 모두 "제목 6개 중 몇 개가 청크 시작인가"(적중)도 함께 출력한다.

### 실행 결과 비교
**실행 미검증.** 사용자 결정으로 main.py를 실행하지 않았고 Ollama 임베딩도 부르지 않았다. 확인한 것은 py_compile, import, 임베딩 없는 부분(문장 분리 결과, 재귀 기준선 청크)뿐이다. 백분위수별 청크 수, 글자 수, 표준편차, 절 경계 일치율은 위 실행 명령으로 직접 확인한다. 볼 점은 아래와 같다.
- 백분위수가 80 → 99로 올라갈 때 청크 수가 줄고 최대 길이가 커지는가.
- 의미 분할의 표준편차가 재귀 분할(크기 상한 300)보다 큰가.
- 두 라이브러리의 의미 분할 결과가 같은가. 알고리즘과 문장 단위가 같으므로 거의 같아야 한다. 다르다면 임베딩 입력 끝의 공백 1자 차이(LlamaIndex 쪽 문장 끝 공백)나 임베딩 호출 방식 차이를 의심한다.

## 더 공부할 것
- `03_parent_child`, `04_sentence_window`: 검색 단위와 LLM에 넘기는 문맥 단위를 나누는 방법.
- LangChain `breakpoint_threshold_type`의 다른 방식(standard_deviation, interquartile, gradient)과 `min_chunk_size`.
- 실무 주의: 의미 분할은 크기 상한이 없어 임베딩 모델의 입력 한도를 넘는 청크가 생길 수 있다. 큰 청크는 재귀 분할로 다시 나누는 2단계 구성을 고려한다. 문서가 커지면 문장 임베딩 비용도 커진다.
