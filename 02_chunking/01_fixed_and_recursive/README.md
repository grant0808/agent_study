# 고정 길이 분할 vs 재귀 분할

## 개념
RAG는 문서를 청크로 나눠 검색한다. 나누는 방식에 따라 검색 품질이 달라진다.

- **고정 길이 분할**은 N글자(또는 N토큰)마다 자른다. 구현은 단순하지만 문장·단어 중간에서도 잘린다.
- **재귀 분할**은 큰 의미 단위부터 구분자를 시도한다(절 > 문단 > 줄 > 문장 > 단어 > 글자). 조각이 아직 크면 다음 구분자로 다시 쪼개므로 경계가 잘 지켜진다.
- **overlap**은 이웃 청크가 일부를 겹쳐 갖게 한다. 경계에서 잘린 문맥을 이어 주지만, 같은 글자가 두 번 저장되어 저장량과 청크 수가 늘어난다.
- **크기 단위**는 라이브러리마다 기본값이 다르다. LangChain splitter는 글자 수(`len`)로, LlamaIndex 분할기는 토큰 수(tiktoken cl100k_base)로 잰다. 같은 `chunk_size=300`이어도 실제 청크 크기가 다르다.

```mermaid
flowchart LR
    A[원문] --> B{조각이 chunk_size 이하?}
    B -- 예 --> C[청크로 합치기]
    B -- 아니오 --> D[다음 구분자로 다시 쪼개기<br/>절 → 문단 → 줄 → 문장 → 단어 → 글자]
    D --> B
    C --> E[overlap만큼 앞 청크 끝을 다음 청크 앞에 붙이기]
```

입력: `data/chunking/it_security_handbook.md`(한국어 정보보안 핸드북, 약 1,756자, `##` 절 6개)

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 02_chunking/01_fixed_and_recursive/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 02_chunking/01_fixed_and_recursive/llamaindex/main.py
```
LLM·임베딩을 쓰지 않으므로 Ollama가 없어도 실행된다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 입력 단위 | `create_documents([text])` → `Document` | `Document` → `get_nodes_from_documents()` → Node |
| 1. 고정 길이 300 | `CharacterTextSplitter(separator="")` | `TokenTextSplitter(separator="\x00", backup_separators=[], keep_whitespaces=True, tokenizer=list)` |
| 2. 재귀 300 | `RecursiveCharacterTextSplitter(separators=["\n## ", "\n\n", "\n", ". ", " ", ""])` | `SentenceSplitter(paragraph_separator="\n\n", tokenizer=list)` |
| 3. overlap 50 | `chunk_overlap=50` | `chunk_overlap=50` |
| 5. 토큰 단위 | `RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name="cl100k_base")` | `SentenceSplitter`, tokenizer 생략(기본 cl100k_base) |
| 원문 위치 메타데이터 | `add_start_index=True` → `start_index` | Node의 `start_char_idx` / `end_char_idx`(기본 제공) |

### 설계 차이
- **구분자를 누가 정하는가.** LangChain `RecursiveCharacterTextSplitter`는 구분자 목록을 사용자가 정한다. 그래서 `"\n## "`을 맨 앞에 두면 마크다운 절을 최우선 경계로 쓸 수 있다. LlamaIndex `SentenceSplitter`는 문단 → 문장(punkt) → 쉼표 등(정규식) → 단어 → 글자 순서가 정해져 있고, 바꿀 수 있는 것은 문단 구분자 정도다. `##` 절 단위로 나누려면 `MarkdownNodeParser` 같은 다른 NodeParser를 써야 한다. 범용 분할기 하나를 설정으로 조절하는 LangChain과, 문서 구조마다 전용 NodeParser를 두는 LlamaIndex의 차이다.
- **크기를 재는 함수.** LangChain은 `length_function`(기본 `len`)으로 재고, `from_tiktoken_encoder`를 쓰면 토큰 기준으로 바뀐다. LlamaIndex는 `tokenizer`(기본 tiktoken)로 재고, `tokenizer=list`를 주면 "글자 1개 = 토큰 1개"가 되어 글자 기준이 된다. 같은 개념을 서로 반대쪽 기본값에서 출발해 표현한다.
- **metadata가 크기에 미치는 영향.** LlamaIndex Node는 metadata를 본문 앞에 붙여 임베딩·LLM에 넘길 수 있다. 그래서 분할기가 metadata 문자열 길이만큼 chunk_size를 줄인다. 이 구현은 `file_name`을 `excluded_embed_metadata_keys`·`excluded_llm_metadata_keys`에 넣어 이 효과를 없앴다. 또 `TokenTextSplitter`는 metadata가 비어 있어도 서식용 2토큰을 늘 예약하므로, 고정 길이 청크의 실제 최대 크기는 298글자다. LangChain `Document`의 metadata는 크기 계산과 무관하다.
- **고정 길이 분할 방법.** LangChain은 `separator=""`로 글자 단위 분할을 바로 표현한다. LlamaIndex는 빈 separator를 받지 않는다(`ValueError: empty separator`). 그래서 원문에 없는 `"\x00"`을 구분자로 주고 backup 구분자를 비워, 마지막 단계인 글자 분할로 넘어가게 했다.
- **공백 처리.** LangChain은 기본 `strip_whitespace=True`라 청크 앞뒤 줄바꿈을 지운다. LlamaIndex 고정 길이 단계는 `keep_whitespaces=True`로 공백을 남긴다(재귀 단계 `SentenceSplitter`는 앞뒤 공백을 지운다). 그래서 고정 길이 단계의 "문장 중간 끊김" 수는 두 라이브러리 사이에서 그대로 비교할 수 없다. LlamaIndex 쪽만 `\n`으로 끝나는 청크가 생겨 "경계에서 끝남"으로 세어질 수 있다.

### 실행 결과 비교
**실행 미검증.** 사용자 결정(실행 금지 모드)으로 두 main.py를 실행하지 않았다. 확인한 것은 `py_compile`, import, 짧은 합성 문자열로 분할기 동작을 시험한 것까지다. 청크 수, 평균·최대 글자 수, 끊김 수, overlap 비율, 원문 토큰 수는 위 실행 명령으로 직접 확인한다.

결과를 볼 때 확인할 점:
- 1단계와 2단계의 "중간 끊김" 수 차이: 재귀 분할이 경계를 얼마나 지키는가.
- 3단계의 "글자 합 / 원문" 비율: overlap 0이면 1 근처(strip 때문에 조금 작을 수 있음), overlap 50이면 1보다 커진다.
- 5단계의 글자당 토큰 비율: 1보다 작으면 토큰 300개 청크가 글자 300개 청크보다 길어지고, 1보다 크면 짧아진다.
- LangChain은 `##` 절 경계에서 청크가 시작하는지, LlamaIndex는 절이 청크 중간에 섞이는지.

## 더 공부할 것
- 구조 기반 분할: LangChain `MarkdownHeaderTextSplitter`, LlamaIndex `MarkdownNodeParser`. 절 제목을 metadata로 남길 수 있다.
- 의미 기반 분할(SemanticChunker, `SemanticSplitterNodeParser`): 임베딩 유사도로 경계를 정한다.
- 실무에서는 chunk_size를 임베딩 모델의 토큰 한도에 맞춰 정하므로, 단위(글자/토큰)와 토크나이저(cl100k_base와 임베딩 모델 자체 토크나이저의 차이)를 함께 확인한다.
- LangChain `keep_separator`(`True`=앞에 붙임, `"end"`=뒤에 붙임)가 청크 끝 문자에 주는 영향.
