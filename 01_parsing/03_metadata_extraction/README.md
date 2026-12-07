# 메타데이터 추출과 필터 검색

## 개념
메타데이터는 두 종류다. **자동 메타데이터**는 로더가 파일 바깥에서 아는 정보로, 경로·크기·쪽 번호 같은 것이다. **내용 메타데이터**는 본문을 읽어야 알 수 있는 정보로, 문서 종류·담당 부서·키워드 같은 것이며 LLM이 구조화 출력으로 뽑는다.
메타데이터는 임베딩하지 않고 문서 옆에 보관한다. 검색할 때는 조건(필터)으로 후보를 먼저 줄이고, 그 안에서만 유사도 top_k를 고른다. 질문 의도와 맞는 종류("보고서에서 찾아라")를 알면 의미만 비슷한 다른 종류 문서가 끼어드는 오답을 막을 수 있다.
필터 키로 쓸 필드는 값을 닫힌 집합(`Literal`)으로 두어야 한다. 자유 문자열은 같은 뜻도 다르게 써서 정확히 일치하는 필터가 맞지 않는다.

```mermaid
flowchart LR
  A[파일 4개] -->|로더| B[문서 + 자동 메타데이터]
  B -->|LLM 구조화 출력<br>DocMeta| C[문서 + 내용 메타데이터]
  C -->|본문만 임베딩| D[(메모리 벡터 저장소)]
  Q[질문] --> E{doc_type 필터}
  D --> E --> F[후보 안에서 top_k]
```

## 실행
```bash
PYTHONIOENCODING=utf-8 uv run python 01_parsing/03_metadata_extraction/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 01_parsing/03_metadata_extraction/llamaindex/main.py
```
Ollama(qwen3:8b, bge-m3)가 필요하다. 실행 시간은 LangChain 약 15초, LlamaIndex 약 1분이다. LlamaIndex 쪽은 다른 작업과 Ollama를 함께 쓰던 상태에서 쟀다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 로드 | `TextLoader`, `BSHTMLLoader`, `pymupdf4llm.to_markdown(page_chunks=True)` → `Document` | `SimpleDirectoryReader(input_files=..., file_extractor={".html": HTMLTagReader(tag="body"), ".pdf": pymupdf4llm.LlamaMarkdownReader()})` |
| 추출 스키마 | `DocMeta(BaseModel)` (같은 정의) | `DocMeta(BaseModel)` (같은 정의) |
| 구조화 호출 | `llm.with_structured_output(DocMeta).invoke(...)` | `llm.astructured_predict(DocMeta, PromptTemplate, text=...)` |
| 메타데이터 합치기 | for 문 + `doc.metadata.update(meta.model_dump())` | `DocMetaExtractor(BaseExtractor)`의 `aextract()`가 dict 목록을 돌려주면 `IngestionPipeline(transformations=[추출기])`가 합침 |
| 저장소 | `InMemoryVectorStore.from_documents` (본문만 임베딩이 기본) | `VectorStoreIndex(nodes)` + `excluded_embed_metadata_keys = list(metadata)` |
| 필터 | `similarity_search_with_score(q, k, filter=lambda d: ...)` | `as_retriever(filters=MetadataFilters(filters=[MetadataFilter(key, value)]))` |
| LLM 설정 | `ChatOllama(temperature=0, reasoning=False, num_predict=512)` | `Ollama(temperature=0, thinking=False, additional_kwargs={"num_predict": 512})` |

### 설계 차이
- **추출을 어디에 두는가.** LangChain에는 "메타데이터 추출 단계"라는 추상화가 없다. 구조화 출력 Runnable을 문서마다 부르고 결과를 dict에 얹는 일반 파이썬 코드로 끝난다. LlamaIndex는 추출을 노드 변환(`TransformComponent`)의 한 종류인 Extractor로 본다. 그래서 분할기·임베딩과 같은 `IngestionPipeline` 줄에 끼울 수 있다. 내장 `KeywordExtractor`, `TitleExtractor` 등은 자유 텍스트 값 하나를 돌려준다. 여러 필드를 정해진 타입으로 받으려면 이번처럼 `BaseExtractor`를 직접 상속한다.
- **메타데이터와 임베딩의 기본값이 반대다.** LangChain `InMemoryVectorStore`는 `page_content`만 임베딩한다. LlamaIndex는 기본으로 metadata를 "key: value" 줄로 본문 앞에 붙여 임베딩하므로, "메타데이터는 필터용"으로 쓰려면 `excluded_embed_metadata_keys`로 직접 빼야 한다.
- **필터를 표현하는 방식.** LangChain 메모리 저장소의 필터는 `Document -> bool` 함수라 무엇이든 쓸 수 있지만, 벡터 DB로 옮기면 DB마다 형식이 바뀐다. LlamaIndex는 `MetadataFilters`라는 선언형 객체를 쓰고, 벡터 저장소 구현이 이것을 각 DB의 쿼리로 바꾼다.
- **구조화 출력의 실제 경로는 같다.** 두 쪽 모두 Pydantic 스키마를 JSON 스키마로 바꿔 Ollama `format`에 넘긴다(LangChain 기본 `method="json_schema"`, LlamaIndex `structured_predict`). 그래서 아래 "개수 제약" 문제도 두 쪽에서 똑같이 생겼다.

### 실행 결과 비교
추출 프롬프트, 본문 앞 1500자, keywords `[:3]` 자르기, num_predict=512를 두 구현이 똑같이 맞춘 상태에서 실행했다.

| 문서 | doc_type (LC / LI) | department (LC / LI) |
| --- | --- | --- |
| remote_work_policy.txt | 정책 / 정책 | HR / HR |
| onboarding_guide.md | 가이드 / 가이드 | HR/IT / HR / IT / 플랫폼 |
| benefits_faq.html | FAQ / FAQ | 인사 / 인사 |
| q3_report.pdf | 보고서 / 보고서 | 한빛클라우드 / 한빛클라우드 |

| 질문 (필터) | 필터 없음 1위, 2위 (LC) | 필터 없음 1위, 2위 (LI) | 필터 결과 |
| --- | --- | --- | --- |
| 회사에서 지원하는 돈은 얼마인가? (FAQ) | html 0.5556, md 0.5358 | html 0.5531, md 0.5358 | html 1개만 남음 |
| 매출은 얼마나 늘었나? (보고서) | pdf 0.5743, html 0.4088 | pdf 0.5692, html 0.4083 | pdf 1개만 남음 |
| 첫날 어디로 가야 하나? (가이드) | md 0.5018, txt 0.3613 | md 0.5018, txt 0.3613 | md 1개만 남음 |

실행에서 확인한 점은 다음과 같다.
- **doc_type은 모두 맞았지만 department는 제각각이다.** `Literal`로 닫은 doc_type은 두 구현, 모든 실행에서 기대값과 같았다. 자유 문자열인 department는 `HR`, `HR/IT`, `인사`처럼 표기가 다르다. pdf에서는 부서가 아니라 회사명(`한빛클라우드`)이 나왔고, "문서에 없으면 미상" 규칙도 지켜지지 않았다. 입력이 같은 md에서도 실행에 따라 `HR/IT`와 `HR / IT / 플랫폼`으로 달라졌다. 이 값으로는 `department == "인사팀"` 같은 정확 일치 필터를 걸 수 없다. 필터에 쓸 필드는 값을 `Literal`로 닫아야 한다.
- **description은 개수를 강제하지 않는다.** 처음에는 프롬프트에 개수를 적지 않았다. 그러자 "핵심 키워드 3개"라는 description이 있었는데도 두 구현 모두 keywords를 수십 개 나열하거나 같은 단어를 반복했다(작성자 노트 기록). LlamaIndex에서는 한 요청이 수 분 걸리다 타임아웃이 났다. JSON 스키마 강제는 "문자열 배열"이라는 형식만 지키고 개수는 막지 않는다. 그래서 프롬프트에 "정확히 3개"를 쓰고, 코드에서 `[:3]`으로 자르고, `num_predict`로 출력 길이에 상한을 두었다. pdf keywords는 실행마다 바뀌었다.
- **이 데이터에서는 필터 효과가 2위 제거로만 보인다.** 세 질문 모두 필터 없이도 1위가 정답이었다. doc_type마다 문서가 하나라 top_k=2여도 필터 결과는 1개뿐이다. Q1은 1위 FAQ와 2위 가이드의 점수 차이가 0.02 안팎이라, 문서가 늘면 순위가 뒤집힐 수 있다. 필터를 걸어도 남은 문서의 점수는 같다. 필터는 점수를 바꾸지 않고 후보만 줄인다.
- **점수 차이의 원인은 로더가 만든 본문이다.** md와 txt는 입력이 같아 점수도 같다.
  - html: LangChain `BSHTMLLoader`는 head의 `<title>`("복리후생 FAQ")과 빈 줄까지 본문에 넣는다(286자). LlamaIndex `HTMLTagReader(tag="body")`는 body만 읽는다(267자). nav와 footer는 두 쪽 모두에 있다.
  - pdf: 같은 pymupdf4llm이라도 `to_markdown(page_chunks=True)`(627자)와 `LlamaMarkdownReader`(649자)가 표 셀 경계와 줄바꿈을 다르게 낸다.

## 더 공부할 것
- department를 `Literal["인사팀", "재무팀", ...]`으로 닫고 다시 추출해 필터 키로 쓸 수 있는지 본다.
- 같은 doc_type 문서가 여러 개인 데이터로 필터 효과를 다시 확인한다. 1위가 뒤집히는 사례를 만든다.
- LLM이 질문에서 필터 조건을 직접 뽑는 self-query(LangChain `SelfQueryRetriever`, LlamaIndex `VectorIndexAutoRetriever`)를 다룬다.
- 청킹과 함께 쓸 때 추출을 문서 단위로 할지 청크 단위로 할지 정한다. LlamaIndex 파이프라인에서는 [분할기, 추출기] 순서가 이것을 결정한다.
- 실무에서는 벡터 DB마다 지원하는 필터 연산자가 다르다(03_database 파트).
