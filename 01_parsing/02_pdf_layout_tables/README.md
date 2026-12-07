# 02_pdf_layout_tables: PDF 레이아웃·표 파싱

## 개념
PDF에는 "표"라는 객체가 없다. 글자 조각과 선을 좌표에 그려 둔 것뿐이다. 그래서 평문 추출(PyMuPDF `get_text`)은 표를 셀 단위 줄로 풀어 놓고, 행·열 관계가 사라진다.
레이아웃 인식 파서는 좌표·글꼴·선에서 제목과 표를 다시 짜 맞춰 마크다운으로 내보낸다. 이 주제에서는 두 가지를 비교한다.
- **pymupdf4llm**: 글자 크기와 선 위치에 규칙을 적용한다. 모델이 없어 빠르고 가볍다. 대신 열 경계를 추정하다 틀리기 쉽다.
- **docling**: 레이아웃 감지 모델과 표 구조 모델(TableFormer)을 쓴다. 무겁다(첫 실행 때 HuggingFace에서 모델을 수백 MB 내려받는다). 대신 머리글·바닥글까지 분류해 뺀다.

핵심 교훈은 **레이아웃 모델도 시각 단서에 기댄다**는 것이다. 내용은 같고 표 테두리만 다른 PDF 두 개로 실험했다. 테두리가 없는 `q3_report.pdf`(선 0개)에서 docling은 표를 0개 찾았다. 테두리가 있는 `q3_report_ruled.pdf`에서는 표 2개를 정확한 마크다운 표로 살렸다. 어떤 파서도 모든 PDF에서 이기지 않는다. 그래서 파서를 고르기 전에 실제 문서로 결과를 눈으로 확인해야 한다.

```mermaid
flowchart LR
    P[PDF] --> A[평문 get_text]
    P --> B[pymupdf4llm 규칙 기반]
    P --> C[docling 레이아웃·표 모델]
    A --> T{표가 행 단위로 살아 있나?}
    B --> T
    C --> T
    T --> L[전체 텍스트를 컨텍스트로 LLM 표 질문]
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 01_parsing/02_pdf_layout_tables/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 01_parsing/02_pdf_layout_tables/llamaindex/main.py
```
- 입력: `data/parsing/q3_report.pdf`(괘선 없음), `data/pdf_tables/q3_report_ruled.pdf`(괘선 있음)
- Ollama(`LLM_MODEL`, 기본 qwen3:8b)가 필요하다. docling은 첫 실행 때 모델을 내려받아 몇 분 걸린다.
- docling 로그가 stderr로 많이 나온다. 결과만 보려면 `2>/dev/null`을 붙인다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 평문 | `PyMuPDFLoader(path).load()` | `PyMuPDFReader().load_data(path)` |
| pymupdf4llm | `pymupdf4llm.to_markdown()` 결과를 `Document`로 직접 감쌈 | `pymupdf4llm.LlamaMarkdownReader().load_data(path)` |
| docling 변환기 | `DocumentConverter` + `PdfPipelineOptions(do_ocr=False, do_table_structure=True)` (두 구현 공통) | 같음 |
| docling 로더 | `DoclingLoader(path, converter=..., export_type=ExportType.MARKDOWN)` | `DoclingReader(export_type=DoclingReader.ExportType.MARKDOWN, doc_converter=...)` |
| docling 표 수 | `MetaExtractor` 상속 → `len(dl_doc.tables)`를 metadata에 넣음 | 마크다운 표 구분선 줄 수를 셈(`count_md_tables`) |
| LLM 호출 | `PromptTemplate \| ChatOllama(reasoning=False) \| StrOutputParser()` | `PromptTemplate.format()` → `Ollama(thinking=False).complete()` |
| timeout 900초 | `client_kwargs={"timeout": 900}` | `request_timeout=900.0` |

### 설계 차이
- **pymupdf4llm을 붙이는 쪽이 다르다.** pymupdf4llm은 LlamaIndex용 리더(`LlamaMarkdownReader`)를 직접 제공하지만 LangChain용 로더는 없다. 그래서 LangChain 쪽은 문자열을 받아 `Document`로 직접 감싼다. LangChain의 `Document`는 그냥 데이터 객체라서 어떤 파서 결과든 몇 줄이면 로더처럼 쓸 수 있다.
- **변환 결과(DoclingDocument)를 어디까지 보여 주는가.** 두 통합 모두 마크다운 문자열만 돌려주고 docling의 구조 객체는 버린다. LangChain `DoclingLoader`는 `meta_extractor` 훅을 열어 두어, 변환된 문서에서 원하는 값(여기서는 표 수)을 metadata로 꺼낼 수 있다. LlamaIndex `DoclingReader`에는 그런 훅이 없다. 그래서 결과 마크다운을 다시 읽어 셌다. 확장 지점이 로더 안에 있느냐, 결과를 후처리하느냐의 차이다. 이 실행에서는 두 방식의 값이 같았다(0개, 2개).
- **변환기 주입 방식은 같다.** 두 통합 모두 docling `DocumentConverter`를 그대로 받는다(LC `converter`, LI `doc_converter` 필드). 파이프라인 설정은 docling이 맡고, 라이브러리는 그 결과를 자기 Document 형식으로 옮기기만 한다. 그래서 파싱 품질은 라이브러리가 아니라 파서가 정한다.
- **LLM 연결:** LangChain은 LCEL 파이프로 템플릿, 모델, 문자열 파서를 잇는다. LlamaIndex는 템플릿을 채운 뒤 `llm.complete`를 직접 부른다. 추론 끄기 인자 이름(`reasoning`/`thinking`)과 timeout 인자 위치(`client_kwargs`/`request_timeout`)도 다르다.

### 실행 결과 비교
> 검토자는 실행하지 않았다(사용자 지시로 실행 검증 중단). 아래 값은 **작성자 실행 기록**(구현 노트의 수정 이력)에서 가져왔다. 시간은 docling 모델을 캐시한 뒤 잰 값이다. 같은 시각에 다른 작업이 CPU와 Ollama를 함께 써서 시간은 참고용으로만 본다.

| PDF | 파서 | 표 보존 | 머리글·바닥글 남음 | 시간(초) LC / LI | Q1 LC / LI | Q2 LC / LI | docling 표 수 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 괘선 없음 | 평문 | False | True | 0.06 / 0.04 | O / O | O / O | - |
| 괘선 없음 | pymupdf4llm | True | True | 1.76 / 1.43 | O / O | O / O | - |
| 괘선 없음 | docling | False | False | 8.06 / 11.26 | X / X | O / O | 0 |
| 괘선 있음 | 평문 | False | True | 0.03 / 0.03 | O / O | O / O | - |
| 괘선 있음 | pymupdf4llm | True | True | 0.68 / 0.58 | O / O | O / O | - |
| 괘선 있음 | docling | True | False | 5.29 / 3.00 | O / O | O / O | 2 |

- **두 구현의 판정값이 모두 같다.** 결과를 정하는 것은 라이브러리가 아니라 파서와 PDF다.
- **docling은 테두리에 따라 결과가 갈린다.** 괘선이 없으면 표 영역을 table로 분류하지 못한다. 셀은 열 순서가 섞인 text 항목으로 흩어진다("관리형 DB 188" / "455" / "+10.4%" / "251"). 그 결과 두 구현 모두 Q1에서 3분기 매출을 455(컴퓨팅 부문 값)로 잘못 답했다. 괘선이 있으면 열이 정확한 마크다운 표 2개를 만들어 Q1이 정답으로 바뀐다. docling은 두 PDF 모두에서 머리글·바닥글을 page_header/footer로 분류해 뺀다. 표 보존과 잡음 제거를 함께 해낸 조합은 "괘선 있음 + docling" 하나뿐이다.
- **pymupdf4llm은 행을 지키지만 열 경계가 불안하다.** 괘선이 없으면 머리행이 `2분기 (억|원)`, `부문<br>2분기`처럼 잘못 나뉜다. 그래도 `|관리형 DB|188|251|+33.5%|`처럼 행 값은 한 줄에 모인다. 바닥글은 빠졌지만 머리글 "대외비"는 남았다. 괘선이 있는 PDF에서는 두 노트의 관찰이 다르다. LC(`to_markdown`)는 "(억 원)"이 별도 열로 쪼개졌다고 하고, LI(`LlamaMarkdownReader`)는 머리행이 바르게 나왔다고 한다. 원인은 확인하지 못했다(진입점의 기본 인자 차이로 추정).
- **평문은 선을 무시한다.** 두 PDF에서 같은 결과(LI 기준 555자)를 낸다. 셀이 한 줄씩 풀리지만 행 순서가 유지된다. 1쪽짜리 짧은 문서라 qwen3:8b는 순서만 보고 Q1·Q2를 모두 맞혔다. 따라서 "표 구조가 없으면 LLM이 틀린다"는 이 데이터의 평문에서는 재현되지 않았다. 대신 **셀 순서가 섞인** docling(괘선 없음)에서 재현됐다. 구조가 없는 것보다 순서가 틀린 것이 더 해롭다.
- **시간:** 평문이 수십 ms로 가장 빠르고, pymupdf4llm은 1초 안팎, docling은 수 초다. docling의 첫 실행은 약 250~270초였다. 레이아웃·표 모델을 내려받는 시간이 들어 있다. 변환기를 재사용해서 두 번째 PDF의 docling 시간(LI 3.00초)이 실제 변환 비용에 더 가깝다.

## 더 공부할 것
- 테두리 없는 표: docling 레이아웃 모델·TableFormer 모드(accurate/fast)를 바꾸거나, pymupdf4llm의 표 감지 전략을 바꿔 보며 괘선 없는 표를 살릴 수 있는지 확인한다.
- 문서가 길어지면 평문 파서도 질문에 틀리기 시작한다. 청킹(`02_chunking`) 단계에서 표가 중간에 잘리면 같은 문제가 다시 생긴다. 표 단위로 자르는 전략을 확인한다.
- 머리글·바닥글은 docling만 자동으로 뺐다. 다른 파서를 쓰면 쪽마다 반복되는 줄을 지우는 후처리가 필요하다.
- 실무 주의: docling은 모델 다운로드와 로딩 비용이 크다. 변환기를 한 번 만들어 재사용하고, 디지털 PDF는 OCR을 끈다. 스캔 PDF라면 OCR을 켜야 한다.
