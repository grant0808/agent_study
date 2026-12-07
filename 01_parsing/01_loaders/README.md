# 01_loaders — 문서 로더

## 개념
RAG의 첫 단계는 파일을 "텍스트 + 메타데이터" 객체로 바꾸는 일이다. 파일 형식마다 읽는 방법이 달라 로더(LangChain)·리더(LlamaIndex)가 형식별로 따로 있다.
로더는 세 가지를 정한다. 첫째, 문서를 어떤 단위로 나누는가(파일 1개, PDF 1쪽, 마크다운 제목 1개). 둘째, 어떤 메타데이터를 붙이는가(경로, 쪽 번호, 제목). 셋째, 원문의 무엇을 버리는가(HTML 태그, script).
로더는 "본문만 골라내는" 일은 거의 하지 않는다. HTML의 nav·footer, PDF의 머리글·바닥글은 그대로 남고, PDF 표는 칸 구분 없이 평문으로 풀린다. 이 잡음이 뒤 단계(청킹·검색)로 그대로 흘러가므로 로더 결과를 눈으로 확인하는 습관이 필요하다. 표 문제는 다음 주제 `02_pdf_layout_tables`에서 다룬다.

```mermaid
flowchart LR
    F[파일 txt/md/html/pdf] --> L{확장자별 로더}
    L --> D["Document(text + metadata)"]
    D --> N[잡음·표 구조 깨짐 확인]
    N --> C[다음: 청킹·인덱싱]
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 01_parsing/01_loaders/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 01_parsing/01_loaders/llamaindex/main.py
```
Ollama는 필요 없다. 입력은 `data/parsing/`의 파일 4개다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 문서 객체 | `Document` (`page_content`, `metadata`) | `Document` (`text`, `metadata`) |
| txt | `TextLoader(encoding="utf-8")` | `SimpleDirectoryReader(input_files=[...])` |
| md | `TextLoader(encoding="utf-8")` | `MarkdownReader` |
| html | `BSHTMLLoader(open_encoding="utf-8")` | `HTMLTagReader(tag="body")` |
| pdf (pypdf) | `PyPDFLoader` | `PDFReader` |
| pdf (PyMuPDF) | `PyMuPDFLoader` | `PyMuPDFReader` |
| 폴더 한 번에 | 확장자마다 `DirectoryLoader(glob=..., loader_cls=...)` 하나씩 만들어 합침 | `SimpleDirectoryReader(dir, file_extractor={".md": ..., ".html": ...})` 하나 |
| 호출 | `loader.load()` | `reader.load_data(path)` |

### 설계 차이
- **로더 하나 = 파일 형식 하나 vs 진입점 하나 + 확장자 사전.** LangChain의 `DirectoryLoader`는 `loader_cls`를 하나만 받는다. 형식이 섞인 폴더는 glob이 다른 `DirectoryLoader`를 여러 개 만들어 결과를 합친다. LlamaIndex의 `SimpleDirectoryReader`는 확장자 → 리더 사전을 안에 들고 있다(.pdf → `PDFReader` 등). `file_extractor`로 넘긴 항목이 기본값을 덮어쓴다. 사전에 없는 확장자(.txt, .md, .html)는 텍스트로 통째로 읽는다. 그래서 `file_extractor` 없이 HTML을 읽으면 태그와 `<script>`까지 본문에 들어간다(실행 결과에서 세 잡음 모두 True).
- **메타데이터를 붙이는 쪽이 다르다.** LangChain은 각 로더가 자기 메타데이터를 붙인다. TextLoader는 `source`만, PyPDFLoader는 7개 키, PyMuPDFLoader는 16개 키(대부분 빈 값)를 붙인다. LlamaIndex는 파일 메타데이터(`file_path`, `file_name`, `file_type`, `file_size`, 날짜)를 `SimpleDirectoryReader`가 붙인다. 리더를 직접 부르면 거의 아무것도 붙지 않는다(`MarkdownReader`는 `{}`). 같은 리더라도 어떤 경로로 부르느냐에 따라 메타데이터가 달라진다.
- **문서 분할 단위.** md 파일을 LangChain `TextLoader`는 문서 1개로 읽는다(원문 그대로, 369자). LlamaIndex `MarkdownReader`는 `##` 제목마다 나눠 문서 3개를 만든다. 이때 `#` 기호를 지우고 상위 제목("신규 입사자 온보딩 가이드")을 각 조각 앞에 붙여 387자가 된다. 명세를 어긴 것이 아니라 이 주제에서 배울 차이다. LangChain에는 형식을 "읽는 일"과 "구조로 나누는 일"이 따로 있다(나누는 일은 `MarkdownHeaderTextSplitter` 같은 splitter가 맡고, `02_chunking` 파트에서 다룬다). LlamaIndex 리더는 읽으면서 구조 단위로 나누기도 한다. 코드 블록 안 `# 개발자는...` 주석은 제목으로 오인하지 않았다.
- **이름이 같아도 뜻이 다른 메타데이터.** LangChain PDF 로더의 `source`는 파일 경로이고, LlamaIndex `PyMuPDFReader`의 `source`는 쪽 번호(`'1'`)다.

### 실행 결과 비교
| 로더 | 문서 수 | 글자 수 | 잡음 남음 |
| --- | --- | --- | --- |
| LC `TextLoader`(txt) / LI `SimpleDirectoryReader`(txt) | 1 / 1 | 271 / 271 | - |
| LC `TextLoader`(md) / LI `MarkdownReader` | 1 / 3 | 369 / 387 | - |
| LC `BSHTMLLoader` / LI `HTMLTagReader(tag="body")` | 1 / 1 | 286 / 267 | True / True |
| LC `PyPDFLoader` / LI `PDFReader` | 1 / 1 | 556 / 556 | True / True |
| LC `PyMuPDFLoader` / LI `PyMuPDFReader` | 1 / 1 | 554 / 555 | True / True |

- **추출 엔진이 같으면 결과도 같다.** PDF 텍스트는 라이브러리보다 엔진(pypdf vs PyMuPDF)이 정한다. pypdf 계열 두 개는 556자로 같다. PyMuPDF 계열의 1자 차이는 `PyMuPDFReader`가 끝에 줄바꿈을 하나 더 붙여서 생긴다.
- **HTML 잡음:** 두 구현 모두 nav의 "로그인"과 footer의 "© 2026"이 남았고, script의 "window.analytics"는 빠졌다. 빠진 이유는 다르다. `BSHTMLLoader`는 문서 전체에 BeautifulSoup `get_text()`를 쓰는데, bs4 4.13+가 script/style 내용을 기본으로 제외한다. 이 때문에 `<title>`의 "복리후생 FAQ"도 본문 앞에 들어가 286자가 된다. `HTMLTagReader`는 `<body>`만 읽는데 script가 `<head>`에 있어 범위 밖이다. 두 로더 모두 어떤 태그가 본문인지는 판단하지 않는다(`HTMLTagReader(tag="main")`처럼 범위를 직접 지정해야 한다).
- **PDF 잡음:** 네 PDF 로더 모두 머리글 "대외비"와 바닥글 "- 1 / 1 -"가 남았다. pypdf 결과를 보면 머리글이 맨 위가 아니라 텍스트 맨 끝, 바닥글 바로 앞에 붙는다. 추출 순서가 보이는 순서와 다르다. "데이터베이⏎스", "영⏎업이익률"처럼 단어 중간 줄바꿈도 남는다.
- **PDF 표:** pypdf 계열은 `관리형 DB 188 251 +33.5%`처럼 한 행이 한 줄에 남지만 칸 경계는 공백뿐이다. 그래서 "2분기 (억 원)"처럼 공백이 든 머리글과 칸을 구분할 수 없다. PyMuPDF 계열은 `관리형 DB 188` / `251` / `+33.5%`로 셀마다 줄이 갈려 행 구조가 깨진다. 같은 PDF도 엔진에 따라 표가 다르게 망가진다.
- **마크다운 표:** 두 구현 모두 표 5줄이 원문 그대로 남는다. 표가 한 절(계정 발급) 안에 있어 `MarkdownReader`가 나눠도 잘리지 않았다.

## 더 공부할 것
- `02_pdf_layout_tables`: 표를 행·열 구조로 살려 내는 레이아웃 인식 파서. 이 주제에서 본 "공백뿐인 칸 경계"와 "셀마다 줄바꿈"을 해결한다.
- 머리글·바닥글 제거: 쪽마다 반복되는 줄을 찾아 지우는 후처리. 쪽 수가 많은 PDF에서 검색 품질에 영향이 크다.
- HTML 본문 추출: `HTMLTagReader(tag="main")`이나 BeautifulSoup 선택자로 nav·footer를 로드 단계에서 뺀다.
- 실무 주의: Windows에서는 `TextLoader`·`BSHTMLLoader`의 인코딩 기본값이 시스템 인코딩(cp949)이라 utf-8을 명시해야 한다. `langchain-community`는 sunset 경고가 나오므로 형식별 독립 통합 패키지로 옮겨 가는 흐름을 확인한다.
