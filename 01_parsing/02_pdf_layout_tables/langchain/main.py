"""
[주제] PDF 레이아웃·표 파싱 — LangChain

학습 목표
- 평문 추출(PyMuPDF get_text)은 표를 셀 단위 줄로 풀어 행·열 관계를 잃는다는 것을 본다.
- 레이아웃 인식 파서(pymupdf4llm: 규칙 기반 / docling: 레이아웃·표 구조 인식 모델)는
  제목과 표를 마크다운으로 살린다는 것, 그 대가로 속도·설치 무게가 다르다는 것을 본다.
- 표가 살아 있어야 LLM이 표 질문("관리형 DB 3분기 매출")에 맞게 답한다는 것을 같은 질문으로 비교한다.
- 내용은 같고 표 테두리만 다른 PDF 두 개로, 레이아웃 모델이 시각 단서(괘선)에 기댄다는 것을 본다.
  어떤 파서도 모든 PDF에서 이기지 않는다.

핵심 개념
- Document Loader: 파일 → Document(page_content + metadata) 목록. LangChain의 모든 로더가 같은 load()를 갖는다.
- PyMuPDFLoader: PyMuPDF의 get_text()로 페이지마다 평문을 뽑는다(레이아웃 정보 없음).
- pymupdf4llm: PyMuPDF 위에서 글자 크기·선 위치 규칙으로 제목/표를 마크다운으로 바꾼다.
  LangChain 전용 로더가 없어 to_markdown() 결과를 Document로 직접 감싼다.
- DoclingLoader: IBM docling(레이아웃 감지 + TableFormer 표 구조 모델)을 LangChain 로더로 감싼 것.
  meta_extractor 훅으로 변환된 DoclingDocument에서 원하는 값(여기서는 표 수)을 metadata에 넣을 수 있다.

실행: PYTHONIOENCODING=utf-8 uv run python 01_parsing/02_pdf_layout_tables/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
import time
from pathlib import Path

import pymupdf4llm
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType, MetaExtractor
from langchain_ollama import ChatOllama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# 내용은 같고 표 테두리만 다르다. (괘선 없음 / 셀 테두리 있음)
PDF_PATHS = {
    "괘선 없음": Path("data/parsing/q3_report.pdf"),
    "괘선 있음": Path("data/pdf_tables/q3_report_ruled.pdf"),
}
PROMPT = "다음 문서만 보고 답하라. 숫자는 문서 그대로 쓴다.\n\n{context}\n\n질문: {question}"
# (질문, 답에 모두 들어 있어야 정답으로 보는 숫자들)
QUESTIONS = [
    ("관리형 DB 부문의 2분기와 3분기 매출은 각각 얼마인가?", ["188", "251"]),
    ("4분기 영업이익률 목표는 3분기 실적보다 몇 %p 높은가?", ["2.2"]),
]


def title(text: str) -> None:
    print(f"\n{'=' * 60}\n{text}\n{'=' * 60}")


class TableCountMetaExtractor(MetaExtractor):
    """기본 metadata(source)에 docling이 감지한 표 수를 더한다.

    DoclingLoader는 마크다운 문자열만 돌려주고 DoclingDocument는 버리므로,
    표 수를 보려면 로더가 열어 둔 meta_extractor 훅에서 꺼내야 한다.
    """

    def extract_dl_doc_meta(self, file_path, dl_doc):
        return {**super().extract_dl_doc_meta(file_path, dl_doc), "num_tables": len(dl_doc.tables)}


def parse_plain(path: Path) -> list[Document]:
    """a. 평문: 페이지마다 Document 하나. 표 셀이 한 줄씩 흩어진다."""
    return PyMuPDFLoader(str(path)).load()


def parse_pymupdf4llm(path: Path) -> list[Document]:
    """b. pymupdf4llm: LangChain 로더가 없어 마크다운 문자열을 Document로 직접 감싼다."""
    md = pymupdf4llm.to_markdown(str(path))
    return [Document(page_content=md, metadata={"source": str(path), "parser": "pymupdf4llm"})]


def make_docling_converter() -> DocumentConverter:
    """디지털 PDF라 OCR은 끄고 표 구조 인식만 켠 변환기. 한 번 만들어 두 PDF에 재사용한다."""
    pipeline_options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )


def parse_docling(path: Path, converter: DocumentConverter) -> list[Document]:
    """c. docling: 미리 만든 변환기를 로더에 넘긴다."""
    # MARKDOWN: 파일 전체를 마크다운 Document 하나로. (기본값 DOC_CHUNKS는 청크로 나눠 돌려준다)
    loader = DoclingLoader(
        str(path),
        converter=converter,
        export_type=ExportType.MARKDOWN,
        meta_extractor=TableCountMetaExtractor(),
    )
    return loader.load()


def show_table_region(text: str, keyword: str = "관리형 DB", around: int = 4) -> None:
    """keyword가 처음 나오는 줄의 앞뒤 몇 줄을 보여 준다. 표가 행 단위로 살아 있는지 눈으로 확인용."""
    lines = text.splitlines()
    idx = next((i for i, line in enumerate(lines) if keyword in line), None)
    if idx is None:
        print(f"  ('{keyword}'를 찾지 못함)")
        return
    for line in lines[max(0, idx - around) : idx + around + 1]:
        print(f"  | {line}")


def main() -> None:
    converter = make_docling_converter()
    parsers = {
        "평문(PyMuPDF)": parse_plain,
        "pymupdf4llm": parse_pymupdf4llm,
        "docling": lambda p: parse_docling(p, converter),
    }
    # 결과 키는 (PDF 라벨, 파서 이름). 0단계: PDF 2개 × 파서 3종 = 6개 결과.
    texts: dict[tuple[str, str], str] = {}
    times: dict[tuple[str, str], float] = {}

    # 1. [파서 3종] 같은 PDF를 세 방식으로 파싱하고 시간·글자 수를 잰다.
    title("1. [파서 3종]")
    for pdf, path in PDF_PATHS.items():
        print(f"\n--- {pdf}: {path} ---")
        for name, fn in parsers.items():
            start = time.perf_counter()
            docs = fn(path)
            times[pdf, name] = time.perf_counter() - start
            # 페이지별 Document가 여러 개일 수 있어 하나의 문자열로 합쳐 비교한다.
            texts[pdf, name] = "\n".join(d.page_content for d in docs)
            extra = f", 감지한 표 {docs[0].metadata['num_tables']}개" if name == "docling" else ""
            print(f"{name:15s} Document {len(docs)}개, {times[pdf, name]:.2f}초, {len(texts[pdf, name])}자{extra}")
    print("\n(첫 docling 시간에는 레이아웃·표 모델 로딩이 포함된다. 첫 실행이면 다운로드 시간도 포함)")

    # 2. [결과 비교] 표 주변을 보고, 마크다운 표인지 / 행이 한 줄에 모였는지 확인한다.
    title("2. [결과 비교] '부문별 매출' 표 주변")
    table_kept: dict[tuple[str, str], bool] = {}
    for (pdf, name), text in texts.items():
        has_md_table = "|---" in text or "| ---" in text
        # 같은 줄에 행 이름과 값이 있어야 LLM이 "관리형 DB → 251"을 연결할 수 있다.
        same_line = any("관리형 DB" in line and "251" in line for line in text.splitlines())
        table_kept[pdf, name] = has_md_table and same_line
        print(f"\n--- {pdf} / {name} ---")
        show_table_region(text)
        print(f"  마크다운 표 구분선 있음: {has_md_table}")
        print(f"  '관리형 DB'와 '251'이 같은 줄: {same_line}")

    # 3. [머리글·바닥글] 페이지마다 반복되는 잡음이 본문에 섞여 남는지 본다.
    title("3. [머리글·바닥글]")
    noise: dict[tuple[str, str], bool] = {}
    for (pdf, name), text in texts.items():
        header, footer = "대외비" in text, "- 1 / 1 -" in text
        noise[pdf, name] = header or footer
        print(f"{pdf} / {name:15s} 머리글 '대외비': {header}, 바닥글 '- 1 / 1 -': {footer}")

    # 4. [표 질문] 파싱 결과 전체를 컨텍스트로 넣고 같은 프롬프트로 묻는다. (검색 없이 파서 차이만 본다)
    title("4. [표 질문]")
    # reasoning=False: qwen3의 <think> 추론을 끄고 최종 답만 받는다.
    # client_kwargs timeout: 여러 실행이 Ollama 하나를 함께 쓰면 대기가 길어져 900초로 넉넉히 둔다.
    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        reasoning=False,
        client_kwargs={"timeout": 900},
    )
    chain = PromptTemplate.from_template(PROMPT) | llm | StrOutputParser()
    correct: dict[tuple[str, str], list[bool]] = {key: [] for key in texts}
    for qi, (question, expected) in enumerate(QUESTIONS, 1):
        print(f"\nQ{qi}. {question} (정답 숫자: {', '.join(expected)})")
        for (pdf, name), text in texts.items():
            answer = chain.invoke({"context": text, "question": question}).strip()
            ok = all(num in answer for num in expected)
            correct[pdf, name].append(ok)
            print(f"\n  [{pdf} / {name}] {'O' if ok else 'X'}\n  {answer.replace(chr(10), chr(10) + '  ')}")

    # 5. [요약]
    title("5. [요약]")
    print(f"{'PDF':8s} {'파서':15s} {'표 보존':>6s} {'잡음':>6s} {'시간(초)':>8s} {'Q1':>3s} {'Q2':>3s}")
    for key in texts:
        q1, q2 = ("O" if c else "X" for c in correct[key])
        print(
            f"{key[0]:8s} {key[1]:15s} {str(table_kept[key]):>6s} {str(noise[key]):>6s} "
            f"{times[key]:>8.2f} {q1:>3s} {q2:>3s}"
        )


if __name__ == "__main__":
    main()
