"""
[주제] PDF 레이아웃·표 파싱 — LlamaIndex

학습 목표
- 평문 추출(PyMuPDF get_text)은 표를 셀 단위 줄로 풀어 행·열 관계를 잃는다는 것을 본다.
- 레이아웃 인식 파서(pymupdf4llm: 규칙 기반 마크다운 / docling: 레이아웃·표 구조 모델)는
  제목과 표를 마크다운으로 살린다는 것, 그 대가로 속도·설치 무게가 다르다는 것을 본다.
- 표가 살아 있어야 LLM이 표 질문("관리형 DB 3분기 매출")에 맞게 답한다는 것을 같은 질문으로 비교한다.
- 내용이 같고 테두리만 다른 PDF 두 개를 비교해, 레이아웃 모델이 선 같은 시각 단서에 기댄다는 것
  (어떤 파서도 모든 PDF에서 이기지 않는다는 것)을 본다.

핵심 개념
- Reader: 파일 → LlamaIndex Document 목록(LangChain의 Loader에 해당). load_data(file_path)로 부른다.
- PyMuPDFReader: 쪽마다 page.get_text() 평문을 Document 하나로 만든다.
- LlamaMarkdownReader: pymupdf4llm이 직접 제공하는 LlamaIndex 리더. 쪽마다 마크다운 Document를 만든다.
- DoclingReader: docling DocumentConverter로 문서 구조(DoclingDocument)를 만든 뒤 마크다운으로 내보낸다.
- PdfPipelineOptions: docling PDF 파이프라인 설정. 디지털 PDF라 OCR은 끄고 표 구조 인식만 켠다.

실행: PYTHONIOENCODING=utf-8 uv run python 01_parsing/02_pdf_layout_tables/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import time
from pathlib import Path

import pymupdf4llm
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from dotenv import load_dotenv
from llama_index.core.prompts import PromptTemplate
from llama_index.llms.ollama import Ollama
from llama_index.readers.docling import DoclingReader
from llama_index.readers.file import PyMuPDFReader

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# 내용은 같고 표 테두리만 다른 PDF 두 개. 레이아웃 모델이 시각 단서(선)에 얼마나 기대는지 본다.
PDF_PATHS = [Path("data/parsing/q3_report.pdf"), Path("data/pdf_tables/q3_report_ruled.pdf")]
PROMPT = PromptTemplate("다음 문서만 보고 답하라. 숫자는 문서 그대로 쓴다.\n\n{context}\n\n질문: {question}")
# (질문, 정답 판정에 쓸 숫자 목록): 답에 숫자가 모두 들어 있으면 정답으로 본다.
QUESTIONS = [
    ("관리형 DB 부문의 2분기와 3분기 매출은 각각 얼마인가?", ["188", "251"]),
    ("4분기 영업이익률 목표는 3분기 실적보다 몇 %p 높은가?", ["2.2"]),
]


def title(text: str) -> None:
    print(f"\n{'=' * 60}\n{text}\n{'=' * 60}")


def make_docling_converter() -> DocumentConverter:
    """두 구현이 똑같이 쓰는 docling 변환기. OCR은 끄고(디지털 PDF) 표 구조 인식(TableFormer)만 켠다."""
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def count_md_tables(text: str) -> int:
    """마크다운 표 구분선(|---|---|) 줄 수 = 표 개수.
    DoclingReader는 마크다운 문자열만 돌려주고 DoclingDocument(.tables)를 노출하지 않아 이 방법으로 센다."""
    return sum(1 for line in text.splitlines() if line.startswith("|") and "-" in line and set(line.strip()) <= set("|-: "))


def parse_all() -> dict[str, tuple[str, float]]:
    """PDF 2개를 리더 3종으로 읽어 {"PDF | 파서": (전체 텍스트, 소요 초)}를 돌려준다."""
    readers = {
        # a. 평문: 쪽마다 get_text() 결과. 표는 셀이 한 줄씩 풀린다.
        "plain(PyMuPDFReader)": PyMuPDFReader(),
        # b. pymupdf4llm: 글꼴 크기·선 같은 규칙으로 제목(#)과 표(|)를 마크다운으로 만든다. 모델 없음.
        "pymupdf4llm(LlamaMarkdownReader)": pymupdf4llm.LlamaMarkdownReader(),
        # c. docling: 레이아웃 모델 + 표 구조 모델을 돌린다. 첫 실행 때 HuggingFace에서 모델을 받는다.
        "docling(DoclingReader)": DoclingReader(
            export_type=DoclingReader.ExportType.MARKDOWN,
            doc_converter=make_docling_converter(),
        ),
    }
    results = {}
    # 같은 리더(=같은 docling 변환기)를 재사용하므로 docling 모델 로딩 시간은 첫 PDF에만 들어간다.
    for pdf in PDF_PATHS:
        print(f"\n[{pdf.name}]")
        for name, reader in readers.items():
            start = time.perf_counter()
            docs = reader.load_data(str(pdf))
            elapsed = time.perf_counter() - start
            # 쪽마다 Document가 나올 수 있으니 이어 붙여 한 문서로 비교한다.
            text = "\n\n".join(d.text for d in docs)
            results[f"{pdf.stem} | {name}"] = (text, elapsed)
            extra = f", 감지한 표 {count_md_tables(text)}개" if name.startswith("docling") else ""
            print(f"- {name}: Document {len(docs)}개, {elapsed:.2f}초, {len(text)}자{extra}")
    return results


def show_table_part(text: str) -> tuple[bool, bool]:
    """'관리형 DB' 줄 앞뒤를 보여 주고 (마크다운 표 구분선 존재, '관리형 DB'와 '251'이 같은 줄) 을 돌려준다."""
    lines = text.splitlines()
    idx = next((i for i, line in enumerate(lines) if "관리형 DB" in line), None)
    if idx is None:
        print("  ('관리형 DB'를 찾지 못함)")
    else:
        for line in lines[max(0, idx - 6) : idx + 4]:
            print(f"  | {line}")
    has_separator = "|---" in text or "| ---" in text
    same_line = any("관리형 DB" in line and "251" in line for line in lines)
    print(f"  -> 표 구분선 있음: {has_separator} / '관리형 DB'와 '251'이 같은 줄: {same_line}")
    return has_separator, same_line


def main() -> None:
    title("1. [파서 3종] PDF 2개 × 파서 3종 파싱: 시간·글자 수")
    results = parse_all()

    title("2. [결과 비교] '부문별 매출' 표 부분")
    table_ok = {}
    for name, (text, _) in results.items():
        print(f"\n[{name}]")
        has_separator, same_line = show_table_part(text)
        table_ok[name] = has_separator and same_line

    title("3. [머리글·바닥글] 잡음이 남는가")
    noise = {}
    for name, (text, _) in results.items():
        header, footer = "대외비" in text, "- 1 / 1 -" in text
        noise[name] = header or footer
        print(f"- {name}: '대외비' {header} / '- 1 / 1 -' {footer}")

    title("4. [표 질문] 파싱 결과 전체를 컨텍스트로 질문")
    # thinking=False: qwen3의 <think> 추론 출력을 끄고 답만 받는다. timeout을 넉넉히 둔 이유: 컨텍스트가 길고 Ollama를 다른 작업과 나눠 쓸 수 있다.
    llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, request_timeout=900.0, thinking=False)
    correct = {}
    for name, (text, _) in results.items():
        print(f"\n[{name}]")
        correct[name] = []
        for question, answers in QUESTIONS:
            # LlamaIndex에는 LCEL 파이프가 없으므로 "템플릿 채우기 → llm.complete"로 잇는다.
            answer = llm.complete(PROMPT.format(context=text, question=question)).text.strip()
            ok = all(a in answer for a in answers)
            correct[name].append(ok)
            print(f"Q: {question}\nA: {answer}\n   정답 포함: {ok}")

    title("5. [요약]")
    print(f"{'PDF | 파서':<52}{'표 보존':<8}{'잡음':<8}{'시간(초)':<10}{'Q1':<7}{'Q2':<7}")
    for name, (_, elapsed) in results.items():
        q1, q2 = correct[name]
        print(f"{name:<52}{str(table_ok[name]):<8}{str(noise[name]):<8}{elapsed:<10.2f}{str(q1):<7}{str(q2):<7}")


if __name__ == "__main__":
    main()
