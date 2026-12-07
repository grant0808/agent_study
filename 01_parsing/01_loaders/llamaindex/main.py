"""
[주제] 문서 로더 — LlamaIndex

학습 목표
- 파일 형식마다 리더(Reader)가 따로 있고, 리더는 "텍스트 + 메타데이터"로 된 Document를 만든다.
- 리더마다 문서를 나누는 단위(파일 1개 = 1문서, PDF 1쪽 = 1문서, 마크다운 제목 1개 = 1문서)와
  기본 메타데이터가 다르다.
- HTML의 nav/script/footer, PDF의 머리글·바닥글 같은 잡음과, 표가 평문으로 풀리며 행 구조가
  깨지는 문제를 눈으로 확인한다(다음 주제 02_pdf_layout_tables로 이어짐).

핵심 개념
- Reader: 파일 → List[Document]. `llama-index-readers-file` 패키지에 형식별 리더가 모여 있다.
- Document: LlamaIndex의 문서 단위. `.text`(본문)와 `.metadata`(dict)를 가진다.
  나중에 인덱스에 넣으면 Node(청크)로 쪼개진다.
- SimpleDirectoryReader: 폴더(또는 파일 목록)를 읽는 진입점. 확장자를 보고 리더를 고르고,
  파일 경로·크기·날짜 같은 파일 메타데이터를 자동으로 붙인다.

실행: PYTHONIOENCODING=utf-8 uv run python 01_parsing/01_loaders/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
from pathlib import Path

from llama_index.core import Document, SimpleDirectoryReader
from llama_index.readers.file import HTMLTagReader, MarkdownReader, PDFReader, PyMuPDFReader

# LLM·임베딩을 쓰지 않는 주제라 Settings.llm 설정이 필요 없다(리더는 모델을 부르지 않는다).
DATA_DIR = Path("data/parsing")
TXT = DATA_DIR / "remote_work_policy.txt"
MD = DATA_DIR / "onboarding_guide.md"
HTML = DATA_DIR / "benefits_faq.html"
PDF = DATA_DIR / "q3_report.pdf"

HTML_NOISE = {"로그인": "nav", "window.analytics": "script", "© 2026": "footer"}
PDF_NOISE = {"대외비": "머리글", "- 1 / 1 -": "바닥글"}


def preview(text: str, n: int = 150) -> str:
    return text[:n].replace("\n", "⏎")


def show(name: str, docs: list[Document]) -> None:
    """리더 하나의 결과를 출력한다: 문서 수, 문서별 메타데이터·글자 수·앞부분."""
    print(f"\n### {name} → 문서 {len(docs)}개")
    for i, d in enumerate(docs):
        print(f"  [{i}] metadata: {d.metadata}")
        print(f"      글자 수: {len(d.text)} | 앞 150자: {preview(d.text)}")


def joined(docs: list[Document]) -> str:
    return "\n".join(d.text for d in docs)


def step1_per_format() -> dict[str, list[Document]]:
    print("=" * 70)
    print("1단계: 형식별 리더로 각각 로드")
    print("=" * 70)
    results: dict[str, list[Document]] = {}

    # txt: 전용 리더가 없다. SimpleDirectoryReader가 그냥 텍스트로 읽고 파일 메타데이터를 붙인다.
    results["SimpleDirectoryReader(txt)"] = SimpleDirectoryReader(input_files=[TXT]).load_data()

    # md: MarkdownReader는 제목(#)마다 문서를 나눈다. 리더를 직접 부르면 파일 메타데이터가 붙지 않는다
    # (SimpleDirectoryReader를 거칠 때만 file_path 등이 붙는다 → 2단계와 비교).
    results["MarkdownReader(md)"] = MarkdownReader().load_data(MD)

    # html: HTMLTagReader는 지정한 태그(기본 "section")마다 문서 1개를 만든다.
    # 이 파일엔 section이 없어 "body"를 지정했다. <script>/<style>은 <head>에 있어 빠지지만
    # body 안의 nav·footer는 그대로 남는다. tag="main"으로 주면 본문만 남길 수 있다.
    results["HTMLTagReader(html, tag=body)"] = HTMLTagReader(tag="body").load_data(HTML)

    # pdf ①: PDFReader는 pypdf 기반, 기본값으로 1쪽 = 문서 1개(page_label 메타데이터).
    results["PDFReader(pdf)"] = PDFReader().load_data(PDF)

    # pdf ②: PyMuPDFReader는 PyMuPDF(fitz) 기반, 역시 1쪽 = 문서 1개. 메타데이터 키가 다르다.
    results["PyMuPDFReader(pdf)"] = PyMuPDFReader().load_data(PDF)

    for name, docs in results.items():
        show(name, docs)
    return results


def step2_directory() -> dict[str, list[Document]]:
    print("\n" + "=" * 70)
    print("2단계: 폴더 전체를 SimpleDirectoryReader로 한 번에 로드")
    print("=" * 70)
    # 확장자별 리더 고르기 — LlamaIndex 방식:
    #   SimpleDirectoryReader 하나가 폴더를 돌며 확장자 → 리더 dict(file_extractor)를 본다.
    #   기본 dict(supported_suffix_fn)엔 .pdf→PDFReader, .docx→DocxReader 등이 있고,
    #   dict에 없는 확장자(.txt, .md, .html)는 그냥 텍스트로 통째로 읽는다(HTML 태그까지 그대로!).
    #   file_extractor로 넘긴 항목이 기본값을 덮어쓴다.
    # LangChain 방식과 비교:
    #   DirectoryLoader는 loader_cls 하나만 받으므로, 확장자마다 glob을 달리한 DirectoryLoader를
    #   여러 개 만들어 합친다. LlamaIndex는 리더 하나 + dict 하나로 끝난다.
    file_extractor = {".md": MarkdownReader(), ".html": HTMLTagReader(tag="body")}
    reader = SimpleDirectoryReader(DATA_DIR, file_extractor=file_extractor)
    docs = reader.load_data()

    # SimpleDirectoryReader는 어떤 리더를 썼는지 메타데이터에 남기지 않으므로 dict로 되짚는다.
    used = {**SimpleDirectoryReader.supported_suffix_fn(), **file_extractor}
    by_file: dict[str, list[Document]] = {}
    for d in docs:
        by_file.setdefault(d.metadata["file_name"], []).append(d)

    print(f"총 문서 {len(docs)}개")
    print(f"{'파일':<24}{'문서 수':>6}  리더")
    for fname, fdocs in sorted(by_file.items()):
        r = used.get(Path(fname).suffix)
        rname = (r if isinstance(r, type) else type(r)).__name__ if r else "(기본) 텍스트 통째 읽기"
        print(f"{fname:<24}{len(fdocs):>6}  {rname}")
    print("메타데이터 예(md 첫 문서):", by_file["onboarding_guide.md"][0].metadata)
    return by_file


def step3_noise(results: dict[str, list[Document]]) -> dict[str, bool]:
    print("\n" + "=" * 70)
    print("3단계: 잡음 점검 (True = 잡음이 텍스트에 남아 있음)")
    print("=" * 70)
    targets = {
        "HTMLTagReader(html, tag=body)": (results["HTMLTagReader(html, tag=body)"], HTML_NOISE),
        # 비교용: file_extractor 없이 기본 동작이면 html을 원문 그대로 읽는다.
        "SimpleDirectoryReader 기본(html)": (SimpleDirectoryReader(input_files=[HTML]).load_data(), HTML_NOISE),
        "PDFReader(pdf)": (results["PDFReader(pdf)"], PDF_NOISE),
        "PyMuPDFReader(pdf)": (results["PyMuPDFReader(pdf)"], PDF_NOISE),
    }
    any_noise: dict[str, bool] = {}
    for name, (docs, noise) in targets.items():
        text = joined(docs)
        flags = {f"{k}({where})": k in text for k, where in noise.items()}
        any_noise[name] = any(flags.values())
        print(f"{name:<34} " + "  ".join(f"{k}={v}" for k, v in flags.items()))
    return any_noise


def step4_tables(results: dict[str, list[Document]]) -> None:
    print("\n" + "=" * 70)
    print("4단계: 표 점검")
    print("=" * 70)
    print("PDF 표의 한 행(관리형 DB | 188 | 251 | +33.5%)이 한 줄에 유지되는가?")
    for name in ("PDFReader(pdf)", "PyMuPDFReader(pdf)"):
        lines = joined(results[name]).splitlines()
        idx = next((i for i, line in enumerate(lines) if "관리형 DB" in line), None)
        print(f"\n  [{name}]")
        if idx is None:
            print("    '관리형 DB'를 찾지 못함")
            continue
        for line in lines[idx : idx + 3]:
            print(f"    | {line}")
        print(f"    → 한 줄에 188·251·+33.5% 모두 있음: {all(v in lines[idx] for v in ('188', '251', '+33.5%'))}")

    # 마크다운 표: 원문 표 줄이 MarkdownReader 결과에 그대로 있는지 확인
    original_rows = [line for line in MD.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    md_text = joined(results["MarkdownReader(md)"])
    kept = all(row in md_text for row in original_rows)
    print(f"\n  [MarkdownReader(md)] 원문 표 {len(original_rows)}줄이 그대로 남음: {kept}")


def summary(results: dict[str, list[Document]], any_noise: dict[str, bool]) -> None:
    print("\n" + "=" * 70)
    print("로더별 요약")
    print("=" * 70)
    print(f"{'리더':<34}{'문서 수':>6}{'글자 수':>8}  잡음 남음")
    for name, docs in results.items():
        noise = any_noise.get(name)
        print(f"{name:<34}{len(docs):>6}{sum(len(d.text) for d in docs):>8}  {'-' if noise is None else noise}")


def main() -> None:
    results = step1_per_format()
    step2_directory()
    any_noise = step3_noise(results)
    step4_tables(results)
    summary(results, any_noise)


if __name__ == "__main__":
    main()
