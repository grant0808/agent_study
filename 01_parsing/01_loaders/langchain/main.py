"""
[주제] 문서 로더 — LangChain

학습 목표
- 파일 형식마다 로더가 따로 있고, 로더는 "텍스트 + 메타데이터"로 된 Document 목록을 만든다.
- 로더마다 문서를 나누는 단위(파일 1개 = 문서 1개, PDF 1쪽 = 문서 1개)와 기본 메타데이터가 다르다.
- HTML의 nav/script/footer, PDF의 머리글·바닥글 같은 잡음과, 표가 평문으로 풀리며 행 구조가
  깨지는 문제를 눈으로 확인한다(다음 주제 02_pdf_layout_tables로 이어짐).

핵심 개념
- Document: LangChain의 문서 객체. 본문(page_content) + 메타데이터(metadata, dict)
- DocumentLoader: 파일(또는 URL·DB)을 읽어 list[Document]를 돌려주는 클래스. `.load()`로 호출
- DirectoryLoader: 폴더를 glob으로 훑어 파일마다 지정한 로더를 돌리는 묶음 로더

실행: PYTHONIOENCODING=utf-8 uv run python 01_parsing/01_loaders/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
from pathlib import Path

from langchain_community.document_loaders import (
    BSHTMLLoader,
    DirectoryLoader,
    PyMuPDFLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

DATA_DIR = Path("data/parsing")

# 잡음 점검 문자열: (파일 형식, 문자열, 어디서 온 잡음인가)
NOISE_CHECKS = [
    ("html", "로그인", "nav"),
    ("html", "window.analytics", "script"),
    ("html", "© 2026", "footer"),
    ("pdf", "대외비", "머리글"),
    ("pdf", "- 1 / 1 -", "바닥글"),
]


def preview(text: str, n: int = 150) -> str:
    """앞 n자를 한 줄로 보여 준다. 줄바꿈이 어디서 생기는지가 학습 포인트라 ⏎로 남긴다."""
    return text[:n].replace("\n", "⏎")


def show_docs(name: str, docs: list[Document]) -> None:
    """로더 결과(문서 수, 메타데이터, 글자 수, 앞부분)를 출력한다."""
    print(f"\n--- {name}: 문서 {len(docs)}개 ---")
    for i, doc in enumerate(docs):
        print(f"[{i}] 메타데이터 키: {list(doc.metadata.keys())}")
        for k, v in doc.metadata.items():
            print(f"     {k} = {v!r}")
        print(f"     글자 수: {len(doc.page_content)}")
        print(f"     앞 150자: {preview(doc.page_content)}")


def step1_loaders() -> dict[str, tuple[str, list[Document]]]:
    """[1] 형식별 로더로 4개 파일을 각각 로드한다. 반환: {로더 이름: (형식, 문서 목록)}"""
    print("=" * 70)
    print("[1] 형식별 로더")
    print("=" * 70)
    loaders = {
        # TextLoader: 파일 전체를 문서 1개로. 마크다운도 "그냥 텍스트"로 읽으므로 #, |, ``` 가 그대로 남는다.
        # encoding을 안 주면 Windows 기본(cp949)으로 읽다가 한글에서 깨질 수 있다.
        "TextLoader(txt)": ("txt", TextLoader(DATA_DIR / "remote_work_policy.txt", encoding="utf-8")),
        "TextLoader(md)": ("md", TextLoader(DATA_DIR / "onboarding_guide.md", encoding="utf-8")),
        # BSHTMLLoader: BeautifulSoup의 get_text()로 태그만 벗긴다. 어떤 태그가 본문인지는 모른다.
        # (bs4 4.13+의 get_text()는 <script>/<style> 내용을 빼지만 <nav>/<footer> 글자는 그대로 남긴다.)
        # open_encoding도 기본값이 시스템 인코딩이라 utf-8을 명시한다.
        "BSHTMLLoader(html)": ("html", BSHTMLLoader(DATA_DIR / "benefits_faq.html", open_encoding="utf-8")),
        # PDF 로더 두 가지: 둘 다 1쪽 = 문서 1개지만 텍스트 추출 엔진(pypdf vs PyMuPDF)과 메타데이터가 다르다.
        "PyPDFLoader(pdf)": ("pdf", PyPDFLoader(DATA_DIR / "q3_report.pdf")),
        "PyMuPDFLoader(pdf)": ("pdf", PyMuPDFLoader(DATA_DIR / "q3_report.pdf")),
    }
    results = {}
    for name, (fmt, loader) in loaders.items():
        docs = loader.load()
        show_docs(name, docs)
        results[name] = (fmt, docs)
    return results


def step2_directory() -> None:
    """[2] data/parsing/ 폴더를 한 번에 로드한다.

    LangChain의 DirectoryLoader는 loader_cls를 "하나만" 받는다. 그래서 확장자별로 다른 로더를 쓰려면
    glob 패턴이 다른 DirectoryLoader를 확장자 수만큼 만들어 결과를 합치는 것이 기본 방식이다.
    (LlamaIndex의 SimpleDirectoryReader는 확장자 → 리더 매핑(file_extractor)을 내장하고 있어
    폴더 하나만 넘기면 알아서 고른다. 이 차이가 이 단계의 학습 포인트.)
    """
    print("\n" + "=" * 70)
    print("[2] DirectoryLoader로 폴더 한 번에 로드 (확장자별 DirectoryLoader 4개)")
    print("=" * 70)
    ext_to_loader = {
        "*.txt": (TextLoader, {"encoding": "utf-8"}),
        "*.md": (TextLoader, {"encoding": "utf-8"}),
        "*.html": (BSHTMLLoader, {"open_encoding": "utf-8"}),
        "*.pdf": (PyPDFLoader, {}),
    }
    for glob, (cls, kwargs) in ext_to_loader.items():
        docs = DirectoryLoader(str(DATA_DIR), glob=glob, loader_cls=cls, loader_kwargs=kwargs).load()
        # Document에는 어떤 로더가 만들었는지 기록되지 않으므로, 매핑에서 로더 이름을 꺼내 보여 준다.
        per_file: dict[str, int] = {}
        for d in docs:
            per_file[Path(d.metadata["source"]).name] = per_file.get(Path(d.metadata["source"]).name, 0) + 1
        for fname, cnt in per_file.items():
            print(f"{fname:<25} 문서 {cnt}개  로더: {cls.__name__}")


def step3_noise(results: dict[str, tuple[str, list[Document]]]) -> dict[str, bool]:
    """[3] 잡음 문자열이 로드된 텍스트에 남았는지 표로 출력한다. 반환: {로더 이름: 잡음 하나라도 남음}"""
    print("\n" + "=" * 70)
    print("[3] 잡음 점검 (True = 잡음이 남아 있음, - = 해당 형식 아님)")
    print("=" * 70)
    header = f"{'로더':<22}" + "".join(f"{s + '(' + w + ')':<26}" for _, s, w in NOISE_CHECKS)
    print(header)
    noisy: dict[str, bool] = {}
    for name, (fmt, docs) in results.items():
        text = "\n".join(d.page_content for d in docs)
        cells, any_noise = [], False
        for check_fmt, s, _ in NOISE_CHECKS:
            if check_fmt != fmt:
                cells.append("-")
                continue
            found = s in text
            any_noise |= found
            cells.append(str(found))
        noisy[name] = any_noise
        print(f"{name:<22}" + "".join(f"{c:<26}" for c in cells))
    return noisy


def step4_tables(results: dict[str, tuple[str, list[Document]]]) -> None:
    """[4] PDF 표 한 행이 한 줄로 유지되는지, md 표가 원문 그대로인지 확인한다."""
    print("\n" + "=" * 70)
    print("[4] 표 점검")
    print("=" * 70)
    for name, (fmt, docs) in results.items():
        if fmt != "pdf":
            continue
        lines = "\n".join(d.page_content for d in docs).splitlines()
        idx = next((i for i, line in enumerate(lines) if "관리형 DB" in line), None)
        print(f"\n{name}: '관리형 DB' 줄과 다음 2줄")
        if idx is None:
            print("  (찾지 못함)")
            continue
        for line in lines[idx : idx + 3]:
            print(f"  | {line}")
        row_kept = all(tok in lines[idx] for tok in ["관리형 DB", "188", "251", "+33.5%"])
        print(f"  → 한 행(관리형 DB, 188, 251, +33.5%)이 한 줄에 유지됨: {row_kept}")

    # md는 TextLoader가 원문을 손대지 않으므로 표 줄이 그대로 들어 있어야 한다.
    md_text = results["TextLoader(md)"][1][0].page_content
    raw = (DATA_DIR / "onboarding_guide.md").read_text(encoding="utf-8")
    table_lines = [line for line in raw.splitlines() if line.startswith("|")]
    print(f"\nTextLoader(md): 마크다운 표 {len(table_lines)}줄이 원문 그대로 남음: "
          f"{all(line in md_text for line in table_lines)}")
    for line in table_lines:
        print(f"  {line}")


def summary(results: dict[str, tuple[str, list[Document]]], noisy: dict[str, bool]) -> None:
    print("\n" + "=" * 70)
    print("로더별 요약")
    print("=" * 70)
    print(f"{'로더':<22}{'문서 수':>8}{'글자 수':>10}  잡음 남음")
    for name, (fmt, docs) in results.items():
        chars = sum(len(d.page_content) for d in docs)
        has_noise = noisy[name] if fmt in ("html", "pdf") else "-"
        print(f"{name:<22}{len(docs):>8}{chars:>10}  {has_noise}")


def main() -> None:
    results = step1_loaders()
    step2_directory()
    noisy = step3_noise(results)
    step4_tables(results)
    summary(results, noisy)


if __name__ == "__main__":
    main()
