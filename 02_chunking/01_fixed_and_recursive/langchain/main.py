"""
[주제] 고정 길이 분할 vs 재귀 분할 — LangChain

학습 목표
- 고정 길이 분할은 문장·절 중간을 자르고, 재귀 분할은 구분자 우선순위(절 > 문단 > 문장 > 단어)를
  따라 경계를 지킨다는 것을 청크 끝 문자로 확인한다.
- overlap이 경계에서 잘린 문맥을 이어 주지만 청크 수와 중복 글자(저장량)를 늘린다는 것을 본다.
- LangChain splitter의 크기 단위는 기본이 글자 수(len)다. 같은 300이라도 토큰 기준
  (LlamaIndex 기본, tiktoken)으로 세면 청크가 훨씬 커진다.

핵심 개념
- TextSplitter: 긴 텍스트를 chunk_size 이하 조각으로 나누는 클래스. `create_documents()`가
  list[Document]를 돌려준다. 크기는 `length_function`(기본 len = 글자 수)으로 잰다.
- CharacterTextSplitter: 구분자 하나로 자른 뒤 크기만큼 이어 붙인다. separator=""면 글자 단위
  → 사실상 "300자마다 자르기"(고정 길이).
- RecursiveCharacterTextSplitter: 구분자 목록을 앞에서부터 시도하고, 조각이 아직 크면 다음
  구분자로 다시 쪼갠다(재귀). 큰 의미 단위를 최대한 지킨다.
- chunk_overlap: 이웃 청크가 겹치는 길이. 경계에 걸친 문장을 양쪽 청크에 남긴다.

실행: PYTHONIOENCODING=utf-8 uv run python 02_chunking/01_fixed_and_recursive/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
from pathlib import Path

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

DATA_PATH = Path("data/chunking/it_security_handbook.md")
CHUNK_SIZE = 300
OVERLAP = 50
# 절(## 제목) > 문단(빈 줄) > 줄 > 문장(". ") > 단어(공백) > 글자 순으로 시도한다.
SEPARATORS = ["\n## ", "\n\n", "\n", ". ", " ", ""]
# 청크가 이 문자로 끝나면 "경계에서 끝났다"고 본다(한국어 문장은 대부분 '다.'로 끝남).
CLEAN_ENDINGS = (".", "다", ")", "\n")


def preview(text: str, n: int = 60) -> str:
    """앞 n자를 한 줄로 보여 준다. 줄바꿈 위치가 경계를 보여 주므로 ⏎로 남긴다."""
    return text[:n].replace("\n", "⏎")


def is_cut_mid_sentence(text: str) -> bool:
    """청크 끝 문자가 문장·줄 경계가 아니면 True (문장 중간에서 끊긴 청크)."""
    return bool(text) and not text.endswith(CLEAN_ENDINGS)


def stats(docs: list[Document]) -> dict:
    """청크 수, 평균·최대 글자 수, 문장 중간 끊김 수를 계산한다."""
    lengths = [len(d.page_content) for d in docs]
    return {
        "count": len(docs),
        "avg": sum(lengths) / len(lengths),
        "max": max(lengths),
        "cut": sum(is_cut_mid_sentence(d.page_content) for d in docs),
        "total": sum(lengths),
    }


def show_chunks(name: str, docs: list[Document]) -> dict:
    """청크 목록(번호, 글자 수, 앞 60자, 메타데이터)과 요약 통계를 출력한다."""
    s = stats(docs)
    print(f"\n--- {name}: 청크 {s['count']}개, 평균 {s['avg']:.1f}자, 최대 {s['max']}자 ---")
    for i, d in enumerate(docs):
        meta = {k: d.metadata.get(k) for k in ("source", "start_index")}
        # 끝 10자도 보여 줘야 "어디서 잘렸는가"가 눈에 보인다.
        tail = d.page_content[-10:].replace("\n", "⏎")
        print(f"[{i:02d}] {len(d.page_content):4d}자 | {preview(d.page_content)} ... …{tail} | {meta}")
    return s


def split(splitter, text: str) -> list[Document]:
    """splitter로 원문을 나눈다. source 메타데이터는 모든 청크에 복사된다."""
    return splitter.create_documents([text], metadatas=[{"source": str(DATA_PATH)}])


def main() -> None:
    text = DATA_PATH.read_text(encoding="utf-8")
    print(f"원문: {DATA_PATH} ({len(text)}자)")
    results: dict[str, dict] = {}

    # [1] 고정 길이: separator=""라 글자 단위로 쪼갠 뒤 300자까지 이어 붙인다.
    #     → 문장·단어 중간이든 상관없이 300자마다 자른다.
    #     add_start_index=True: 각 청크가 원문 몇 번째 글자에서 시작하는지 메타데이터에 남긴다.
    print("=" * 70)
    print("[1] 고정 길이 분할 (CharacterTextSplitter, separator='', 300자, overlap 0)")
    fixed = CharacterTextSplitter(
        separator="", chunk_size=CHUNK_SIZE, chunk_overlap=0, add_start_index=True
    )
    results["고정 300/0"] = show_chunks("고정 길이", split(fixed, text))

    # [2] 재귀: 먼저 "\n## "(절)로 자르고, 300자를 넘는 조각만 문단 → 줄 → 문장 순으로 더 쪼갠다.
    print("\n" + "=" * 70)
    print("[2] 재귀 분할 (RecursiveCharacterTextSplitter, 300자, overlap 0)")
    recursive = RecursiveCharacterTextSplitter(
        separators=SEPARATORS, chunk_size=CHUNK_SIZE, chunk_overlap=0, add_start_index=True
    )
    results["재귀 300/0"] = show_chunks("재귀", split(recursive, text))

    # [3] overlap 50: 이웃 청크 끝 50자 이내의 조각을 다음 청크 앞에 다시 붙인다.
    #     경계 문맥은 이어지지만 같은 글자가 두 번 저장되므로 "합계 / 원문" 비율이 1보다 커진다.
    print("\n" + "=" * 70)
    print(f"[3] 재귀 분할 + overlap {OVERLAP}")
    recursive_ov = RecursiveCharacterTextSplitter(
        separators=SEPARATORS, chunk_size=CHUNK_SIZE, chunk_overlap=OVERLAP, add_start_index=True
    )
    s = show_chunks(f"재귀 + overlap {OVERLAP}", split(recursive_ov, text))
    results[f"재귀 300/{OVERLAP}"] = s
    for name in ("재귀 300/0", f"재귀 300/{OVERLAP}"):
        r = results[name]
        print(f"{name}: 청크 {r['count']}개, 글자 합 {r['total']} / 원문 {len(text)} = {r['total'] / len(text):.3f}")
    # 참고: strip_whitespace=True(기본)가 청크 앞뒤 공백·줄바꿈을 지우므로 overlap 0이어도 비율이 1보다 약간 작을 수 있다.

    # [4] 경계 점검: 청크 끝 문자가 '.', '다', ')', 줄바꿈이 아니면 문장 중간에서 끊긴 것으로 센다.
    print("\n" + "=" * 70)
    print("[4] 경계 점검: 문장 중간에서 끝난 청크 수")
    for name, r in results.items():
        print(f"{name}: {r['cut']} / {r['count']}개")

    # [5] 단위 차이: LangChain 기본은 len(글자 수). from_tiktoken_encoder로 길이 함수를
    #     tiktoken 토큰 수로 바꾸면 LlamaIndex 기본(토큰)과 같은 단위가 된다.
    #     한국어는 1글자가 1토큰 안팎이라, 같은 300이어도 청크가 글자 기준보다 커진다.
    print("\n" + "=" * 70)
    print(f"[5] 단위 차이: chunk_size={CHUNK_SIZE}를 글자 vs 토큰(tiktoken cl100k_base)으로")
    enc = tiktoken.get_encoding("cl100k_base")
    n_tokens = len(enc.encode(text))
    print(f"원문: {len(text)}자, {n_tokens}토큰 (글자당 {n_tokens / len(text):.2f}토큰)")
    recursive_tok = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        separators=SEPARATORS,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=0,
        add_start_index=True,
    )
    results["재귀 300토큰/0"] = show_chunks("재귀 (토큰 기준)", split(recursive_tok, text))
    for name in ("재귀 300/0", "재귀 300토큰/0"):
        r = results[name]
        print(f"{name}: 청크 {r['count']}개, 평균 {r['avg']:.1f}자")

    # [6] 요약 표
    print("\n" + "=" * 70)
    print("[6] 요약")
    print(f"{'방식':<16}{'청크 수':>8}{'평균 글자':>10}{'최대 글자':>10}{'중간 끊김':>10}")
    for name, r in results.items():
        print(f"{name:<16}{r['count']:>8}{r['avg']:>10.1f}{r['max']:>10}{r['cut']:>10}")


if __name__ == "__main__":
    main()
