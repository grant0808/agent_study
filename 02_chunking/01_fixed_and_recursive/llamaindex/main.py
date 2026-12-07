"""
[주제] 고정 길이 분할 vs 재귀 분할 — LlamaIndex

학습 목표
- 고정 길이 분할은 문장·절 중간을 자르고, 재귀 분할은 구분자 우선순위를 따라 경계를 지킨다.
- overlap은 경계에서 잘린 문맥을 이어 주지만 청크 수와 중복 글자(저장량)를 늘린다.
- 크기 단위가 라이브러리마다 다르다. LlamaIndex 분할기의 기본 단위는 "토큰"(tiktoken)이라,
  LangChain(기본 글자 수)과 같은 chunk_size=300을 줘도 청크 크기가 다르다.

핵심 개념
- NodeParser: Document → List[Node]. Node는 LlamaIndex의 청크 단위로, 본문과 metadata,
  원문 위치(start_char_idx/end_char_idx), 앞뒤 Node 관계를 가진다.
- TokenTextSplitter: separator(기본 " ") → backup_separators(기본 ["\n"]) → 글자 순으로 쪼갠 뒤
  chunk_size까지 다시 합친다. 단어 경계를 지키는 "고정 길이" 분할기다.
- SentenceSplitter: 문단(paragraph_separator) → 문장(punkt 문장 분리기) → 쉼표 등(정규식)
  → 단어(separator) → 글자 순으로 쪼갠다. LangChain RecursiveCharacterTextSplitter에 대응한다.
  단, 구분자를 사용자가 목록으로 주는 방식이 아니어서 "## " 절 제목을 최우선 경계로 둘 수 없다.
- tokenizer: 크기를 재는 함수. 기본은 tiktoken(cl100k_base), `tokenizer=list`를 주면
  "글자 1개 = 토큰 1개"가 되어 글자 수 기준이 된다.

실행 미검증: 사용자 결정으로 이 파일은 실행하지 않았다(py_compile·import 확인만 함).
실행: PYTHONIOENCODING=utf-8 uv run python 02_chunking/01_fixed_and_recursive/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
from pathlib import Path

import tiktoken
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter, TokenTextSplitter
from llama_index.core.schema import BaseNode

# LLM·임베딩을 쓰지 않는 주제라 Settings.llm 설정이 필요 없다(분할기는 모델을 부르지 않는다).
DATA = Path("data/chunking/it_security_handbook.md")
CHUNK_SIZE = 300
OVERLAP = 50
# 청크 끝 문자가 이 중 하나면 "문장·줄 경계에서 끝났다"고 본다(명세 규칙).
CLEAN_ENDINGS = (".", "다", ")", "\n")


def load_document() -> Document:
    """원문을 Document 하나로 만든다.

    LlamaIndex 분할기는 metadata를 본문 앞에 붙여 쓸 것을 대비해 metadata 길이만큼
    chunk_size를 줄인다. file_name을 임베딩·LLM용 metadata에서 빼 두어 크기 계산에
    끼어들지 않게 한다(LangChain과 같은 조건으로 비교하기 위해).
    """
    return Document(
        text=DATA.read_text(encoding="utf-8"),
        metadata={"file_name": DATA.name},
        excluded_embed_metadata_keys=["file_name"],
        excluded_llm_metadata_keys=["file_name"],
    )


def stats(nodes: list[BaseNode]) -> tuple[int, float, int]:
    lengths = [len(n.get_content()) for n in nodes]
    return len(lengths), sum(lengths) / len(lengths), max(lengths)


def mid_sentence_count(nodes: list[BaseNode]) -> int:
    """끝 문자가 문장·줄 경계가 아닌 청크 수 = 문장 중간에서 끊긴 청크 수."""
    return sum(1 for n in nodes if not n.get_content().endswith(CLEAN_ENDINGS))


def show(title: str, nodes: list[BaseNode]) -> None:
    """청크 번호, 글자 수, 앞 60자, 주요 메타데이터(파일명·원문 위치)를 출력한다."""
    count, avg, mx = stats(nodes)
    print(f"\n### {title}")
    print(f"청크 수: {count} | 평균 글자 수: {avg:.1f} | 최대 글자 수: {mx}")
    for i, n in enumerate(nodes):
        text = n.get_content()
        head = text[:60].replace("\n", "⏎")
        print(
            f"  [{i:02d}] {len(text):3d}자 | {head} | "
            f"file_name={n.metadata.get('file_name')}, "
            f"char_idx={n.start_char_idx}~{n.end_char_idx}"
        )


def main() -> None:
    doc = load_document()
    results: dict[str, list[BaseNode]] = {}

    print("=" * 70)
    print(f"1단계: [고정 길이] 크기 {CHUNK_SIZE}글자, overlap 0")
    print("=" * 70)
    # 명세의 separator=""는 LlamaIndex에서 ValueError("empty separator")가 난다(str.split("")).
    # 그래서 원문에 없는 문자("\x00")를 separator로 주고 backup_separators를 비워,
    # 바로 마지막 단계인 "글자 단위 쪼개기"로 떨어지게 했다. 이게 LangChain
    # CharacterTextSplitter(separator="")와 같은 순수 고정 길이 분할이다.
    # keep_whitespaces=True: 기본값(False)은 청크 앞뒤 공백을 strip해 300자가 안 되는 청크가 생긴다.
    # 주의: TokenTextSplitter는 metadata가 비어 있어도 서식용 2토큰(DEFAULT_METADATA_FORMAT_LEN)을
    # 항상 떼어 두므로 실제 청크 최대 크기는 298글자다(SentenceSplitter는 이 2를 빼지 않는다).
    fixed = TokenTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=0,
        separator="\x00",
        backup_separators=[],
        keep_whitespaces=True,
        tokenizer=list,  # 글자 1개 = 1 "토큰" → 글자 수 기준
    )
    results["고정 길이(글자)"] = fixed.get_nodes_from_documents([doc])
    show("TokenTextSplitter(글자 단위, 구분자 없음)", results["고정 길이(글자)"])

    print("\n" + "=" * 70)
    print(f"2단계: [재귀] 크기 {CHUNK_SIZE}글자, overlap 0")
    print("=" * 70)
    # SentenceSplitter는 문단("\n\n") → 문장 → 쉼표 → 단어 순으로 경계를 찾는다.
    # "## " 절 제목을 따로 우선하지는 않는다(LangChain 쪽은 separators 첫 항목이 "\n## ").
    recursive = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=0,
        paragraph_separator="\n\n",
        tokenizer=list,
    )
    results["재귀(글자)"] = recursive.get_nodes_from_documents([doc])
    show("SentenceSplitter(글자 단위)", results["재귀(글자)"])

    print("\n" + "=" * 70)
    print(f"3단계: [overlap] 2단계 재귀 분할을 overlap {OVERLAP}글자로")
    print("=" * 70)
    recursive_ov = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=OVERLAP,
        paragraph_separator="\n\n",
        tokenizer=list,
    )
    results[f"재귀+overlap{OVERLAP}(글자)"] = recursive_ov.get_nodes_from_documents([doc])
    show(f"SentenceSplitter(글자 단위, overlap {OVERLAP})", results[f"재귀+overlap{OVERLAP}(글자)"])
    # 비율이 1보다 크면 그만큼 같은 글자가 여러 청크에 중복 저장된다는 뜻이다.
    for name in ("재귀(글자)", f"재귀+overlap{OVERLAP}(글자)"):
        total = sum(len(n.get_content()) for n in results[name])
        print(f"{name}: 청크 {len(results[name])}개, 청크 글자 합 / 원문 글자 수 = "
              f"{total} / {len(doc.text)} = {total / len(doc.text):.3f}")

    print("\n" + "=" * 70)
    print("4단계: [경계 점검] 문장 중간에서 끝난 청크 수")
    print("=" * 70)
    print(f"(끝 문자가 {CLEAN_ENDINGS!r} 중 하나가 아니면 문장 중간 끊김으로 센다)")
    for name, nodes in results.items():
        bad = [n.get_content()[-15:].replace("\n", "⏎") for n in nodes
               if not n.get_content().endswith(CLEAN_ENDINGS)]
        print(f"{name}: {len(bad)}/{len(nodes)}개  예: {bad[:3]}")

    print("\n" + "=" * 70)
    print(f"5단계: [단위 차이] chunk_size={CHUNK_SIZE}를 LlamaIndex 기본 단위(토큰)로")
    print("=" * 70)
    # tokenizer를 주지 않으면 LlamaIndex 기본 토크나이저(tiktoken, gpt-3.5-turbo = cl100k_base)로 잰다.
    # 한국어는 글자 1개가 토큰 1개 이상인 경우가 많아, 토큰 300개는 글자 300개와 크기가 다르다.
    enc = tiktoken.get_encoding("cl100k_base")
    print(f"원문: {len(doc.text)}글자, {len(enc.encode(doc.text))}토큰(cl100k_base)")
    results["재귀(토큰, 기본)"] = SentenceSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=0, paragraph_separator="\n\n"
    ).get_nodes_from_documents([doc])
    for name in ("재귀(글자)", "재귀(토큰, 기본)"):
        count, avg, _ = stats(results[name])
        print(f"{name}: 청크 {count}개, 평균 {avg:.1f}글자")

    print("\n" + "=" * 70)
    print("6단계: [요약]")
    print("=" * 70)
    print(f"{'방식':<22}{'청크 수':>8}{'평균 글자':>10}{'최대 글자':>10}{'중간 끊김':>10}")
    for name, nodes in results.items():
        count, avg, mx = stats(nodes)
        print(f"{name:<22}{count:>8}{avg:>10.1f}{mx:>10}{mid_sentence_count(nodes):>10}")


if __name__ == "__main__":
    main()
