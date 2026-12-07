"""
[주제] 의미 기반 분할(Semantic Chunking) — LangChain

학습 목표
- 의미 분할은 인접 문장 임베딩의 거리가 갑자기 커지는 곳(주제 전환)을 경계로 삼는다.
- 임계값(백분위수)이 청크 수와 크기를 정하며, 청크 길이가 들쭉날쭉해진다.
- 재귀 분할과 비교해 절 경계(## 제목)와 얼마나 맞는지 본다.

핵심 개념
- SemanticChunker(langchain_experimental): 문장 분리 → 문장마다 앞뒤 buffer_size개 문장을 붙여 임베딩
  → 인접 임베딩 사이 코사인 거리(1 - 유사도) 계산 → 거리가 임계값보다 큰 지점에서 자른다.
- breakpoint_threshold_type="percentile": 모든 인접 거리 중 N번째 백분위수를 임계값으로 쓴다.
  N이 높을수록 "아주 큰 거리"에서만 자르므로 청크 수가 줄고 청크가 커진다.

실행: PYTHONIOENCODING=utf-8 uv run python 02_chunking/02_semantic/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
import re
import statistics
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/chunking/it_security_handbook.md")
PERCENTILES = [80, 90, 95, 99]

# 한국어 문장은 "다." 처럼 마침표로 끝나고 뒤에 공백·줄바꿈이 온다.
# SemanticChunker의 기본 sentence_split_regex도 이 정규식과 같다(마침표·물음표·느낌표 뒤 공백).
# 영어 전용 토크나이저(NLTK 등)가 아니라 단순 정규식이라 한국어에도 그대로 통한다.
# 다만 "## 1. 비밀번호 정책"의 "1." 뒤 공백에서도 잘려 "## 1."이 한 문장이 된다.
# 그래서 경계가 "## 1."과 "비밀번호 정책" 사이에 생기면 제목 번호와 제목 이름이 다른 청크로 갈라질 수 있다.
# LlamaIndex 기본 분리기(punkt 기반 split_by_sentence_tokenizer)와 조건을 맞추려고 명시적으로 넘긴다.
SENTENCE_SPLIT_REGEX = r"(?<=[.?!])\s+"


def preview(text: str, n: int = 60) -> str:
    return text[:n].replace("\n", "⏎")


def print_chunks(docs: list[Document]) -> None:
    """공통 출력 형식: 번호, 글자 수, 앞 60자, 메타데이터 주요 키."""
    for i, d in enumerate(docs, start=1):
        print(f"  [{i:02d}] {len(d.page_content):4d}자 | {preview(d.page_content)} | {d.metadata}")


def stats(docs: list[Document]) -> dict:
    lens = [len(d.page_content) for d in docs]
    # 절 경계 일치: 청크가 "## " 제목으로 시작하면 절 경계에서 잘린 것이다.
    heading_starts = sum(d.page_content.lstrip().startswith("## ") for d in docs)
    return {
        "n": len(docs),
        "mean": statistics.mean(lens),
        "min": min(lens),
        "max": max(lens),
        "std": statistics.pstdev(lens),
        "heading_starts": heading_starts,
        "heading_ratio": heading_starts / len(docs),
    }


def make_chunker(embeddings: OllamaEmbeddings, percentile: float) -> SemanticChunker:
    return SemanticChunker(
        embeddings,
        buffer_size=1,  # 각 문장을 앞뒤 1문장과 묶어 임베딩 → 짧은 문장 하나 때문에 생기는 잡음을 줄인다
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=percentile,
        sentence_split_regex=SENTENCE_SPLIT_REGEX,
    )


def main() -> None:
    # 원문이 "다.\n"으로 끝나 re.split 결과 끝에 빈 문장이 생기고, SemanticChunker는 이를 거르지 않아 인접 거리가 1개 늘어난다. strip으로 막는다.
    text = DATA_PATH.read_text(encoding="utf-8").strip()
    n_headings = text.count("\n## ")
    print(f"원문: {DATA_PATH} ({len(text)}자, ## 절 {n_headings}개)")

    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    metadata = [{"source": str(DATA_PATH)}]

    # 참고: add_start_index=True는 text.find(청크)로 위치를 찾는데, SemanticChunker는 문장을 " "로 다시 이어 붙여
    # 원문의 줄바꿈("\n\n")이 공백으로 바뀌므로 위치를 못 찾을 수 있다. 그래서 여기서는 쓰지 않는다.

    # 1. 기본 임계값(백분위수 95)
    print("\n=== 1. 의미 분할 (percentile 95, buffer_size=1) ===")
    # 문장 분리 결과를 먼저 보여 준다. 임베딩·거리 계산의 단위가 이 문장들이다.
    sentences = [s for s in re.split(SENTENCE_SPLIT_REGEX, text) if s]
    print(f"문장 수: {len(sentences)} → 인접 거리 {len(sentences) - 1}개 중 상위 5%를 경계로 쓴다")
    docs95 = make_chunker(embeddings, 95).create_documents([text], metadatas=metadata)
    print_chunks(docs95)

    # 2. 임계값 비교. 매번 문장 임베딩을 다시 계산한다(SemanticChunker에 임베딩 캐시가 없음, 문서가 작아 감수).
    print("\n=== 2. 백분위수별 청크 수·글자 수 ===")
    print(f"{'pct':>4} | {'청크수':>5} | {'평균':>6} | {'최소':>4} | {'최대':>4}")
    results: dict[str, dict] = {}
    for pct in PERCENTILES:
        docs = docs95 if pct == 95 else make_chunker(embeddings, pct).create_documents([text], metadatas=metadata)
        s = stats(docs)
        results[f"semantic p{pct}"] = s
        print(f"{pct:>4} | {s['n']:>5} | {s['mean']:>6.1f} | {s['min']:>4} | {s['max']:>4}")

    # 3. 절 경계 일치. 비교 기준: 01_fixed_and_recursive의 재귀 분할(크기 300, overlap 0, 같은 구분자)
    recursive = RecursiveCharacterTextSplitter(
        separators=["\n## ", "\n\n", "\n", ". ", " ", ""], chunk_size=300, chunk_overlap=0
    )
    rec_docs = recursive.create_documents([text], metadatas=metadata)
    results["recursive 300"] = stats(rec_docs)

    print(f"\n=== 3. 절 경계 일치 (## 제목으로 시작하는 청크 비율, 원문 제목 {n_headings}개) ===")
    for name, s in results.items():
        print(f"  {name:<14}: {s['heading_starts']}/{s['n']} 청크 = {s['heading_ratio']:.0%}"
              f" (제목 {n_headings}개 중 {s['heading_starts']}개가 청크 시작)")
    print("  재귀 분할 청크:")
    print_chunks(rec_docs)

    # 4. 요약
    print("\n=== 4. 요약 ===")
    print(f"{'방식':<14} | {'청크수':>5} | {'평균':>6} | {'표준편차':>7} | {'절 경계 일치율':>8}")
    for name, s in results.items():
        print(f"{name:<14} | {s['n']:>5} | {s['mean']:>6.1f} | {s['std']:>7.1f} | {s['heading_ratio']:>8.0%}")


if __name__ == "__main__":
    main()
