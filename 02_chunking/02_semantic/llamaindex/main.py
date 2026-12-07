"""
[주제] 의미 기반 분할(Semantic Chunking) — LlamaIndex

학습 목표
- 인접 문장 묶음의 임베딩 거리가 갑자기 커지는 곳(주제 전환)을 청크 경계로 삼는다.
- 임계값(백분위수)이 청크 수와 크기를 정하고, 청크 길이가 들쭉날쭉해진다는 것을 본다.
- 재귀 분할(SentenceSplitter)과 비교해 절 경계(## 제목)와 얼마나 맞는지 본다.

핵심 개념
- Node: LlamaIndex에서 Document를 나눈 조각(청크). 텍스트 + 메타데이터 + 앞뒤 관계를 가진다.
- SemanticSplitterNodeParser: 문장마다 앞뒤 buffer_size개 문장을 붙여 임베딩하고,
  이웃 묶음 사이 코사인 거리(1 - 유사도)가 전체 거리 분포의 N 백분위수를 넘는 곳에서 자른다.
  → 백분위수가 낮을수록 자르는 곳이 많아져 청크가 많고 작아진다.

실행: PYTHONIOENCODING=utf-8 uv run python 02_chunking/02_semantic/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import re
import statistics
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Document, Settings
from llama_index.core.node_parser import SemanticSplitterNodeParser, SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")  # 이 주제는 LLM을 쓰지 않는다.
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/chunking/it_security_handbook.md")
PERCENTILES = [80, 90, 95, 99]

# 문장 분리 정규식: 마침표·물음표·느낌표 뒤 공백(줄바꿈 포함)에서 자른다. LangChain 구현과 같은 식.
# - LlamaIndex 기본 분리기(split_by_sentence_tokenizer)는 NLTK punkt(영어 학습)를 쓴다.
#   "한다." 뒤에서는 대체로 자르지만, 영어 약어 규칙을 따르므로 한국어에서 경계가 예측하기 어렵다.
# - LangChain SemanticChunker 기본값은 r"(?<=[.?!])\s+"라서, 같은 식을 넘겨야 두 구현의 문장 단위가 같아진다.
# 주의: "## 1. 비밀번호 정책"의 "1." 뒤에서도 잘려 "## 1."이 한 문장이 된다(두 라이브러리 공통).
SENTENCE_REGEX = r"(?<=[.?!])\s+"


def split_korean_sentences(text: str) -> list[str]:
    """정규식으로 문장을 나눈다.

    SemanticSplitterNodeParser는 문장들을 ""로 이어 붙여 청크를 만든다(LangChain은 " "로 잇는다).
    re.split은 구분 공백을 버리므로, 그대로 두면 "한다.대문자"처럼 붙어 버린다.
    그래서 문장마다 공백 하나를 다시 붙여 LangChain과 같은 결과 텍스트가 되게 한다.
    """
    return [s + " " for s in re.split(SENTENCE_REGEX, text) if s.strip()]


def preview(text: str, n: int = 60) -> str:
    return text[:n].replace("\n", "⏎")


def print_nodes(nodes) -> None:
    """공통 출력 형식: 청크 번호, 글자 수, 앞 60자, 메타데이터 주요 키."""
    for i, node in enumerate(nodes, 1):
        text = node.text.strip()
        print(f"  [{i:02d}] {len(text):4d}자 | {preview(text)} | meta={list(node.metadata.keys())}")


def heading_match_rate(nodes) -> tuple[float, int]:
    """절 경계 일치 지표.

    - 비율: 청크 중 "## " 제목으로 시작하는 청크의 비율
    - 적중: 원문 ## 제목 6개 가운데 청크 시작 위치에 온 제목 수
    """
    starts = [n.text.lstrip() for n in nodes]
    hits = sum(s.startswith("## ") for s in starts)
    return hits / len(nodes), hits


def stats(nodes) -> dict:
    lengths = [len(n.text.strip()) for n in nodes]
    return {
        "count": len(lengths),
        "mean": statistics.mean(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "stdev": statistics.pstdev(lengths),
    }


def main() -> None:
    # 임베딩만 쓰는 주제이므로 LLM은 끈다. 기본값이 OpenAI라 그대로 두면 키 오류가 날 수 있다.
    Settings.llm = None
    embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    text = DATA_PATH.read_text(encoding="utf-8")
    # LlamaIndex는 메타데이터 문자열 길이만큼 chunk_size를 줄인다. source를 임베딩·LLM용 텍스트에서 빼야
    # 재귀 기준선이 실제로 300자 청크가 된다(01_fixed_and_recursive와 같은 방식).
    doc = Document(
        text=text,
        metadata={"source": str(DATA_PATH)},
        excluded_embed_metadata_keys=["source"],
        excluded_llm_metadata_keys=["source"],
    )
    headings = re.findall(r"^## .+$", text, flags=re.MULTILINE)
    print(f"원문 {len(text)}자, ## 제목 {len(headings)}개, 문장 {len(split_korean_sentences(text))}개\n")

    def semantic_nodes(percentile: int):
        # buffer_size=1: 각 문장에 앞뒤 1문장씩 붙여 임베딩 → 짧은 문장 하나 때문에 거리가 튀는 것을 줄인다.
        parser = SemanticSplitterNodeParser.from_defaults(
            embed_model=embed_model,
            breakpoint_percentile_threshold=percentile,
            buffer_size=1,
            sentence_splitter=split_korean_sentences,
        )
        return parser.get_nodes_from_documents([doc])

    # 1단계: 기본 임계값(95 백분위수)
    print("=== 1. 의미 분할 (percentile=95, buffer_size=1) ===")
    print_nodes(semantic_nodes(95))

    # 2단계: 임계값 비교. 백분위수마다 임베딩을 다시 계산한다(파서가 거리 목록을 노출하지 않음).
    # shortcut: 같은 문장 임베딩을 4번 계산한다, 문서가 커지면 거리 계산을 직접 구현해 캐시한다.
    print("\n=== 2. 백분위수별 청크 수·글자 수 ===")
    results = {p: semantic_nodes(p) for p in PERCENTILES}
    print(f"  {'pct':>4} | {'청크':>4} | {'평균':>6} | {'최소':>4} | {'최대':>4}")
    for p, nodes in results.items():
        s = stats(nodes)
        print(f"  {p:>4} | {s['count']:>4} | {s['mean']:>6.1f} | {s['min']:>4} | {s['max']:>4}")

    # 3단계: 절 경계 일치. 비교 기준은 01_fixed_and_recursive의 재귀 분할(크기 300, overlap 0).
    # SentenceSplitter의 chunk_size 기본 단위는 토큰이라, tokenizer=list로 글자 단위로 맞춘다(LangChain은 글자 기준).
    recursive = SentenceSplitter(
        chunk_size=300, chunk_overlap=0, paragraph_separator="\n\n", tokenizer=list
    ).get_nodes_from_documents([doc])
    print("\n=== 3. 절 경계(## 제목) 일치 ===")
    print(f"  {'방식':<16} | {'청크':>4} | {'## 시작 비율':>10} | 제목 적중")
    rows = [(f"semantic p{p}", nodes) for p, nodes in results.items()] + [("recursive 300", recursive)]
    for name, nodes in rows:
        rate, hits = heading_match_rate(nodes)
        print(f"  {name:<16} | {len(nodes):>4} | {rate:>10.0%} | {hits}/{len(headings)}")

    # 4단계: 요약. 의미 분할은 크기 제한이 없어 표준편차(길이 편차)가 커지는 경향이 있다.
    # 2단계 결과(rows)를 재사용하므로 임베딩을 다시 계산하지 않는다.
    print("\n=== 4. 요약: 의미 분할(백분위수별) vs 재귀 분할(300) ===")
    print(f"  {'방식':<16} | {'청크':>4} | {'표준편차':>8} | {'## 시작 비율':>10}")
    for name, nodes in rows:
        s = stats(nodes)
        rate, _ = heading_match_rate(nodes)
        print(f"  {name:<16} | {s['count']:>4} | {s['stdev']:>8.1f} | {rate:>10.0%}")


if __name__ == "__main__":
    main()
