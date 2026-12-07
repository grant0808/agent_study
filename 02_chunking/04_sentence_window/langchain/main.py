"""
[주제] Sentence Window 검색 — LangChain

학습 목표
- 문서를 문장 하나 단위로 임베딩해 질문과 정밀하게 맞추고, LLM에는 그 문장의 앞뒤 window 문장을
  붙여 준다. "검색 단위(작게)"와 "답변 컨텍스트 단위(넓게)"를 분리하는 것이 핵심이다.
- LlamaIndex는 SentenceWindowNodeParser + MetadataReplacementPostProcessor로 이 기능을 내장한다.
  LangChain에는 내장 기능이 없어서 직접 만든다:
  1) 문장 Document의 metadata["window"]에 앞뒤 문장을 미리 넣어 두고
  2) 검색 후 page_content를 metadata["window"]로 바꿔 끼운다.

핵심 개념
- Document: page_content(문자열) + metadata(dict). 벡터 저장소는 page_content만 임베딩하므로
  metadata에 넣은 window는 검색 점수에 영향을 주지 않는다(LlamaIndex의 excluded_embed_metadata_keys에 해당).
- InMemoryVectorStore.similarity_search_with_score: (Document, 코사인 유사도) 목록을 돌려준다.

실행: PYTHONIOENCODING=utf-8 uv run python 02_chunking/04_sentence_window/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/chunking/it_security_handbook.md")
WINDOW_SIZE = 2  # 앞 2문장 + 문장 + 뒤 2문장
TOP_K = 2
QUESTIONS = [
    "로그인에 계속 실패하면 어떻게 돼?",  # 정답: 5번 실패 → 30분 잠김, 내선 2040 (뒷부분이 다음 문장)
    "SMS 인증을 왜 못 쓰게 됐어?",  # 정답: 심 스와핑 공격에 약함, 2026년 1월부터
    "피싱 링크를 이미 눌렀으면?",  # 정답: 즉시 비밀번호 변경, 내선 9119
]
SENTENCE_RE = re.compile(r"(?<=[.?!])\s+")


def split_sentences(text: str) -> list[str]:
    """명세의 공통 문장 분리 규칙. LlamaIndex 구현의 sentence_splitter와 같은 함수다.

    - 줄 단위로 먼저 본다. "#"로 시작하는 제목 줄은 문장 분리 없이 그대로 한 문장으로 둔다.
      (그냥 정규식만 쓰면 "## 1. 비밀번호 정책"이 "1." 뒤에서 잘리고 본문 첫 문장과 섞인다.)
    - 나머지 줄은 마침표·물음표·느낌표 뒤 공백에서 나눈다.
    - 빈 문자열(빈 줄)은 버린다.
    """
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            sentences.append(line)
            continue
        sentences.extend(s.strip() for s in SENTENCE_RE.split(line) if s.strip())
    return sentences


def build_sentence_documents(sentences: list[str]) -> list[Document]:
    """문장마다 Document를 만들고, metadata에 window(앞뒤 WINDOW_SIZE 문장)를 미리 저장한다.

    LangChain에는 SentenceWindowNodeParser 같은 내장 분할기가 없어 직접 구현한 부분이다.
    window 문장은 LlamaIndex와 같게 공백 한 칸으로 잇는다.
    """
    docs = []
    for i, sentence in enumerate(sentences):
        lo, hi = max(0, i - WINDOW_SIZE), min(len(sentences), i + WINDOW_SIZE + 1)
        docs.append(
            Document(
                page_content=sentence,  # 임베딩되는 것은 이 문장 하나뿐
                metadata={
                    "sentence_index": i,
                    "window": " ".join(sentences[lo:hi]),
                    "original_text": sentence,
                },
            )
        )
    return docs


def replace_with_window(docs: list[Document]) -> list[Document]:
    """검색된 문장 Document의 page_content를 metadata["window"]로 바꿔 끼운다.

    LlamaIndex MetadataReplacementPostProcessor(target_metadata_key="window")를 직접 구현한 것이다.
    원본 Document를 바꾸지 않도록 새 Document를 만든다(저장소 안의 객체가 오염되지 않게).
    """
    return [Document(page_content=d.metadata["window"], metadata=d.metadata) for d in docs]


def preview(text: str, n: int = 60) -> str:
    return text[:n].replace("\n", "⏎")


def print_chunk(no: int, doc: Document) -> None:
    """공통 청크 출력 형식: 번호, 글자 수, 앞 60자, 주요 메타데이터."""
    print(f"  [{no}] {len(doc.page_content)}자 | {preview(doc.page_content)}")
    print(f"      sentence_index={doc.metadata['sentence_index']}")
    print(f"      window({len(doc.metadata['window'])}자): {doc.metadata['window']}")


def main() -> None:
    # ── 1. [분할] 문장 단위로 나누고 window를 metadata에 담는다 ──
    text = DATA_PATH.read_text(encoding="utf-8")
    sentences = split_sentences(text)
    docs = build_sentence_documents(sentences)
    print(f"=== 1. 분할: 문장 {len(docs)}개 (window_size={WINDOW_SIZE}) ===")
    for i, doc in enumerate(docs[:3]):
        print_chunk(i, doc)

    # ── 2. [검색] 문장만 임베딩해 찾고, 결과를 window로 바꿔 끼운다 ──
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    store = InMemoryVectorStore.from_documents(docs, embeddings)

    # reasoning=False: qwen3의 <think> 추론을 끄고 최종 답만 받는다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "아래 컨텍스트만 근거로 한국어로 짧게 답하라. 컨텍스트에 없으면 모른다고 답하라.\n\n컨텍스트:\n{context}"),
            ("human", "{question}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()  # LCEL: 프롬프트 → LLM → 문자열

    for q in QUESTIONS:
        print(f"\n=== 2. 검색: {q} (top_k={TOP_K}) ===")
        hits = store.similarity_search_with_score(q, k=TOP_K)
        sentence_docs = [d for d, _ in hits]
        window_docs = replace_with_window(sentence_docs)
        for rank, ((d, score), w) in enumerate(zip(hits, window_docs), 1):
            print(f"  #{rank} score={score:.4f} sentence_index={d.metadata['sentence_index']}")
            print(f"     원래 문장: {d.page_content}")
            print(f"     window   : {w.page_content}")

        # ── 3. [답변] window 컨텍스트 vs 원래 문장 컨텍스트 ──
        window_ctx = "\n\n".join(d.page_content for d in window_docs)
        sentence_ctx = "\n\n".join(d.page_content for d in sentence_docs)
        print("\n=== 3. 답변 ===")
        print(f"  [window 컨텍스트]   {chain.invoke({'context': window_ctx, 'question': q})}")
        print(f"  [원래 문장 컨텍스트] {chain.invoke({'context': sentence_ctx, 'question': q})}")


if __name__ == "__main__":
    main()
