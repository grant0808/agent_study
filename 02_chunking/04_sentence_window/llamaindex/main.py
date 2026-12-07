"""
[주제] 문장 윈도 청킹(Sentence Window) — LlamaIndex

학습 목표
- 문장 하나를 단위로 임베딩해 질문과 정확히 맞는 문장을 찾는다(검색은 작게).
- LLM에는 찾은 문장의 앞뒤 window 문장을 붙여 준다(답변 컨텍스트는 넓게).
  답의 뒷부분이 다음 문장에 있을 때 window가 왜 필요한지 원래 문장만 준 답변과 비교해 본다.
- LlamaIndex는 이 패턴을 내장 지원한다: SentenceWindowNodeParser + MetadataReplacementPostProcessor.
  (LangChain은 내장 기능이 없어 직접 구현한다 → ../langchain/main.py)

핵심 개념
- Node: LlamaIndex의 청크 단위. 여기서는 문장 1개 = Node 1개.
- SentenceWindowNodeParser: 문서를 문장 Node로 나누고, 각 Node의 metadata["window"]에
  앞뒤 window_size개 문장을 이어 붙인 텍스트, metadata["original_text"]에 원래 문장을 넣는다.
  두 키는 excluded_embed_metadata_keys에 자동으로 들어가 임베딩에는 원래 문장만 쓰인다.
- Node postprocessor: 검색 결과(NodeWithScore 목록)를 LLM에 넘기기 전에 고치는 단계.
  MetadataReplacementPostProcessor는 Node 본문을 metadata[target_metadata_key]로 바꿔 끼운다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 02_chunking/04_sentence_window/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Document, PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/chunking/it_security_handbook.md")
WINDOW_SIZE = 2  # 앞 2문장 + 문장 + 뒤 2문장
TOP_K = 2

QUESTIONS = [
    "로그인에 계속 실패하면 어떻게 돼?",  # 정답: 5번 연속 실패 시 30분 잠김 + 다음 문장의 내선 2040
    "SMS 인증을 왜 못 쓰게 됐어?",  # 정답: 심 스와핑 공격에 약해서, 2026년 1월부터
    "피싱 링크를 이미 눌렀으면?",  # 정답: 즉시 비밀번호 변경, 보안팀 긴급 번호 내선 9119
]

# 기본 영어 프롬프트 대신 한국어 프롬프트. {context_str}에 검색된 Node 본문들이 들어간다.
QA_PROMPT = PromptTemplate(
    "아래 문맥만 근거로 질문에 한국어로 짧게 답하라. 문맥에 없으면 모른다고 답하라.\n\n"
    "문맥:\n{context_str}\n\n질문: {query_str}\n답:"
)

SENTENCE_END = re.compile(r"(?<=[.?!])\s+")


def split_sentences(text: str) -> list[str]:
    """두 구현이 공유하는 문장 분리 규칙.

    - "#"로 시작하는 제목 줄은 다음 문장에 붙지 않도록 그대로 한 문장으로 둔다.
      (제목 끝에는 마침표가 없어 정규식만 쓰면 다음 문장과 합쳐지고, "## 1. 비밀번호"는 "1." 뒤에서 잘린다.)
    - 나머지 줄은 마침표·물음표·느낌표 뒤 공백에서 나눈다.
    - 빈 문자열은 버린다.
    """
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            sentences.append(line)
        else:
            sentences.extend(s for s in SENTENCE_END.split(line) if s.strip())
    return sentences


def preview(text: str, n: int = 60) -> str:
    """앞 n자, 줄바꿈은 ⏎로 보여 준다(청크 출력 공통 형식)."""
    return text[:n].replace("\n", "⏎")


def main() -> None:
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    # thinking=False: qwen3의 <think> 추론 출력을 끄고 답만 받는다. temperature=0으로 답을 고정한다.
    Settings.llm = Ollama(
        model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, request_timeout=300.0, thinking=False
    )

    # ── 1. [분할] 문장 Node + window 메타데이터 ─────────────────────
    print("=== 1. [분할] SentenceWindowNodeParser ===")
    document = Document(text=DATA_PATH.read_text(encoding="utf-8"))
    parser = SentenceWindowNodeParser.from_defaults(
        sentence_splitter=split_sentences,  # 기본 분리기 대신 LangChain 쪽과 같은 규칙을 쓴다.
        window_size=WINDOW_SIZE,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    nodes = parser.get_nodes_from_documents([document])
    print(f"문장 수: {len(nodes)}")
    for i, node in enumerate(nodes[:3], start=1):
        print(f"[{i}] {len(node.text)}자 | {preview(node.text)}")
        print(f"     window({len(node.metadata['window'])}자): {preview(node.metadata['window'], 200)}")
    # 파서가 window·original_text를 임베딩 입력에서 뺐는지 확인한다(빼지 않으면 window 전체가 임베딩된다).
    print(f"임베딩 제외 키: {nodes[0].excluded_embed_metadata_keys}")

    # ── 2. [검색] 문장 단위 검색 → window로 바꿔 끼우기 ──────────────
    print("\n=== 2. [검색] 문장 검색 + MetadataReplacementPostProcessor ===")
    # 이미 Node로 나눴으므로 from_documents가 아니라 Node를 바로 넣는다. 임베딩은 원래 문장만.
    index = VectorStoreIndex(nodes)
    retriever = index.as_retriever(similarity_top_k=TOP_K)
    replacer = MetadataReplacementPostProcessor(target_metadata_key="window")
    for q in QUESTIONS:
        print(f"\n질문: {q}")
        results = retriever.retrieve(q)
        # postprocessor는 Node 본문을 제자리에서 바꾼다. 원래 문장은 metadata["original_text"]에 남아 있다.
        for rank, r in enumerate(replacer.postprocess_nodes(results), start=1):
            print(f"  {rank}위 score={r.score:.4f}")
            print(f"     문장  : {r.node.metadata['original_text']}")
            print(f"     window: {preview(r.node.get_content(), 300)}")

    # ── 3. [답변] window 컨텍스트 vs 원래 문장만 ─────────────────────
    # 같은 검색기에 postprocessor 유무만 다르게 해서 LLM이 받는 컨텍스트 차이만 비교한다.
    print("\n=== 3. [답변] window 컨텍스트 vs 문장만 ===")
    window_engine = index.as_query_engine(
        similarity_top_k=TOP_K, node_postprocessors=[replacer], text_qa_template=QA_PROMPT
    )
    sentence_engine = index.as_query_engine(similarity_top_k=TOP_K, text_qa_template=QA_PROMPT)
    for q in QUESTIONS:
        print(f"\n질문: {q}")
        print(f"  [window] {str(window_engine.query(q)).strip()}")
        print(f"  [문장만] {str(sentence_engine.query(q)).strip()}")


if __name__ == "__main__":
    main()
