"""
[주제] 메타데이터 추출과 필터 검색 — LangChain

학습 목표
- 로더가 자동으로 붙이는 메타데이터(파일 경로, 쪽 번호)와 LLM이 내용을 읽고 뽑는 메타데이터
  (문서 종류, 담당 부서, 키워드)의 차이를 본다.
- 메타데이터는 임베딩되지 않고 검색 결과를 거르는 조건(필터)으로 쓰인다. 필터가 의미 검색만으로
  생기는 오답을 막는 것을 필터 없음/필터 결과를 나란히 놓고 확인한다.
- LangChain에는 LlamaIndex의 "추출기 파이프라인"(IngestionPipeline + Extractor) 같은 전용 장치가 없다.
  대신 구조화 출력(with_structured_output)으로 문서마다 직접 호출해 metadata dict에 합친다.

핵심 개념
- Document.metadata: 그냥 파이썬 dict. 로더가 채운 값 위에 우리가 원하는 키를 update로 얹으면 된다.
- with_structured_output(DocMeta): LLM을 "DocMeta 객체를 돌려주는 Runnable"로 감싼다.
- InMemoryVectorStore의 filter: dict 조건이 아니라 `Document -> bool` 함수를 받는다.

실행: PYTHONIOENCODING=utf-8 uv run python 01_parsing/03_metadata_extraction/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
from pathlib import Path
from typing import Literal

import pymupdf4llm
from dotenv import load_dotenv
from langchain_community.document_loaders import BSHTMLLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel, Field

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_DIR = Path("data/parsing")
HEAD_CHARS = 1500  # LLM에는 문서 앞부분만 보낸다. 종류·부서는 보통 앞에서 드러나고, 호출 비용이 줄어든다.
TOP_K = 2
EXPECTED_TYPE = {
    "remote_work_policy.txt": "정책",
    "onboarding_guide.md": "가이드",
    "benefits_faq.html": "FAQ",
    "q3_report.pdf": "보고서",
}
QUERIES = [  # (질문, 필터로 쓸 doc_type). 기대 1위: html, pdf, md
    ("회사에서 지원하는 돈은 얼마인가?", "FAQ"),
    ("매출은 얼마나 늘었나?", "보고서"),
    ("첫날 어디로 가야 하나?", "가이드"),
]


# 추출 스키마. Field description은 LlamaIndex 구현과 글자 단위로 같다(같은 지시로 비교하기 위해).
# with_structured_output이 이 설명을 JSON 스키마에 넣어 LLM에 전달한다.
class DocMeta(BaseModel):
    doc_type: Literal["정책", "가이드", "FAQ", "보고서"] = Field(description="문서 종류")
    department: str = Field(description='담당 부서(예: 인사팀). 문서에 없으면 "미상"')
    keywords: list[str] = Field(description="핵심 키워드 3개")


def load_documents() -> list[Document]:
    """형식별 로더로 4개 파일을 읽는다. 청킹은 하지 않으므로 파일 1개 = 문서 1개."""
    docs = []
    docs += TextLoader(str(DATA_DIR / "remote_work_policy.txt"), encoding="utf-8").load()
    docs += TextLoader(str(DATA_DIR / "onboarding_guide.md"), encoding="utf-8").load()
    docs += BSHTMLLoader(str(DATA_DIR / "benefits_faq.html"), open_encoding="utf-8").load()
    # PDF: LangChain에는 pymupdf4llm 내장 로더가 없어(별도 패키지 langchain-pymupdf4llm 미설치)
    # pymupdf4llm을 직접 불러 Document로 감싼다. page_chunks=True면 쪽마다 메타데이터(쪽 번호 등)를 준다.
    for page in pymupdf4llm.to_markdown(str(DATA_DIR / "q3_report.pdf"), page_chunks=True):
        meta = {k: v for k, v in page["metadata"].items() if v not in ("", None)}  # 빈 PDF 속성 제거
        docs.append(Document(page_content=page["text"], metadata=meta))
    return docs


def file_name(doc: Document) -> str:
    # 로더마다 경로 키 이름이 다르다(TextLoader/BSHTMLLoader: source, pymupdf4llm: file_path).
    return Path(doc.metadata.get("source") or doc.metadata["file_path"]).name


def print_hits(title: str, hits: list[tuple[Document, float]]) -> None:
    print(f"  [{title}]")
    for d, score in hits:
        print(f"    {score:.4f} | {file_name(d):<24} | {d.metadata['doc_type']}")


def main() -> None:
    llm = ChatOllama(
        model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False,
        num_predict=512,  # 출력 토큰 상한: 키워드 반복 생성이 생겨도 GPU를 오래 붙잡지 않게 하는 안전장치
    )
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 1. 로더가 자동으로 붙인 메타데이터: 파일 위치·쪽 번호처럼 "파일 바깥 정보"뿐, 내용의 의미는 없다.
    print("=== 1. 자동 메타데이터 (로더가 붙임) ===")
    docs = load_documents()
    for d in docs:
        print(f"- {file_name(d)} ({len(d.page_content)}자): {d.metadata}")

    # 2. LLM 메타데이터 추출: 내용을 읽어야 알 수 있는 정보(종류·부서·키워드)를 LLM이 채운다.
    #    LangChain은 전용 추출기 없이 "구조화 출력 + for 문 + dict.update"로 직접 태깅한다.
    print("\n=== 2. LLM 메타데이터 추출 (with_structured_output) ===")
    extractor = llm.with_structured_output(DocMeta)
    for d in docs:
        # 스키마의 "3개"는 설명일 뿐 강제가 아니라서, 8B 모델은 키워드를 수십 개씩 나열하다
        # 토큰 한도까지 가기도 한다. 그래서 프롬프트에서 한 번 더 못박고, 코드에서 3개로 자른다.
        meta: DocMeta = extractor.invoke(
            "다음 사내 문서를 읽고 메타데이터를 추출하라. keywords는 정확히 3개만 쓴다.\n\n"
            + d.page_content[:HEAD_CHARS]
        )
        meta.keywords = meta.keywords[:3]
        d.metadata.update(meta.model_dump())
    for d in docs:
        print(f"- {file_name(d)}: {d.metadata}")

    print("\n[doc_type 기대값 확인]")
    for d in docs:
        name = file_name(d)
        got, want = d.metadata["doc_type"], EXPECTED_TYPE[name]
        print(f"  {name:<24} 추출={got:<4} 기대={want:<4} → {got == want}")

    # 3. 저장소 구성: InMemoryVectorStore는 page_content만 임베딩하고 metadata는 옆에 보관만 한다.
    #    (LlamaIndex는 기본으로 metadata를 임베딩 입력에 섞으므로 excluded_embed_metadata_keys로 빼야 한다.)
    print("\n=== 3. 저장소 구성 ===")
    store = InMemoryVectorStore.from_documents(docs, emb)
    print(f"문서 {len(docs)}개 임베딩 완료 (임베딩 입력 = 본문만)")

    # 4. 필터 없음 vs 필터: 필터는 유사도 계산 전에 후보를 doc_type으로 거른다.
    print("\n=== 4. 필터 없음 vs 메타데이터 필터 (top_k=2) ===")
    for q, want_type in QUERIES:
        print(f"Q: {q}")
        print_hits("필터 없음", store.similarity_search_with_score(q, k=TOP_K))
        print_hits(
            f'필터 doc_type == "{want_type}"',
            store.similarity_search_with_score(
                q, k=TOP_K, filter=lambda d, t=want_type: d.metadata["doc_type"] == t
            ),
        )


if __name__ == "__main__":
    main()
