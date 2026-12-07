"""
[주제] 메타데이터 추출과 필터 검색 — LlamaIndex

학습 목표
- 로더가 자동으로 붙이는 메타데이터(파일 이름, 쪽 번호)와 LLM이 내용을 읽고 뽑는 메타데이터
  (문서 종류, 담당 부서, 키워드)의 차이를 본다.
- 메타데이터는 임베딩되지 않고 검색 결과를 거르는 조건(필터)으로 쓰인다.
  필터가 의미 검색만으로 생기는 오답을 막는 것을 확인한다.
- LlamaIndex의 추출기 파이프라인(IngestionPipeline + Extractor)으로 메타데이터를 붙인다.

핵심 개념
- Extractor(BaseExtractor): 노드 목록을 받아 노드마다 메타데이터 dict를 돌려주는 변환 단계.
  IngestionPipeline이 돌려받은 dict를 node.metadata에 합쳐 준다.
- IngestionPipeline: 문서 → [변환1, 변환2, ...] → 노드. 보통 [분할기, 추출기, 임베딩]을 잇지만
  이 주제는 청킹을 하지 않으므로 [추출기] 하나만 둔다(문서 1개 = 노드 1개).
- MetadataFilters: 검색 전에 metadata 조건으로 후보를 좁힌 뒤 그 안에서 top_k를 고른다.

실행: PYTHONIOENCODING=utf-8 uv run python 01_parsing/03_metadata_extraction/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
from typing import Literal, Sequence

import pymupdf4llm
from dotenv import load_dotenv
from llama_index.core import PromptTemplate, Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.extractors import BaseExtractor
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.llms import LLM
from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.readers.file import HTMLTagReader
from pydantic import BaseModel, Field

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_DIR = "data/parsing"
HEAD_CHARS = 1500  # LLM에 보내는 문서 앞부분 길이
TOP_K = 2

EXPECTED_DOC_TYPE = {
    "remote_work_policy.txt": "정책",
    "onboarding_guide.md": "가이드",
    "benefits_faq.html": "FAQ",
    "q3_report.pdf": "보고서",
}
# (질문, 필터에 쓸 doc_type, 필터 결과 1위로 기대하는 파일)
QUESTIONS = [
    ("회사에서 지원하는 돈은 얼마인가?", "FAQ", "benefits_faq.html"),
    ("매출은 얼마나 늘었나?", "보고서", "q3_report.pdf"),
    ("첫날 어디로 가야 하나?", "가이드", "onboarding_guide.md"),
]


# ---------------------------------------------------------------------------
# 추출 스키마: LangChain 구현과 같은 정의(description 글자 단위로 같음).
# description은 JSON 스키마에 실려 LLM에게 "각 필드에 무엇을 넣을지" 알려 준다.
# ---------------------------------------------------------------------------
class DocMeta(BaseModel):
    doc_type: Literal["정책", "가이드", "FAQ", "보고서"] = Field(description="문서 종류")
    department: str = Field(description="담당 부서(예: 인사팀). 문서에 없으면 \"미상\"")
    keywords: list[str] = Field(description="핵심 키워드 3개")


# "keywords는 정확히 3개"를 프롬프트에 꼭 적는다. description("핵심 키워드 3개")만으로는 개수가 강제되지 않아
# qwen3:8b가 같은 키워드를 컨텍스트가 찰 때까지 반복했다(JSON 스키마 강제는 형식만 지키고 개수는 안 막는다).
EXTRACT_PROMPT = PromptTemplate(
    # LangChain 구현과 글자 단위로 같은 문구(공정한 비교를 위해).
    "다음 사내 문서를 읽고 메타데이터를 추출하라. keywords는 정확히 3개만 쓴다.\n\n{text}"
)


class DocMetaExtractor(BaseExtractor):
    """DocMeta 스키마로 문서마다 메타데이터를 뽑는 사용자 정의 추출기.

    LlamaIndex 내장 추출기와의 관계
    - KeywordExtractor, TitleExtractor, SummaryExtractor, QuestionsAnsweredExtractor는 모두
      BaseExtractor를 상속하고 aextract()에서 LLM에 자유 텍스트 프롬프트를 보내 값 1개
      (예: excerpt_keywords="a, b, c")를 문자열로 받는다. 정해진 선택지(doc_type)나 여러 필드를
      한 번에 타입대로 받으려면 직접 만들어야 한다.
    - 내장 PydanticProgramExtractor도 Pydantic 스키마를 쓰지만 Program 객체를 따로 만들어 넘겨야 한다.
      여기서는 구조가 한눈에 보이도록 BaseExtractor를 직접 상속해 aextract()만 구현했다.
    """

    llm: LLM = Field(description="구조화 출력을 낼 LLM")

    async def aextract(self, nodes: Sequence[BaseNode]) -> list[dict]:
        results = []
        for node in nodes:
            # get_content()의 기본 metadata_mode는 NONE → 로더 메타데이터 없이 본문만 LLM에 보낸다.
            # astructured_predict: Ollama format=<JSON 스키마>로 DocMeta 객체를 바로 받는다.
            meta = await self.llm.astructured_predict(
                DocMeta, EXTRACT_PROMPT, text=node.get_content()[:HEAD_CHARS]
            )
            meta.keywords = meta.keywords[:3]  # 프롬프트로도 개수가 강제되지 않을 때를 대비해 코드에서 자른다
            results.append(meta.model_dump())  # 이 dict가 node.metadata에 합쳐진다
        return results


def load_documents():
    """4개 파일을 문서 4개로 읽는다(청킹 없음).

    SimpleDirectoryReader는 확장자별 리더를 file_extractor로 고르고, 모든 문서에 공통 메타데이터
    (file_path, file_name, file_type, file_size, 날짜)를 붙인다.
    - .txt, .md: 지정하지 않으면 기본 텍스트 리더 → 파일 1개 = 문서 1개
    - .html: HTMLTagReader(tag="body") → 01_loaders와 같은 리더. <body> 텍스트(nav·footer 잡음 포함, script·style은 head라 제외). tag 메타데이터 추가
    - .pdf: pymupdf4llm 마크다운 리더 → 쪽 1개 = 문서 1개(이 PDF는 1쪽). page, total_pages 등 추가
    """
    reader = SimpleDirectoryReader(
        # 폴더 전체가 아니라 명세의 4개 파일만 읽는다(다른 주제가 같은 폴더에 파일을 더할 수 있음).
        input_files=[f"{DATA_DIR}/{name}" for name in EXPECTED_DOC_TYPE],
        file_extractor={".html": HTMLTagReader(tag="body"), ".pdf": pymupdf4llm.LlamaMarkdownReader()},
    )
    return reader.load_data()


def print_results(title: str, results) -> None:
    print(f"  [{title}]")
    for rank, r in enumerate(results, start=1):
        m = r.node.metadata
        print(f"    {rank}위  score={r.score:.4f}  {m['file_name']:<24} doc_type={m['doc_type']}")


def main() -> None:
    # thinking=False: qwen3의 추론 출력(<think>)을 끈다. JSON 앞에 추론 텍스트가 섞이지 않게 한다.
    # additional_kwargs의 num_predict: 출력 토큰 상한. 반복 생성이 생겨도 GPU를 오래 붙잡지 않게 하는 안전장치.
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,
        request_timeout=120.0,
        additional_kwargs={"num_predict": 512},
    )
    Settings.llm = llm
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # ── 1. 자동 메타데이터 ──────────────────────────────────────────
    # 로더는 파일 시스템·파일 형식에서 알 수 있는 것(이름, 크기, 쪽 번호)만 안다. 내용의 의미는 모른다.
    print("=" * 70)
    print("[1단계] 로더가 붙인 자동 메타데이터")
    print("=" * 70)
    docs = sorted(load_documents(), key=lambda d: d.metadata["file_name"])
    for d in docs:
        print(f"\n--- {d.metadata['file_name']} ({len(d.text)}자) ---")
        for k, v in d.metadata.items():
            print(f"  {k}: {v!r}")

    # ── 2. LLM 메타데이터 추출 (IngestionPipeline + 추출기) ───────────
    # 주의: PDF 리더가 붙인 'keywords'(PDF 속성, 빈 문자열)는 LLM이 뽑은 keywords로 덮어써진다.
    print("\n" + "=" * 70)
    print("[2단계] LLM 메타데이터 추출 — IngestionPipeline(transformations=[DocMetaExtractor])")
    print("=" * 70)
    pipeline = IngestionPipeline(transformations=[DocMetaExtractor(llm=llm, show_progress=False)])
    nodes = pipeline.run(documents=docs)

    llm_keys = list(DocMeta.model_fields)
    for n in nodes:
        m = n.metadata
        print(f"\n--- {m['file_name']} ---")
        print(f"  자동: file_type={m['file_type']!r}, page={m.get('page', '-')}")
        print(f"  LLM : " + ", ".join(f"{k}={m[k]!r}" for k in llm_keys))

    print("\n[doc_type 기대값 비교]")
    for n in nodes:
        m = n.metadata
        exp = EXPECTED_DOC_TYPE[m["file_name"]]
        print(f"  {m['file_name']:<24} 추출={m['doc_type']:<4} 기대={exp:<4} → {m['doc_type'] == exp}")

    # ── 3. 저장소 구성 ─────────────────────────────────────────────
    # LlamaIndex는 기본적으로 metadata를 "key: value" 줄로 본문 앞에 붙여 임베딩한다.
    # LangChain(본문만 임베딩)과 조건을 맞추고 "메타데이터는 필터용"이라는 점을 보이려고 모든 키를 제외한다.
    print("\n" + "=" * 70)
    print("[3단계] 저장소 구성 — VectorStoreIndex(bge-m3, 본문만 임베딩)")
    print("=" * 70)
    for n in nodes:
        n.excluded_embed_metadata_keys = list(n.metadata)
        n.excluded_llm_metadata_keys = list(n.metadata)
    index = VectorStoreIndex(nodes)
    print(f"  노드 {len(nodes)}개 임베딩 완료. 임베딩 입력 예(앞 60자): {nodes[0].get_content(metadata_mode='embed')[:60]!r}")

    # ── 4. 필터 없음 vs 필터 ───────────────────────────────────────
    # 필터는 "검색 후 거르기"가 아니라 "조건에 맞는 후보 안에서 top_k"다.
    print("\n" + "=" * 70)
    print(f"[4단계] 필터 없음 vs 메타데이터 필터 (top_k={TOP_K})")
    print("=" * 70)
    plain = index.as_retriever(similarity_top_k=TOP_K)
    checks = []
    for question, doc_type, expected_file in QUESTIONS:
        print(f"\n질문: {question}")
        print_results("필터 없음", plain.retrieve(question))
        filters = MetadataFilters(filters=[MetadataFilter(key="doc_type", value=doc_type)])
        filtered = index.as_retriever(similarity_top_k=TOP_K, filters=filters).retrieve(question)
        print_results(f"필터 doc_type == {doc_type!r}", filtered)
        top1 = filtered[0].node.metadata["file_name"] if filtered else None
        checks.append((question, top1, expected_file))

    print("\n[필터 결과 1위 기대값 비교]")
    for question, top1, expected_file in checks:
        print(f"  {question:<20} 1위={top1} 기대={expected_file} → {top1 == expected_file}")


if __name__ == "__main__":
    main()
