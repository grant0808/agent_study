"""
[주제] 합성 평가셋 생성 (RAGAS TestsetGenerator) — LangChain

학습 목표
- RAGAS TestsetGenerator가 문서로 지식 그래프(노드·관계)를 만들고,
  페르소나·질의 합성기로 질문/정답 세트를 만드는 흐름을 본다.
- 사람이 만든 EVAL_SET(01 shared)과 생성된 질문의 형식·난이도를 비교한다.
- 생성된 세트의 reference_contexts가 곧 "정답 근거"라서, 그대로 검색 지표(hit rate, MRR)의 정답으로 쓸 수 있음을 본다.

핵심 개념
- KnowledgeGraph: 문서·청크를 노드로, 요약 임베딩 유사도·개체 겹침을 관계로 가진 그래프.
  ragas 기본 transforms(요약·주제·개체 추출, 청크 분할, 유사도 관계)가 LLM으로 채운다.
- Persona: 그래프의 요약들로 LLM이 지어낸 "질문하는 사람" 프로필. 질문 말투·관점을 다양하게 한다.
- QuerySynthesizer: (노드, 페르소나, 용어, 스타일, 길이) 시나리오를 받아 질문+정답을 만든다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/03_synthetic_testset/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer

# 01 주제의 shared(사람이 만든 EVAL_SET)를 파일 위치 기준으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_retrieval_metrics" / "shared"))
from eval_common import EVAL_SET  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
TESTSET_SIZE = 6
STORAGE_DIR = Path("storage/05_evaluation__03_synthetic_testset__langchain")


def load_documents() -> list[Document]:
    """MAIN_CORPUS 세 파일을 MAIN_CORPUS 순서대로 "\\n\\n"으로 이어 Document 1개로 만든다.

    왜 하나로 잇나: 파일별 3개로 넣으면 기본 transforms가 HeadlineSplitter 경로를 탄다(500토큰 넘는 문서가 1/3).
    그런데 HeadlinesExtractor는 500토큰 넘는 문서에만 headlines를 붙이고 HeadlineSplitter는 모든 문서에 돌아,
    짧은 두 문서에서 "'headlines' property not found" ValueError가 난다(ragas 0.4.4 설치본 소스 확인).
    청크 분할은 여전히 ragas 기본 transforms에 맡긴다.
    """
    text = "\n\n".join(p.read_text(encoding="utf-8") for p in MAIN_CORPUS)
    return [Document(page_content=text, metadata={"source": "MAIN_CORPUS"})]


def print_knowledge_graph(generator: TestsetGenerator) -> None:
    """생성 과정에서 채워진 지식 그래프를 요약해 보여 준다(노드 종류별 개수, 관계 예시)."""
    kg = generator.knowledge_graph
    types = pd.Series([n.type.name for n in kg.nodes]).value_counts().to_dict()
    print(f"\n[지식 그래프] 노드 {len(kg.nodes)}개 {types}, 관계 {len(kg.relationships)}개")
    for rel in kg.relationships[:5]:
        score = {k: v for k, v in rel.properties.items() if "similarity" in k or "overlap" in k}
        print(f"  {rel.source.type.name}({str(rel.source.id)[:8]}) -[{rel.type}]-> "
              f"{rel.target.type.name}({str(rel.target.id)[:8]}) {score}")
    if generator.persona_list:
        print("[페르소나]")
        for p in generator.persona_list:
            print(f"  - {p.name}: {p.role_description}")


def main() -> None:
    # 1) 문서 로드
    docs = load_documents()
    print(f"[문서] {len(docs)}개: {[d.metadata['source'] for d in docs]}")

    # 2) 생성기: LangChain 모델을 넘기면 ragas가 LangchainLLMWrapper/LangchainEmbeddingsWrapper로 감싼다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    generator = TestsetGenerator.from_langchain(llm, embeddings)

    # 3) 단일 홉 합성기만 쓴다. 다중 홉 합성기(MultiHopAbstract/Specific)는 노드 클러스터링에
    #    scikit-network(Leiden)가 필요한데 이 환경에는 설치하지 않았다.
    #    합성기에는 ragas로 감싼 LLM(generator.llm)을 넘겨야 한다(원본 ChatOllama가 아니라).
    query_distribution = [(SingleHopSpecificQuerySynthesizer(llm=generator.llm), 1.0)]
    # 로컬 8B 모델은 느리므로 타임아웃을 늘리고 동시 호출을 1개로 줄인다.
    run_config = RunConfig(timeout=300, max_workers=1)

    # 위험: 8B 모델은 JSON 구조화 출력(요약·개체·질문 생성) 실패가 잦다.
    # 생성 개수가 TESTSET_SIZE보다 줄거나 예외가 날 수 있으며, 예외는 원인을 보여 주고 끝낸다.
    try:
        testset = generator.generate_with_langchain_docs(
            docs,
            testset_size=TESTSET_SIZE,
            query_distribution=query_distribution,
            run_config=run_config,
        )
    except Exception as e:
        print(f"\n[생성 실패] {type(e).__name__}: {e}")
        print("  로컬 8B 모델의 구조화 출력 실패이거나 문서가 짧아 transforms가 거부했을 수 있다.")
        print_knowledge_graph(generator)
        return

    print_knowledge_graph(generator)

    # 4) 결과 표. reference_contexts는 정답의 근거 청크 목록이다.
    df = testset.to_pandas()
    print(f"\n[생성된 질문] {len(df)}개 (요청 {TESTSET_SIZE}개)")
    view = df[["user_input", "reference", "reference_contexts", "synthesizer_name"]].copy()
    view["reference_contexts"] = view["reference_contexts"].map(lambda ctx: " | ".join(ctx)[:80])
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(view.to_string())

    # 5) 저장. Testset.to_jsonl()은 인코딩 지정 없이 open해 Windows(cp949)에서 한글이 깨질 수 있어 직접 쓴다.
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    out = STORAGE_DIR / "testset.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for row in testset.to_list():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n[저장] {out}")

    # 6) 사람이 만든 EVAL_SET과 생성 질문을 한 표로 이어 형식·난이도 차이를 본다.
    print("\n[비교] 사람이 만든 EVAL_SET vs 생성된 질문 (앞 3개씩)")
    human = pd.DataFrame(
        [{"출처": "사람(EVAL_SET)", "질문": s["question"], "정답": s["reference"]} for s in EVAL_SET[:3]]
    )
    synth = pd.DataFrame(
        [{"출처": "RAGAS 생성", "질문": r["user_input"], "정답": r["reference"]} for _, r in df.head(3).iterrows()]
    )
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(pd.concat([human, synth], ignore_index=True).to_string())
    print("    관찰 포인트: 사람 질문은 짧고 사실 하나를 묻는다. 생성 질문은 페르소나·문체 조건 때문에"
          " 길고 영어가 섞일 수 있으며, 정답도 문맥을 길게 옮긴 경우가 많다.")
    print("\n생성 세트의 reference_contexts를 gold로 삼으면 01 주제와 같은 방식으로 검색 지표를 바로 잴 수 있다.")


if __name__ == "__main__":
    main()
