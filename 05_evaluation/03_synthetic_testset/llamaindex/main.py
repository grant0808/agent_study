"""
[주제] 합성 테스트셋 생성(RAGAS TestsetGenerator) — LlamaIndex

학습 목표
- RAGAS가 문서에서 지식 그래프(노드·관계)를 만들고, 페르소나와 질의 합성기로
  질문/정답/근거 문맥 세트를 자동으로 만드는 흐름을 본다.
- 사람이 만든 EVAL_SET(01 shared)과 생성된 질문의 형식·난이도 차이를 비교한다.
- 생성된 세트에는 reference_contexts(정답 근거 문맥)가 들어 있어, 그대로 검색 지표
  (Hit@k, MRR 등)의 정답 라벨로 쓸 수 있음을 본다.

핵심 개념
- KnowledgeGraph: RAGAS 내부 그래프. 문서 노드 → (헤드라인 분할) 청크 노드로 쪼개고,
  요약·주제(themes)·개체(NER)·임베딩을 속성으로 붙인 뒤, 요약 유사도·개체 겹침으로
  노드 사이에 관계(edge)를 만든다. 이 과정을 transforms라 부르며 기본값(default_transforms)에 맡긴다.
- Persona: "이 문서를 읽을 법한 사람"(예: 신입 사원, 보안 담당자). 문서 요약에서 LLM이 만든다.
- QuerySynthesizer: 노드 하나(단일 홉) 또는 연결된 여러 노드(다중 홉)를 골라
  페르소나·용어·문체 조건에 맞는 질문과 정답을 LLM으로 만든다.
- LlamaIndex 쪽 연결: `TestsetGenerator.from_llama_index(llm, embeddings)`가 LlamaIndex의
  LLM·임베딩을 RAGAS 래퍼(LlamaIndexLLMWrapper, LlamaIndexEmbeddingsWrapper)로 감싼다.
  `generate_with_llamaindex_docs`는 LlamaIndex Document의 text·metadata를 RAGAS 노드로 바꾼다.
- 문서는 MAIN_CORPUS 세 파일을 이어 붙인 1개다. 파일 단위 3개로 넣으면 짧은 두 문서(500토큰 이하)에
  headlines 속성이 붙지 않아 기본 transforms의 HeadlineSplitter가 ValueError를 낸다(ragas 0.4.4 소스 확인).
  LangChain 구현과 달라지는 곳은 이 두 진입점뿐이고, 나머지 흐름은 RAGAS가 똑같이 처리한다.

위험(학습 포인트)
- 8B 로컬 모델은 RAGAS가 요구하는 JSON 구조화 출력을 자주 틀린다. 그러면 생성 개수가
  TESTSET_SIZE보다 적거나 예외가 난다. 예외는 잡아서 원인을 print하고 끝낸다.
- 문서 길이 판정에 tiktoken(cl100k_base)을 쓴다. 처음 실행 시 인코딩 파일을 내려받을 수 있다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/03_synthetic_testset/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from llama_index.core import Document
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from ragas import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers.single_hop.specific import (
    SingleHopSpecificQuerySynthesizer,
)

# 01 주제의 shared(사람이 만든 평가셋)를 파일 위치 기준으로 가져온다.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "01_retrieval_metrics" / "shared")
)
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
STORAGE_DIR = Path("storage/05_evaluation__03_synthetic_testset__llamaindex")


def print_knowledge_graph(generator: TestsetGenerator) -> None:
    """생성 과정에서 채워진 지식 그래프를 요약해 보여 준다(노드 종류별 개수, 관계 예시, 페르소나)."""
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
    # ------------------------------------------------------------ 1) 문서 로드
    # 청크 분할은 하지 않는다. RAGAS 기본 transforms가 헤드라인 기준으로 직접 쪼갠다.
    # 세 파일을 "\n\n"으로 이어 문서 1개로 넣는다. 파일 단위로 넣으면 짧은 두 파일에는
    # HeadlinesExtractor(500토큰 초과 문서만 처리)가 headlines를 붙이지 않는데, HeadlineSplitter는
    # 모든 문서에 돌아 "'headlines' property not found" ValueError로 생성 전에 끝난다.
    documents = [
        Document(
            text="\n\n".join(p.read_text(encoding="utf-8") for p in MAIN_CORPUS),
            metadata={"source": "MAIN_CORPUS"},
        )
    ]
    print(f"[1] 문서 {len(documents)}개 로드: {[d.metadata['source'] for d in documents]}")

    # ------------------------------------------------------------ 2) 생성기 준비
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,
        request_timeout=120.0,
    )
    embeddings = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    # LlamaIndex 객체를 RAGAS 래퍼로 감싼다. generator.llm은 이미 감싼 BaseRagasLLM이다.
    generator = TestsetGenerator.from_llama_index(llm, embeddings)

    # 단일 홉 합성기만 쓴다. 다중 홉 합성기(MultiHopAbstract/Specific)는 노드 클러스터링에
    # scikit-network(Leiden)가 필요한데 이 환경에서는 설치에서 뺐다.
    # 합성기는 RAGAS LLM 타입을 받으므로 원본 Ollama가 아닌 generator.llm(래퍼)을 넘긴다.
    query_distribution = [(SingleHopSpecificQuerySynthesizer(llm=generator.llm), 1.0)]
    # 로컬 8B 모델은 느리므로 타임아웃을 늘리고 동시 요청을 1개로 묶는다.
    run_config = RunConfig(timeout=300, max_workers=1)

    # ------------------------------------------------------------ 3) 생성
    print(f"[2] 지식 그래프 구성 → 페르소나 → 질문 합성 (testset_size={TESTSET_SIZE})")
    try:
        testset = generator.generate_with_llamaindex_docs(
            documents,
            testset_size=TESTSET_SIZE,
            query_distribution=query_distribution,
            run_config=run_config,
        )
    except Exception as e:  # 원인을 보여 주고, 그때까지 채워진 그래프를 출력한 뒤 끝낸다.
        print(f"\n[생성 실패] {type(e).__name__}: {e}")
        print("  로컬 8B 모델의 구조화 출력 실패이거나 문서가 짧아 transforms가 거부했을 수 있다.")
        print_knowledge_graph(generator)
        return

    print_knowledge_graph(generator)

    # ------------------------------------------------------------ 4) 결과 보기
    df = testset.to_pandas()
    print(f"\n[3] 생성된 샘플 {len(df)}개 (요청 {TESTSET_SIZE}개)")
    view = df[["user_input", "reference", "reference_contexts", "synthesizer_name"]].copy()
    view["reference_contexts"] = view["reference_contexts"].map(
        lambda ctxs: " | ".join(ctxs)[:80]
    )
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(view.to_string())

    # ------------------------------------------------------------ 5) 저장
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = STORAGE_DIR / "testset.jsonl"
    # Testset.to_jsonl()과 같은 형식이되 인코딩만 utf-8로 고정한다(원본은 encoding 없이 open해 cp949에서 깨질 수 있음).
    with out_path.open("w", encoding="utf-8") as f:
        for row in testset.to_list():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n[4] 저장: {out_path}")
    print("    reference_contexts가 곧 '정답 근거 문맥'이므로, 이 파일만으로 검색 지표의 정답 라벨을 만들 수 있다.")

    # ------------------------------------------------------------ 6) 사람이 만든 평가셋과 비교
    print("\n[5] 사람이 만든 EVAL_SET vs 생성된 질문 (앞 3개씩)")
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


if __name__ == "__main__":
    main()
