"""
[주제] RAGAS 기본 4지표로 RAG 답변 평가 — LlamaIndex

학습 목표
- RAGAS 4지표가 각각 무엇과 무엇을 비교하는지 본다.
  Faithfulness(답변↔문맥), ResponseRelevancy(답변↔질문), Context Precision(문맥 순위↔정답),
  Context Recall(정답↔문맥).
- 로컬 8B 모델을 심판(judge)으로 쓰면 JSON 파싱 실패(NaN)와 들쭉날쭉한 점수가 생기는 것을 체감한다.
- LlamaIndex 객체를 RAGAS에 연결하는 방식(LlamaIndexLLMWrapper·LlamaIndexEmbeddingsWrapper)을 LangChain 구현과 비교한다.

핵심 개념
- EvaluationDataset: RAGAS 평가 입력. 샘플마다 user_input(질문), retrieved_contexts(검색된 본문 리스트),
  response(RAG 답변), reference(사람이 쓴 정답)를 가진다.
- 심판 LLM: 지표 계산 자체를 LLM이 한다(주장 분해, 근거 판정, 역질문 생성 등). 점수 품질은 심판 품질에 묶인다.
- 래퍼: RAGAS 지표는 자기 LLM 인터페이스(BaseRagasLLM)만 안다. LlamaIndex의 Ollama·OllamaEmbedding을
  LlamaIndexLLMWrapper·LlamaIndexEmbeddingsWrapper로 감싸 넘긴다(LangChain은 LangchainLLMWrapper).

ragas.integrations.llama_index.evaluate를 쓰지 않은 이유
- 설치본(0.4.4)에 있고 QueryEngine을 그대로 받아 질의 → 샘플 채우기 → 평가를 한 번에 해 준다.
- 하지만 함수 안에서 LlamaIndexLLMWrapper(llm, run_config)를 직접 만들어 bypass_temperature를 넘길 수 없다.
  LangChain 구현과 심판 설정(temperature 0)을 맞추려고 같은 일(aquery 대신 query → 샘플 조립 → ragas.evaluate)을
  이 파일에서 직접 한다. retrieved_contexts는 통합 함수와 똑같이 source_nodes의 본문(get_text())이다.

래퍼 동작(ragas 0.4.4 설치본 소스로 확인)
- 래퍼는 호출마다 temperature(기본 0.01, n>1이면 0.3)를 llm.acomplete(**kwargs)로 넘긴다.
  bypass_temperature=True면 이 값을 빼므로, 생성자에 준 temperature=0이 그대로 쓰인다(LangChain 구현과 같은 설정).
  (참고: llama-index Ollama는 이 kwargs를 원래 무시하고 생성자 값만 보내지만, 의도를 코드에 드러내려고 명시한다.)
- ResponseRelevancy는 역질문을 strictness=3개 만들려고 n=3을 넘기지만, LlamaIndex 래퍼는 생성 1개만 돌려준다.
  temperature 0에서는 3개가 같은 질문이 되므로 점수 계산(평균 코사인 유사도)에는 차이가 없다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/02_ragas_basic/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from llama_index.core import PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LlamaIndexEmbeddingsWrapper
from ragas.llms import LlamaIndexLLMWrapper

# ragas 0.4.4에서 ragas.metrics 경로는 DeprecationWarning을 낸다(새 경로: ragas.metrics.collections).
# 새 collections 지표는 레거시 ragas.evaluate와 호환되지 않으므로 레거시 클래스를 쓴다(명세 결정).
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

# 01 주제의 shared(말뭉치·청크 규칙·평가셋)를 파일 위치 기준으로 가져온다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_retrieval_metrics" / "shared"))
from eval_common import EVAL_SET, MAIN_CORPUS, split_into_chunks  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

TOP_K = 3

# 명세 ANSWER_PROMPT와 글자 단위로 같다. {context}·{question}만 LlamaIndex QueryEngine 변수 이름
# {context_str}·{query_str}로 바꿨다.
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context_str}\n\n질문: {query_str}"
)


def build_nodes() -> list[TextNode]:
    """shared 청크(dict) → TextNode. LLM 문맥이 명세 형식 "[{id}] {text}"가 되도록 템플릿을 바꾼다."""
    nodes = []
    for path in MAIN_CORPUS:
        for c in split_into_chunks(path):
            nodes.append(
                TextNode(
                    id_=c["id"],
                    text=c["text"],
                    metadata={"id": c["id"], "source": c["source"], "section": c["section"]},
                    # 임베딩에는 본문만(LangChain과 같은 점수가 나오게 metadata를 모두 뺀다).
                    excluded_embed_metadata_keys=["id", "source", "section"],
                    # LLM 문맥에는 id만 "[id] 본문" 형태로 남긴다. 청크 사이는 QueryEngine이 "\n\n"으로 잇는다.
                    excluded_llm_metadata_keys=["source", "section"],
                    metadata_template="[{value}]",
                    text_template="{metadata_str} {content}",
                )
            )
    return nodes


def main() -> None:
    # 답변 생성 LLM과 심판 LLM을 같은 설정(qwen3:8b, temperature 0, thinking 끔)으로 쓴다.
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,  # qwen3의 <think> 출력이 섞이면 RAGAS의 JSON 파싱이 깨진다
        request_timeout=120.0,
    )
    embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    Settings.llm = llm
    Settings.embed_model = embed_model

    # ------------------------------------------------------------ 0) 기본 RAG 준비
    nodes = build_nodes()
    index = VectorStoreIndex(nodes, show_progress=False)
    query_engine = index.as_query_engine(
        similarity_top_k=TOP_K,
        text_qa_template=PromptTemplate(ANSWER_PROMPT),
    )
    print(f"[0] 청크 {len(nodes)}개 인덱싱, top_k={TOP_K}")

    # ------------------------------------------------------------ 1) 기본 RAG 실행
    print("\n=== 1) RAG 답변과 검색 문맥 id ===")
    samples = []
    for i, item in enumerate(EVAL_SET, start=1):
        response = query_engine.query(item["question"])  # 검색 + 생성. 검색 결과는 source_nodes에 남는다
        answer = str(response).strip()
        print(f"Q{i}. {item['question']}\n    A: {answer}\n    문맥: {[sn.node.id_ for sn in response.source_nodes]}")
        # ------------------------------------------------------------ 2) 평가 샘플
        samples.append(
            SingleTurnSample(
                user_input=item["question"],
                retrieved_contexts=[sn.node.get_text() for sn in response.source_nodes],  # "[id]" 없는 본문만
                response=answer,
                reference=item["reference"],
            )
        )
    dataset = EvaluationDataset(samples=samples)

    # ------------------------------------------------------------ 3) 지표 4개
    # 각 지표가 비교하는 쌍:
    # - Faithfulness: 답변을 주장(문장) 단위로 쪼개고, 각 주장이 문맥에서 추론되는지 판정 → 근거 있는 주장 비율
    # - ResponseRelevancy: 답변만 보고 질문을 역생성 → 원래 질문과 임베딩 코사인 유사도(임베딩 필요)
    # - LLMContextPrecisionWithReference: 문맥 하나씩 "정답을 내는 데 쓸모 있나" 판정 → 쓸모 있는 문맥이 위 순위일수록 높음
    # - LLMContextRecall: 정답을 문장 단위로 쪼개고, 각 문장이 문맥에서 뒷받침되는지 판정 → 뒷받침 비율
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]
    # 로컬 Ollama 한 대라 동시 호출을 1개로 막고, 느린 응답을 기다린다.
    run_config = RunConfig(timeout=300, max_workers=1, max_retries=2)
    # bypass_temperature=True: 래퍼가 호출마다 넣는 temperature(0.01/0.3)를 빼서 심판을 temperature 0으로 둔다.
    judge_llm = LlamaIndexLLMWrapper(llm, run_config=run_config, bypass_temperature=True)
    judge_embeddings = LlamaIndexEmbeddingsWrapper(embed_model, run_config=run_config)

    print("\n=== 3) RAGAS 4지표 평가 ===")
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=run_config,
        raise_exceptions=False,  # 심판 출력 파싱 실패는 예외 대신 NaN으로 남긴다
        show_progress=True,
    )
    df = result.to_pandas()

    # ------------------------------------------------------------ 4) 점수 표·평균·NaN
    score_cols = [m.name for m in metrics]
    table = df[["user_input", *score_cols]].copy()
    table["user_input"] = table["user_input"].str.slice(0, 25)
    print("\n=== 질문별 점수 ===")
    with pd.option_context("display.width", 200, "display.max_colwidth", 30, "display.float_format", "{:.3f}".format):
        print(table.to_string())
    print("\n=== 평균(NaN 제외) ===")
    for col in score_cols:
        print(f"{col:42s} {df[col].mean():.3f}")
    nan_counts = df[score_cols].isna().sum()
    print(f"\n=== NaN 수(심판 출력 파싱 실패 등) 총 {int(nan_counts.sum())}개 ===")
    for col in score_cols:
        print(f"{col:42s} {int(nan_counts[col])}")
    print("해석 주의: 8B 심판은 같은 입력에도 판정이 흔들리고 NaN이 섞인다. 평균은 NaN을 뺀 값이라 표본 수가 다를 수 있다.")


if __name__ == "__main__":
    main()
