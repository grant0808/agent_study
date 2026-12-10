"""
[주제] RAGAS 기본 4지표로 RAG 평가 — LangChain

학습 목표
- RAGAS 4지표가 각각 무엇과 무엇을 비교하는지 본다.
  Faithfulness(답변↔문맥), ResponseRelevancy(답변↔질문),
  Context Precision(문맥 순위↔정답), Context Recall(정답↔문맥).
- 로컬 8B 모델을 심판(judge)으로 쓸 때의 한계(파싱 실패 NaN, 점수 흔들림)를 체감한다.
- LangChain 모델을 ragas에 연결하는 방식(LangchainLLMWrapper·LangchainEmbeddingsWrapper)을 본다.

핵심 개념
- EvaluationDataset: ragas 평가 입력. 한 행(SingleTurnSample)이 user_input·retrieved_contexts·response·reference를 가진다.
- 심판 LLM: 지표 계산 중 "답변을 주장으로 쪼개기", "문맥이 정답에 쓸모 있었나 판단" 같은 일을 하는 LLM.
  평가 대상 RAG와 같은 qwen3:8b라서 자기 평가 편향이 있을 수 있다.
- 레거시 지표 클래스(ragas.metrics.Faithfulness 등): ragas 0.4에서 deprecated 경고가 나지만
  ragas.evaluate()와 호환되는 것은 이쪽이다(ragas.metrics.collections의 새 클래스는 evaluate가 받지 않음).

실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/02_ragas_basic/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

# 01 주제의 shared(말뭉치·청크 규칙·평가셋)를 파일 위치 기준으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_retrieval_metrics" / "shared"))
from eval_common import EVAL_SET, MAIN_CORPUS, split_into_chunks  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

TOP_K = 3
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context}\n\n질문: {question}"
)
# 표에 쓸 짧은 열 이름. 키는 ragas 지표의 name(결과 DataFrame 열 이름)이다.
METRIC_COLUMNS = {
    "faithfulness": "faith",
    "answer_relevancy": "ans_rel",
    "llm_context_precision_with_reference": "ctx_prec",
    "context_recall": "ctx_rec",
}


def format_context(docs: list[Document]) -> str:
    """검색된 청크를 "[id] 본문" 형식으로 빈 줄을 사이에 두고 이어 붙인다."""
    return "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in docs)


def main() -> None:
    # 1) 기본 RAG 준비: 공통 청크 규칙 → Document → 인메모리 벡터 저장소(코사인).
    chunks = [c for path in MAIN_CORPUS for c in split_into_chunks(path)]
    docs = [Document(page_content=c["text"], metadata={"id": c["id"], "source": c["source"], "section": c["section"]})
            for c in chunks]
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    vector_store = InMemoryVectorStore(embedding=embeddings)
    vector_store.add_documents(docs, ids=[d.metadata["id"] for d in docs])
    print(f"=== 1) 기본 RAG (청크 {len(docs)}개, top_k={TOP_K}) ===")

    # reasoning=False: qwen3의 thinking 출력을 끈다. 같은 객체를 심판으로도 쓴다(설정이 같아야 하므로).
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    answer_chain = PromptTemplate.from_template(ANSWER_PROMPT) | llm | StrOutputParser()

    # 2) 질문마다 검색·답변 → ragas 한 행. retrieved_contexts에는 id가 아니라 본문을 넣는다(심판이 읽어야 하므로).
    rows = []
    for i, item in enumerate(EVAL_SET, start=1):
        hits = vector_store.similarity_search(item["question"], k=TOP_K)
        answer = answer_chain.invoke({"context": format_context(hits), "question": item["question"]})
        print(f"\nQ{i}. {item['question']}\n  문맥: {[d.metadata['id'] for d in hits]}\n  답변: {answer}")
        rows.append({
            "user_input": item["question"],
            "retrieved_contexts": [d.page_content for d in hits],
            "response": answer,
            "reference": item["reference"],
        })
    dataset = EvaluationDataset.from_list(rows)
    print(f"\n=== 2) EvaluationDataset: {len(dataset)}행, 열 {list(rows[0])} ===")

    # 3) 심판 연결. LangChain 모델을 ragas 인터페이스(BaseRagasLLM/BaseRagasEmbeddings)로 감싼다.
    #    bypass_temperature=True: 감싸개는 기본으로 호출마다 temperature를 0.01(n>1이면 0.3)로 바꿔 넣는다.
    #    명세의 temperature 0을 지키려고 끈다. 그래서 ResponseRelevancy의 질문 3개(strictness=3)도 거의 같게 나온다.
    run_config = RunConfig(timeout=300, max_workers=1, max_retries=2)  # Ollama 한 대: 병렬 호출 막기
    judge_llm = LangchainLLMWrapper(llm, run_config=run_config, bypass_temperature=True)
    judge_emb = LangchainEmbeddingsWrapper(embeddings, run_config=run_config)
    metrics = [
        Faithfulness(),                      # 답변을 주장으로 쪼개고, 각 주장이 문맥에서 추론되는지 → 지지된 비율
        ResponseRelevancy(),                 # 답변으로 질문을 역생성 → 원래 질문과의 임베딩 코사인 평균
        LLMContextPrecisionWithReference(),  # 문맥 청크별로 정답에 쓸모 있었나 판정 → 순위 가중 평균
        LLMContextRecall(),                  # 정답 문장별로 문맥에서 근거를 찾을 수 있나 → 찾은 비율
    ]
    print("\n=== 3) RAGAS 평가 (심판: {}, 오래 걸림) ===".format(LLM_MODEL))
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_emb,
        run_config=run_config,
        raise_exceptions=False,  # 한 행이 실패해도 멈추지 않고 그 칸을 NaN으로 남긴다
        show_progress=True,
    )

    # 4) 질문별 점수 표, 평균, NaN 수. NaN = 심판 출력 파싱 실패나 타임아웃.
    df = result.to_pandas().rename(columns=METRIC_COLUMNS)
    cols = list(METRIC_COLUMNS.values())
    df.insert(0, "q", [f"Q{i}" for i in range(1, len(df) + 1)])
    print("\n=== 4) 질문별 점수 ===")
    print(df[["q", *cols]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    # pandas mean은 NaN을 빼고 평균을 낸다. NaN이 많으면 평균이 소수 행만 대표하므로 NaN 수와 함께 본다.
    print("\n평균(NaN 제외): " + ", ".join(f"{c}={df[c].mean():.3f}" for c in cols))
    nan_counts = {c: int(df[c].isna().sum()) for c in cols}
    print(f"NaN 개수(심판 출력 파싱 실패 등): {nan_counts}, 합계 {sum(nan_counts.values())}/{len(df) * len(cols)}")
    if all(math.isnan(df[c].mean()) for c in cols):
        print("모든 칸이 NaN: Ollama 연결·모델 이름·타임아웃을 먼저 확인하라.")


if __name__ == "__main__":
    main()
