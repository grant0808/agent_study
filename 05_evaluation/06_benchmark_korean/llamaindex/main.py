"""
[주제] 한국어 벤치마크(Ko-StrategyQA 검색, KorQuAD 1.0 RAG) — LlamaIndex

학습 목표
- 한국어 검색 벤치마크(Ko-StrategyQA)를 작은 부분 집합으로 돌려 Recall@10, nDCG@10을 읽는다.
- 한국어 기계독해(KorQuAD 1.0) 문단으로 인메모리 RAG를 만들고 검색 적중률·EM·F1을 잰다.
- 한국어 EM/F1이 영어(05 global의 SQuAD 방식)와 왜 다른지 본다: 조사가 붙어 공백 토큰 F1은
  0점이 되기 쉬우므로 KorQuAD 공식 평가는 **문자 단위 F1**을 쓴다(shared/ko_bench_loader.py).

핵심 개념
- TextNode: LlamaIndex의 청크 단위. 여기서는 문서(문단) 하나 = 노드 하나이고, id_를 벤치마크의
  문서 id로 둬서 검색 결과 id를 qrels와 바로 비교한다.
- VectorStoreIndex: 노드를 임베딩해 메모리 SimpleVectorStore(코사인 유사도)에 넣는다.
- Retriever: `index.as_retriever(similarity_top_k=k)` — 질문 → NodeWithScore 목록.
- 답변 생성은 QueryEngine 대신 retriever + `llm.complete()`로 직접 잇는다. 명세 프롬프트
  KO_QA_PROMPT를 글자 그대로({context}, {question}) 쓰고, 문맥이 길 때 QueryEngine이
  refine(영어 기본 프롬프트로 추가 호출)으로 넘어가는 일을 막기 위해서다.

주의
- 첫 실행 때 shared 로더가 HF Hub에서 데이터셋을 내려받는다(data/benchmarks/korean/, 수십 MB, 수십 초~수 분).
- 부분 집합(질의 50개, 말뭉치 수백 개) 점수라 MTEB 리더보드 수치와 직접 비교할 수 없다.
- 결과는 05_benchmark_global(영어)과 섞지 않고 "한국어 벤치마크" 표로 따로 보고한다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/06_benchmark_korean/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# 같은 주제의 shared 로더(데이터 부분 집합 + 지표). 데이터 처리를 한 곳에 둬야 두 라이브러리 비교가 공정하다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from ko_bench_loader import (  # noqa: E402
    ko_exact_match,
    ko_f1,
    load_ko_strategyqa,
    load_korquad,
    ndcg_at_k,
    recall_at_k,
)

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# 부분 집합 크기(환경 변수로 바꿀 수 있음). 시드는 고정해 두 구현이 같은 데이터를 본다.
N_QUERIES = int(os.getenv("KO_STRATEGYQA_QUERIES", "50"))
N_DISTRACTORS = int(os.getenv("KO_STRATEGYQA_DISTRACTORS", "500"))
N_QA = int(os.getenv("KORQUAD_N", "20"))
SEED = 42

RETRIEVAL_K = 10  # Ko-StrategyQA: Recall@10, nDCG@10
QA_TOP_K = 3  # KorQuAD: 질문마다 top 3 문단을 문맥으로

KO_QA_PROMPT = "다음 문맥만 근거로 질문에 답하라. 설명 없이 정답 구절만 짧게 써라.\n\n문맥:\n{context}\n\n질문: {question}\n답:"


def to_node(doc_id: str, text: str) -> TextNode:
    """벤치마크 문서 하나 → TextNode. metadata를 두지 않아 임베딩 입력이 본문 그대로가 된다
    (LlamaIndex는 metadata를 본문 앞에 붙여 임베딩하므로, 붙이면 LangChain과 점수가 달라진다)."""
    return TextNode(id_=doc_id, text=text)


# ---------------------------------------------------------------- A) Ko-StrategyQA 검색
def eval_retrieval() -> dict:
    corpus, queries, qrels = load_ko_strategyqa(N_QUERIES, N_DISTRACTORS, SEED)
    print(f"말뭉치 {len(corpus)}개, 질의 {len(queries)}개, 질의당 평균 정답 문서 "
          f"{sum(len(g) for g in qrels.values()) / len(qrels):.2f}개")

    # 본문 = title + "\n" + text (05 SciFact와 같은 규칙). title은 영어 위키 제목이지만 bge-m3가 다국어라 그대로 둔다.
    nodes = [to_node(doc_id, f"{d['title']}\n{d['text']}") for doc_id, d in corpus.items()]
    # 노드를 넘기면 분할기가 다시 돌지 않는다. 임베딩은 OllamaEmbedding.embed_batch_size(기본 10) 단위로 묶여 호출된다.
    index = VectorStoreIndex(nodes, show_progress=True)
    retriever = index.as_retriever(similarity_top_k=RETRIEVAL_K)

    recalls, ndcgs = [], []
    for i, (qid, query) in enumerate(queries.items()):
        retrieved = [n.node.id_ for n in retriever.retrieve(query)]
        gold = sorted(qrels[qid])
        recalls.append(recall_at_k(retrieved, gold, RETRIEVAL_K))
        ndcgs.append(ndcg_at_k(retrieved, gold, RETRIEVAL_K))
        if i < 3:  # 처음 3개만 눈으로 확인
            print(f"- {query} | 정답 {gold} | top3 {retrieved[:3]} | R@10={recalls[-1]:.2f}")

    return {
        "corpus": len(corpus),
        "queries": len(queries),
        "recall": sum(recalls) / len(recalls),
        "ndcg": sum(ndcgs) / len(ndcgs),
    }


# ---------------------------------------------------------------- B) KorQuAD RAG
def eval_korquad(llm: Ollama) -> dict:
    items = load_korquad(N_QA, SEED)
    # 말뭉치 = 뽑힌 질문들의 context n개. 문단 id = 질문 id라서 "자기 문단을 찾았나"를 id로 바로 본다.
    nodes = [to_node(it["id"], it["context"]) for it in items]
    print(f"문단(말뭉치) {len(nodes)}개, 질문 {len(items)}개")

    index = VectorStoreIndex(nodes)
    retriever = index.as_retriever(similarity_top_k=QA_TOP_K)

    hits, ems, f1s, examples = [], [], [], []
    for it in items:
        results = retriever.retrieve(it["question"])
        ids = [r.node.id_ for r in results]
        hits.append(float(it["id"] in ids))

        context = "\n\n".join(f"[{r.node.id_}] {r.node.get_content()}" for r in results)
        # 프롬프트를 직접 채워 complete()로 한 번만 부른다(QueryEngine의 refine 경로 회피, 위 docstring 참고).
        pred = llm.complete(KO_QA_PROMPT.format(context=context, question=it["question"])).text.strip()
        ems.append(ko_exact_match(pred, it["answers"]))
        f1s.append(ko_f1(pred, it["answers"]))
        examples.append((it["question"], it["answers"], pred, ids, ems[-1], f1s[-1]))
        print(f"- [{it['id']}] 적중={'O' if hits[-1] else 'X'} EM={ems[-1]:.0f} F1={f1s[-1]:.2f} | 예측: {pred!r}")

    return {
        "n": len(items),
        "hit": sum(hits) / len(hits),
        "em": sum(ems) / len(ems),
        "f1": sum(f1s) / len(f1s),
        "examples": examples[:3],
    }


def main() -> None:
    # LlamaIndex는 Settings에 전역 기본 모델을 둔다. 지정하지 않으면 OpenAI를 찾다가 키 오류가 난다.
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,  # qwen3의 <think> 추론 출력 끔
        request_timeout=120.0,
    )
    Settings.llm = llm
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    print("=== A) Ko-StrategyQA 검색 ===")
    r = eval_retrieval()

    print("\n=== B) KorQuAD 1.0 RAG ===")
    q = eval_korquad(llm)

    print("\n=== 한국어 벤치마크 결과 (LlamaIndex, 05 global과 별도 표) ===")
    print("| 데이터셋 | 크기 | 지표 | 값 |")
    print("| --- | --- | --- | --- |")
    print(f"| Ko-StrategyQA | 말뭉치 {r['corpus']} / 질의 {r['queries']} | Recall@{RETRIEVAL_K} | {r['recall']:.4f} |")
    print(f"| Ko-StrategyQA | 말뭉치 {r['corpus']} / 질의 {r['queries']} | nDCG@{RETRIEVAL_K} | {r['ndcg']:.4f} |")
    print(f"| KorQuAD 1.0 | 문단·질문 {q['n']} | 검색 적중률@{QA_TOP_K} | {q['hit']:.4f} |")
    print(f"| KorQuAD 1.0 | 문단·질문 {q['n']} | EM | {q['em']:.4f} |")
    print(f"| KorQuAD 1.0 | 문단·질문 {q['n']} | F1(문자 단위) | {q['f1']:.4f} |")

    print("\n=== KorQuAD 예시 3개 ===")
    for question, answers, pred, ids, em, f1 in q["examples"]:
        print(f"질문: {question}\n정답: {answers}\n예측: {pred}\n검색 id: {ids} | EM={em:.0f} F1={f1:.2f}\n")


if __name__ == "__main__":
    main()
