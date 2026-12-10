"""
[주제] 한국어 벤치마크 (Ko-StrategyQA 검색, KorQuAD 1.0 RAG·QA) — LangChain

학습 목표
- 한국어 검색 벤치마크(Ko-StrategyQA)를 작은 부분 집합으로 돌려 Recall@10, nDCG@10을 잰다.
- KorQuAD 1.0 문단으로 인메모리 RAG를 만들어 검색 적중률과 답변 EM/F1을 잰다.
- 결과를 global(05) 표와 섞지 않고 "한국어 벤치마크" 표로 따로 보고한다.

핵심 개념
- 데이터 로드·부분 집합·지표는 shared(ko_bench_loader)가 맡는다. 여기서는 LangChain으로
  인덱스(InMemoryVectorStore + OllamaEmbeddings)와 답변 체인(PromptTemplate | ChatOllama | StrOutputParser)만 만든다.
- 한국어 EM/F1: KorQuAD 공식 방식. EM은 공백을 남기고 비교, F1은 공백을 뺀 **문자 단위**.
  영어 토큰 F1이면 "서울에서" vs "서울"이 0점이지만 문자 F1은 0.667로 부분 점수를 준다(조사 문제).

실행: uv run python 05_evaluation/06_benchmark_korean/langchain/main.py
  크기 조절(선택): KO_STRATEGYQA_QUERIES(50), KO_STRATEGYQA_DISTRACTORS(500), KORQUAD_N(20)
  첫 실행은 HF 데이터셋을 data/benchmarks/korean/ 에 내려받는다.
대응 구현: ../llamaindex/main.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings

# 이 주제의 shared(한국어 로더·지표)를 파일 위치 기준으로 불러온다.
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

N_QUERIES = int(os.getenv("KO_STRATEGYQA_QUERIES", "50"))
N_DISTRACTORS = int(os.getenv("KO_STRATEGYQA_DISTRACTORS", "500"))
KORQUAD_N = int(os.getenv("KORQUAD_N", "20"))
SEED = 42
RETRIEVAL_K = 10  # Ko-StrategyQA 지표 컷오프
QA_TOP_K = 3      # KorQuAD 답변에 넣을 문단 수

KO_QA_PROMPT = "다음 문맥만 근거로 질문에 답하라. 설명 없이 정답 구절만 짧게 써라.\n\n문맥:\n{context}\n\n질문: {question}\n답:"


def build_store(docs: list[Document], embeddings: OllamaEmbeddings) -> InMemoryVectorStore:
    """InMemoryVectorStore는 코사인 유사도가 기본이다. Document.id를 그대로 저장 id로 쓴다(add_documents가 doc.id를 읽음)."""
    store = InMemoryVectorStore(embeddings)
    store.add_documents(docs)
    return store


def eval_ko_strategyqa(embeddings: OllamaEmbeddings) -> dict:
    """A) Ko-StrategyQA 검색: 질의마다 top 10 문서 id로 Recall@10, nDCG@10 평균."""
    corpus, queries, qrels = load_ko_strategyqa(N_QUERIES, N_DISTRACTORS, SEED)
    print(f"[Ko-StrategyQA] 질의 {len(queries)}개, 말뭉치 {len(corpus)}개 (정답 문서 + 방해 문서)")

    # 본문 = title + "\n" + text (05 SciFact와 같은 규칙). title은 영어 위키 제목이다.
    docs = [Document(id=doc_id, page_content=f"{d['title']}\n{d['text']}") for doc_id, d in corpus.items()]
    store = build_store(docs, embeddings)

    recalls, ndcgs = [], []
    for qid, text in queries.items():
        retrieved = [doc.id for doc in store.similarity_search(text, k=RETRIEVAL_K)]
        gold = list(qrels[qid])
        recalls.append(recall_at_k(retrieved, gold, RETRIEVAL_K))
        ndcgs.append(ndcg_at_k(retrieved, gold, RETRIEVAL_K))
    return {"n": len(queries), "recall": sum(recalls) / len(recalls), "ndcg": sum(ndcgs) / len(ndcgs)}


def eval_korquad(embeddings: OllamaEmbeddings, llm: ChatOllama) -> tuple[dict, list[dict]]:
    """B) KorQuAD: 뽑힌 context n개가 곧 말뭉치. 질문마다 top 3 검색 → 답 생성 → 적중률·EM·F1."""
    items = load_korquad(KORQUAD_N, SEED)
    print(f"[KorQuAD 1.0] 질문 {len(items)}개, 말뭉치 문단 {len(items)}개 (문단 id = 질문 id)")

    store = build_store([Document(id=it["id"], page_content=it["context"]) for it in items], embeddings)
    retriever = store.as_retriever(search_kwargs={"k": QA_TOP_K})
    # LCEL: 프롬프트 문자열 → 채팅 모델 → 문자열. 검색 결과(id 포함)를 직접 써야 해서 retriever는 체인 밖에서 부른다.
    chain = PromptTemplate.from_template(KO_QA_PROMPT) | llm | StrOutputParser()

    rows = []
    for it in items:
        hits = retriever.invoke(it["question"])
        context = "\n\n".join(f"[{d.id}] {d.page_content}" for d in hits)
        pred = chain.invoke({"context": context, "question": it["question"]}).strip()
        rows.append({
            "question": it["question"],
            "answers": it["answers"],
            "pred": pred,
            "hit": float(it["id"] in [d.id for d in hits]),
            "em": ko_exact_match(pred, it["answers"]),
            "f1": ko_f1(pred, it["answers"]),
        })
    n = len(rows)
    summary = {
        "n": n,
        "hit": sum(r["hit"] for r in rows) / n,
        "em": sum(r["em"] for r in rows) / n,
        "f1": sum(r["f1"] for r in rows) / n,
    }
    return summary, rows


def main() -> None:
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)

    sqa = eval_ko_strategyqa(embeddings)
    kq, rows = eval_korquad(embeddings, llm)

    # global(05) 결과와 섞지 않도록 표 제목에 "한국어 벤치마크"를 명시한다.
    print("\n=== 한국어 벤치마크 결과 (LangChain) ===")
    print(f"{'데이터셋':<16}{'N':>5}  지표")
    print(f"{'Ko-StrategyQA':<16}{sqa['n']:>5}  Recall@{RETRIEVAL_K}={sqa['recall']:.3f}  nDCG@{RETRIEVAL_K}={sqa['ndcg']:.3f}")
    print(f"{'KorQuAD 1.0':<16}{kq['n']:>5}  적중률@{QA_TOP_K}={kq['hit']:.3f}  EM={kq['em']:.3f}  F1(문자)={kq['f1']:.3f}")

    print("\n[예시] KorQuAD 3개")
    for r in rows[:3]:
        print(f"- 질문: {r['question']}")
        print(f"  정답: {r['answers']} | 예측: {r['pred']}")
        print(f"  적중={r['hit']:.0f}  EM={r['em']:.0f}  F1={r['f1']:.3f}")


if __name__ == "__main__":
    main()
