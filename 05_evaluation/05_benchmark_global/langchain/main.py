"""
[주제] 공개 벤치마크 부분 집합 평가 (BEIR SciFact, HotpotQA distractor) — LangChain

학습 목표
- 공개 벤치마크 점수(Recall@10, nDCG@10, EM/F1)를 직접 계산해 보고 읽는 법을 익힌다.
- 데이터 로딩·지표 계산은 shared(bench_loader)에 두고, 여기서는 "임베딩 → 검색 → 답변"만 LangChain으로 한다.
  같은 임베딩(bge-m3)·같은 설정이면 LlamaIndex 구현과 검색 점수가 같아야 한다(다르면 라이브러리 처리 차이를 찾는 단서).

핵심 개념
- A) 검색 벤치마크(SciFact): 질의마다 top 10 문서 id를 뽑아 qrels(정답 문서)와 비교한다. LLM은 쓰지 않는다.
- B) RAG·멀티홉(HotpotQA distractor): 질문마다 주어진 10문단(정답 근거 2 + 방해 8)만으로 인덱스를 만들고
  top 4를 근거로 짧게 답한다. 답은 EM·F1로, 검색은 supporting recall(정답 근거 제목을 몇 개 찾았나)로 본다.
- 부분 집합 점수는 말뭉치가 작아(약 550문서) 검색이 쉬워지므로 리더보드 점수와 직접 비교할 수 없다.

주의(첫 실행)
- bench_loader가 HF Hub에서 데이터셋을 내려받는다. SciFact는 수 MB, HotpotQA distractor는 train까지 받아 수백 MB·수 분.
- SciFact 말뭉치 약 550문서 임베딩은 CPU Ollama에서 수 분, HotpotQA 20문항은 문항당 임베딩 11회 + LLM 1회.

실행: uv run python 05_evaluation/05_benchmark_global/langchain/main.py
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

# 같은 주제의 shared 로더·지표를 파일 위치 기준으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from bench_loader import exact_match, f1, load_hotpotqa, load_scifact, ndcg_at_k, recall_at_k  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

TOP_K_SEARCH = 10   # SciFact: Recall@10, nDCG@10
TOP_K_RAG = 4       # HotpotQA: 답변 근거 문단 수
EMBED_BATCH = 64    # 한 번에 Ollama로 보내는 문서 수(요청 하나가 너무 커지지 않게)

HOTPOT_PROMPT = "Answer the question using only the context. Reply with a short phrase only, no explanation.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


def run_scifact(emb: OllamaEmbeddings) -> None:
    """A) 검색 벤치마크: 말뭉치 임베딩 → 질의별 top 10 → Recall@10, nDCG@10 평균."""
    corpus, queries, qrels = load_scifact()
    print(f"[SciFact] 말뭉치 {len(corpus)}문서, 질의 {len(queries)}개")

    # InMemoryVectorStore: 벡터를 파이썬 리스트에 들고 코사인 유사도로 찾는 저장소.
    # Document.id에 BEIR doc_id를 넣어 두면 검색 결과에서 바로 qrels와 비교할 수 있다.
    store = InMemoryVectorStore(emb)
    docs = [Document(id=doc_id, page_content=d["title"] + "\n" + d["text"]) for doc_id, d in corpus.items()]
    for i in range(0, len(docs), EMBED_BATCH):
        store.add_documents(docs[i:i + EMBED_BATCH])
        print(f"  임베딩 {min(i + EMBED_BATCH, len(docs))}/{len(docs)}")

    recalls, ndcgs = [], []
    for n, (qid, text) in enumerate(queries.items()):
        retrieved = [d.id for d in store.similarity_search(text, k=TOP_K_SEARCH)]
        recalls.append(recall_at_k(retrieved, qrels[qid], TOP_K_SEARCH))
        ndcgs.append(ndcg_at_k(retrieved, qrels[qid], TOP_K_SEARCH))
        if n < 3:  # 예시: 질의, 정답 문서, top 3
            print(f"  Q[{qid}] {text}\n    정답 {sorted(qrels[qid])} / 검색 top3 {retrieved[:3]}")

    print("\n| 지표 (SciFact 부분 집합) | 값 |\n| --- | --- |")
    print(f"| Recall@{TOP_K_SEARCH} | {sum(recalls) / len(recalls):.4f} |")
    print(f"| nDCG@{TOP_K_SEARCH} | {sum(ndcgs) / len(ndcgs):.4f} |")


def run_hotpotqa(emb: OllamaEmbeddings, llm: ChatOllama) -> None:
    """B) HotpotQA RAG: 질문마다 10문단 인메모리 인덱스 → top 4 → 짧은 답 → EM·F1·supporting recall."""
    items = load_hotpotqa()
    print(f"\n[HotpotQA distractor] 질문 {len(items)}개 (질문당 문단 {len(items[0]['contexts'])}개)")

    # LCEL: 프롬프트 → LLM → 문자열. 각 단계가 Runnable이라 `|`로 잇는다.
    chain = PromptTemplate.from_template(HOTPOT_PROMPT) | llm | StrOutputParser()

    ems, f1s, sup_recalls, examples = [], [], [], []
    for item in items:
        # 질문마다 새 저장소: 다른 질문의 문단이 섞이면 distractor 설정이 아니게 된다.
        store = InMemoryVectorStore.from_documents(
            [Document(page_content=c["text"], metadata={"title": c["title"]}) for c in item["contexts"]],
            emb,
        )
        hits = store.similarity_search(item["question"], k=TOP_K_RAG)
        context = "\n\n".join(f"[{d.metadata['title']}] {d.page_content}" for d in hits)
        pred = chain.invoke({"context": context, "question": item["question"]}).strip()

        ems.append(exact_match(pred, item["answer"]))
        f1s.append(f1(pred, item["answer"]))
        found = {d.metadata["title"] for d in hits} & item["supporting_titles"]
        sup_recalls.append(len(found) / len(item["supporting_titles"]))
        examples.append((item["question"], item["answer"], pred))

    print("\n| 지표 (HotpotQA 부분 집합) | 값 |\n| --- | --- |")
    print(f"| EM | {sum(ems) / len(ems):.4f} |")
    print(f"| F1 | {sum(f1s) / len(f1s):.4f} |")
    print(f"| Supporting recall@{TOP_K_RAG} | {sum(sup_recalls) / len(sup_recalls):.4f} |")

    print("\n[예시 3개]")
    for q, gold, pred in examples[:3]:
        print(f"  질문: {q}\n  정답: {gold}\n  예측: {pred}\n")


def main() -> None:
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    # reasoning=False: qwen3의 thinking을 꺼야 "짧은 구" 답이 나오고 EM 채점이 가능하다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    run_scifact(emb)
    run_hotpotqa(emb, llm)


if __name__ == "__main__":
    main()
