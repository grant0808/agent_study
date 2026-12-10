"""
[주제] 공개 벤치마크 부분 집합 평가 (BEIR SciFact 검색, HotpotQA RAG) — LlamaIndex

학습 목표
- 공개 벤치마크 점수(Recall@10, nDCG@10, EM/F1)를 직접 계산하고 읽는 법을 익힌다.
- 같은 임베딩(bge-m3)·같은 데이터·같은 지표 함수(shared)를 쓰면 라이브러리와 무관하게
  검색 점수가 같아야 한다. LangChain 구현(../langchain/main.py)과 숫자를 맞대어 본다.
- 부분 집합 점수는 말뭉치가 작아 검색이 쉬워지므로 리더보드 점수와 직접 비교할 수 없다.

핵심 개념
- TextNode: LlamaIndex의 검색 단위(본문 + metadata + id). 문서 id를 id_로 두면 검색 결과를
  바로 qrels의 doc_id와 비교할 수 있다.
- VectorStoreIndex: 노드를 임베딩해 벡터 저장소(기본 SimpleVectorStore, 메모리·코사인)에 넣는다.
  임베딩은 embed_model.embed_batch_size개씩 묶어 Ollama에 보낸다.
- QueryEngine: 검색 → 문맥 조립 → 프롬프트 → LLM 답변을 한 번의 query()로 묶는다.

주의(첫 실행)
- shared 로더가 HF Hub에서 데이터를 받는다. SciFact는 수 MB, HotpotQA distractor는 train까지
  수백 MB라 첫 실행에 수 분이 걸릴 수 있다(이후 HF 캐시 사용).
- SciFact 말뭉치 약 550문서를 bge-m3로 임베딩하므로 CPU에서는 수 분 걸린다.
- HotpotQA는 질문 20개 × (10문단 임베딩 + LLM 호출 1번)이다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 inspect만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/05_benchmark_global/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# 같은 주제의 shared 로더(데이터 부분 집합 + 지표)를 파일 위치 기준으로 가져온다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from bench_loader import (  # noqa: E402
    exact_match,
    f1,
    load_hotpotqa,
    load_scifact,
    ndcg_at_k,
    recall_at_k,
)

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

SCIFACT_K = 10  # Recall@10, nDCG@10 (BEIR 리더보드의 기본 k)
HOTPOT_TOP_K = 4
EMBED_BATCH_SIZE = 32  # OllamaEmbedding 기본값 10보다 크게 묶어 왕복 횟수를 줄인다(점수에는 영향 없음)

# 명세 문자열 그대로. QueryEngine은 {context_str}·{query_str}로 값을 넘기므로
# 프롬프트를 고치지 않고 template_var_mappings로 이름만 연결한다(아래 main 참고).
HOTPOT_PROMPT = "Answer the question using only the context. Reply with a short phrase only, no explanation.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


def run_scifact() -> None:
    """A) SciFact 검색: 말뭉치 전체를 한 인덱스에 넣고 질의마다 top 10을 받아 채점한다."""
    corpus, queries, qrels = load_scifact()
    print(f"말뭉치 {len(corpus)}문서, 질의 {len(queries)}개 (test qrels 기준 부분 집합)")

    # id_ = BEIR doc_id. metadata가 없으므로 임베딩 입력은 본문(title + "\n" + text) 그대로다.
    nodes = [TextNode(id_=doc_id, text=d["title"] + "\n" + d["text"]) for doc_id, d in corpus.items()]
    # 노드를 그대로 넘긴다(from_documents가 아니므로 분할기가 돌지 않아 문서 1개 = 벡터 1개).
    index = VectorStoreIndex(nodes, show_progress=True)
    retriever = index.as_retriever(similarity_top_k=SCIFACT_K)

    recalls, ndcgs = [], []
    for qid, text in queries.items():
        retrieved = [sn.node.id_ for sn in retriever.retrieve(text)]
        gold = list(qrels[qid])
        recalls.append(recall_at_k(retrieved, gold, SCIFACT_K))
        ndcgs.append(ndcg_at_k(retrieved, gold, SCIFACT_K))

    print("\n| 지표 | 값 |\n| --- | --- |")
    print(f"| Recall@{SCIFACT_K} | {sum(recalls) / len(recalls):.4f} |")
    print(f"| nDCG@{SCIFACT_K} | {sum(ndcgs) / len(ndcgs):.4f} |")
    print("  → 같은 bge-m3·같은 말뭉치면 LangChain 구현과 (부동소수 오차 안에서) 같아야 한다.")


def run_hotpotqa() -> None:
    """B) HotpotQA RAG: 질문마다 그 질문의 10문단만으로 인덱스를 만들어 top 4로 답한다."""
    items = load_hotpotqa()
    print(f"질문 {len(items)}개, 질문당 문단 {len(items[0]['contexts'])}개 (distractor validation)")

    # 명세 프롬프트를 글자 그대로 쓰고, 엔진이 넘기는 변수 이름만 매핑한다.
    qa_template = PromptTemplate(
        HOTPOT_PROMPT,
        template_var_mappings={"context_str": "context", "query_str": "question"},
    )

    ems, f1s, sup_recalls, examples = [], [], [], []
    for item in items:
        nodes = [
            TextNode(
                id_=f"{item['id']}-{i}",
                text=c["text"],
                metadata={"title": c["title"]},
                # 임베딩은 문단 본문만(04_rag 규칙과 같음). 빼지 않으면 "title: ..."가 앞에 붙는다.
                excluded_embed_metadata_keys=["title"],
                # LLM 문맥은 "[{title}] {text}". 엔진이 청크를 "\n\n"으로 이어 빈 줄 구분이 된다.
                metadata_template="[{value}]",
                text_template="{metadata_str} {content}",
            )
            for i, c in enumerate(item["contexts"])
        ]
        # 질문마다 새 인메모리 인덱스: 다른 질문의 문단이 섞이지 않게 하는 것이 HotpotQA distractor 설정이다.
        index = VectorStoreIndex(nodes)
        query_engine = index.as_query_engine(similarity_top_k=HOTPOT_TOP_K, text_qa_template=qa_template)
        response = query_engine.query(item["question"])
        prediction = str(response).strip()

        titles = {sn.node.metadata["title"] for sn in response.source_nodes}
        ems.append(exact_match(prediction, item["answer"]))
        f1s.append(f1(prediction, item["answer"]))
        # supporting recall: 정답 근거 문단(보통 2개) 중 top 4 안에 들어온 비율 → 멀티홉 검색 품질
        sup_recalls.append(len(titles & item["supporting_titles"]) / len(item["supporting_titles"]))
        examples.append((item["question"], item["answer"], prediction))
        print(f"- EM={ems[-1]:.0f} F1={f1s[-1]:.2f} 근거={sup_recalls[-1]:.2f} | {prediction[:60]!r}")

    n = len(items)
    print("\n| 지표 | 값 |\n| --- | --- |")
    print(f"| EM | {sum(ems) / n:.4f} |")
    print(f"| F1 | {sum(f1s) / n:.4f} |")
    print(f"| supporting recall@{HOTPOT_TOP_K} | {sum(sup_recalls) / n:.4f} |")
    print("  → 검색 점수(supporting recall)는 LangChain과 같아야 하고, EM/F1은 LLM 출력 차이로 조금 다를 수 있다.")

    print("\n질문 예시 3개")
    for q, gold, pred in examples[:3]:
        print(f"- 질문: {q}\n  정답: {gold}\n  예측: {pred}")


def main() -> None:
    # 전역 기본 모델. 지정하지 않으면 OpenAI를 찾다가 키 오류가 난다.
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,  # qwen3의 <think> 추론 출력 끔
        request_timeout=120.0,
    )
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL, embed_batch_size=EMBED_BATCH_SIZE
    )

    print("=== A) BEIR SciFact 검색 ===")
    run_scifact()
    print("\n=== B) HotpotQA (distractor) RAG ===")
    run_hotpotqa()
    print("\n주의: 부분 집합(질의 50개·말뭉치 약 550문서, 질문 20개) 점수라 리더보드와 직접 비교할 수 없다.")


if __name__ == "__main__":
    main()
