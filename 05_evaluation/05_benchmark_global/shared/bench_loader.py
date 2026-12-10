"""
[주제] 공개 벤치마크 로더 (BEIR SciFact, HotpotQA distractor) — shared

학습 목표
- 공개 벤치마크를 HF `datasets`로 받아 작은 부분 집합으로 자른다.
- LangChain·LlamaIndex 구현이 같은 데이터·같은 지표 함수를 쓰게 해 점수 차이가
  데이터 처리 차이가 아니라 라이브러리 차이에서만 나오게 한다.

핵심 개념
- BEIR 형식: corpus(문서) / queries(질의) / qrels(질의→정답 문서 관련도)
- HotpotQA distractor: 질문마다 정답 문단 2개 + 방해 문단 8개(총 10문단)가 함께 주어진다.
- 부분 집합 점수는 말뭉치가 작아 검색이 쉬워지므로 리더보드 점수와 직접 비교할 수 없다.

주의(첫 실행)
- `load_dataset`가 첫 호출 때 HF Hub에서 내려받아 기본 HF 캐시(~/.cache/huggingface)에 둔다.
  SciFact는 수 MB 수준이라 금방 끝나지만, HotpotQA distractor는 train split까지 포함해
  수백 MB를 받으므로 첫 실행에 수 분이 걸릴 수 있다. 이후 실행은 캐시를 쓴다.

사용: 각 라이브러리의 main.py에서 import한다(이 파일만 단독 실행할 일은 없다).
  sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
  from bench_loader import load_scifact, load_hotpotqa, recall_at_k, ndcg_at_k, exact_match, f1
"""
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

# 검색 지표는 01_retrieval_metrics의 shared를 그대로 재사용한다(같은 공식으로 계산해야 주제 간 비교가 된다).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_retrieval_metrics" / "shared"))
from eval_common import ndcg_at_k, recall_at_k  # noqa: E402,F401  (main.py가 여기서 함께 import)

# ---------------------------------------------------------------------------
# 데이터셋 상수 (HF 페이지에서 확인, 2026-12-10)
# ---------------------------------------------------------------------------
# https://huggingface.co/datasets/BeIR/scifact
#   config "corpus"(split "corpus", 5,183행) / "queries"(split "queries", 1,109행)
#   필드: _id(str), title(str), text(str). parquet 자동 변환본.
SCIFACT_ID = "BeIR/scifact"
# https://huggingface.co/datasets/BeIR/scifact-qrels
#   config default, split train(919) / test(339). 필드: query-id(int64), corpus-id(int64), score(int64, 모두 1)
#   id가 int라서 corpus의 _id(str)와 맞추려면 str로 바꿔야 한다.
SCIFACT_QRELS_ID = "BeIR/scifact-qrels"
SCIFACT_QRELS_SPLIT = "test"

# https://huggingface.co/datasets/hotpotqa/hotpot_qa
#   config "distractor": train 90,447 / validation 7,405 (test 없음)
#   필드: id, question, answer, type, level(str),
#         supporting_facts {"title": [str], "sent_id": [int]},
#         context {"title": [str], "sentences": [[str]]}  ← 리스트가 dict 안에 열 단위로 들어 있다
HOTPOT_ID = "hotpotqa/hotpot_qa"
HOTPOT_CONFIG = "distractor"
HOTPOT_SPLIT = "validation"


def load_scifact(n_queries: int = 50, n_distractors: int = 500, seed: int = 42):
    """SciFact test 부분 집합을 만든다.

    반환: (corpus, queries, qrels)
      corpus:  {doc_id: {"title", "text"}}  — 선택 질의의 정답 문서 ∪ 무작위 방해 문서 n_distractors개
      queries: {qid: 질의 문장}
      qrels:   {qid: {정답 doc_id, ...}}
    각 라이브러리는 문서 본문을 `title + "\\n" + text`로 만들어 임베딩한다.
    """
    corpus_ds = load_dataset(SCIFACT_ID, "corpus", split="corpus")
    queries_ds = load_dataset(SCIFACT_ID, "queries", split="queries")
    qrels_ds = load_dataset(SCIFACT_QRELS_ID, split=SCIFACT_QRELS_SPLIT)

    # test qrels를 {qid: {doc_id}}로 모은다. score는 모두 1이라 관련 여부만 쓴다.
    all_qrels: dict[str, set[str]] = {}
    for row in qrels_ds:
        if row["score"] > 0:
            all_qrels.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))

    # 정렬 후 샘플링: 집합 순회 순서에 기대지 않아야 같은 seed가 항상 같은 질의를 고른다.
    rng = random.Random(seed)
    qids = rng.sample(sorted(all_qrels), min(n_queries, len(all_qrels)))
    qrels = {qid: all_qrels[qid] for qid in qids}

    query_text = {row["_id"]: row["text"] for row in queries_ds}
    queries = {qid: query_text[qid] for qid in qids}

    full_corpus = {row["_id"]: {"title": row["title"], "text": row["text"]} for row in corpus_ds}
    gold_ids = set().union(*qrels.values())
    rest = sorted(set(full_corpus) - gold_ids)
    distractor_ids = rng.sample(rest, min(n_distractors, len(rest)))
    corpus = {doc_id: full_corpus[doc_id] for doc_id in sorted(gold_ids) + distractor_ids}
    return corpus, queries, qrels


def load_hotpotqa(n: int = 20, seed: int = 42) -> list[dict]:
    """HotpotQA distractor validation에서 seed로 n문항을 뽑는다.

    반환 항목: {"id", "question", "answer", "contexts": [{"title","text"}] (10개),
               "supporting_titles": {정답 근거 문단 제목}}
    각 라이브러리는 질문마다 contexts 10문단만으로 인메모리 인덱스를 만든다.
    """
    ds = load_dataset(HOTPOT_ID, HOTPOT_CONFIG, split=HOTPOT_SPLIT)
    rng = random.Random(seed)
    indices = rng.sample(range(len(ds)), min(n, len(ds)))

    items = []
    for i in indices:
        row = ds[i]
        ctx = row["context"]
        # 원본 문장은 둘째 문장부터 앞에 공백을 달고 있어 ""로 이으면 원래 문단이 된다.
        contexts = [
            {"title": title, "text": "".join(sentences)}
            for title, sentences in zip(ctx["title"], ctx["sentences"])
        ]
        items.append({
            "id": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "contexts": contexts,
            "supporting_titles": set(row["supporting_facts"]["title"]),
        })
    return items


# ---------------------------------------------------------------------------
# 답변 지표 (SQuAD 공식 평가 스크립트와 같은 영어 정규화)
# ---------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    """소문자 → 구두점 제거 → 관사(a/an/the) 제거 → 공백 정리. "The Eiffel Tower." == "eiffel tower"."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold: str) -> float:
    """정규화 후 완전히 같으면 1.0. 짧은 구로 답하게 하는 이유가 여기 있다(한 단어만 더 붙어도 0점)."""
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1(prediction: str, gold: str) -> float:
    """정규화한 토큰 단위 F1. EM보다 너그러워 "부분적으로 맞음"을 점수로 보여 준다."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:  # 한쪽이 비면 둘 다 빌 때만 정답으로 본다
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


if __name__ == "__main__":
    # 답변 지표 자기 점검(데이터·모델 접근 없음): uv run python 05_evaluation/05_benchmark_global/shared/bench_loader.py
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert exact_match("an apple", "Apple.") == 1.0
    assert exact_match("yes, it is", "yes") == 0.0
    # P=2/4, R=2/2 → F1=2/3
    assert abs(f1("Eiffel Tower in Paris", "the Eiffel Tower") - 2 / 3) < 1e-9
    assert f1("London", "Paris") == 0.0
    assert f1("", "") == 1.0
    print("bench_loader 자기 점검 통과")
