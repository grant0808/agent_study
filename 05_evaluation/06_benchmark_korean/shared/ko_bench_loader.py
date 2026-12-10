"""
[주제] 한국어 벤치마크 로더 (Ko-StrategyQA, KorQuAD 1.0) — shared

학습 목표
- 한국어 검색·QA 벤치마크를 HF `datasets`로 받아 작은 부분 집합으로 자른다.
- 한국어 답변 지표(EM/F1)가 영어(SQuAD)와 왜 달라야 하는지 코드로 본다.

핵심 개념
- Ko-StrategyQA: StrategyQA를 한국어로 옮긴 BEIR/MTEB 형식 검색셋. corpus / queries / qrels 세 부분.
- KorQuAD 1.0: SQuAD 형식 한국어 기계독해. 문단(context) 하나 + 질문 + 문단 안의 정답 구절.
- 한국어는 조사가 단어에 붙는다("서울" vs "서울에서"). 영어처럼 공백 토큰 F1을 쓰면
  조사 하나 때문에 0점이 되므로 KorQuAD 공식 평가는 **문자 단위 F1**을 쓴다.

주의(첫 실행)
- `load_dataset`가 첫 호출 때 HF Hub에서 내려받는다. 원본 캐시는 global과 섞이지 않게
  `data/benchmarks/korean/{dataset}/`에 둔다(.gitignore 대상).
  Ko-StrategyQA는 약 15MB, KorQuAD 1.0은 train까지 함께 받아 수십 MB라 첫 실행에 수십 초~수 분 걸릴 수 있다.

사용: 각 라이브러리의 main.py에서 import한다.
  sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
  from ko_bench_loader import load_ko_strategyqa, load_korquad, recall_at_k, ndcg_at_k, ko_exact_match, ko_f1
"""
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

# 검색 지표는 01_retrieval_metrics의 shared를 그대로 재사용한다(global(05)과 같은 공식이어야 표를 나란히 볼 수 있다).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_retrieval_metrics" / "shared"))
from eval_common import ndcg_at_k, recall_at_k  # noqa: E402,F401  (main.py가 여기서 함께 import)

CACHE_ROOT = Path("data/benchmarks/korean")  # 루트에서 실행한다는 전제(학습 코드 공통 규칙)

# ---------------------------------------------------------------------------
# 데이터셋 상수 (HF 페이지·datasets-server로 확인, 2026-12-10)
# ---------------------------------------------------------------------------
# https://huggingface.co/datasets/taeminlee/Ko-StrategyQA  (라이선스 표기 없음)
#   config "corpus":  split corpus / ko / en (각 9,251행), 필드 _id, title, text
#     → split "corpus"가 한국어 본문(첫 행 "17세기는 ..."). title은 영어 위키 제목 그대로다("17th century").
#   config "queries": split queries / ko / en (각 2,833행), 필드 _id, text (한국어 질문)
#   config "default"(qrels): split train 4,377 / dev 1,145, 필드 query-id(str), corpus-id(str), score(float64)
#   MTEB 태스크 "Ko-StrategyQA"(mteb/Ko-StrategyQA 미러)는 dev split으로 평가하므로 여기서도 dev를 쓴다.
KO_STRATEGYQA_ID = "taeminlee/Ko-StrategyQA"
KO_STRATEGYQA_QRELS_SPLIT = "dev"

# https://huggingface.co/datasets/KorQuAD/squad_kor_v1  (라이선스: 메타데이터 cc-by-nd-4.0, 카드 본문 CC BY-ND 2.0 KR)
#   config "squad_kor_v1": train 60,407 / validation 5,774
#   필드: id, title, context, question, answers {"text": [str], "answer_start": [int]}
KORQUAD_ID = "KorQuAD/squad_kor_v1"
KORQUAD_SPLIT = "validation"


def load_ko_strategyqa(n_queries: int = 50, n_distractors: int = 500, seed: int = 42):
    """Ko-StrategyQA dev 부분 집합. 05 shared의 load_scifact와 같은 반환 형식.

    반환: (corpus, queries, qrels)
      corpus:  {doc_id: {"title", "text"}}  — 선택 질의의 정답 문서 ∪ 무작위 방해 문서 n_distractors개
      queries: {qid: 질의 문장}
      qrels:   {qid: {정답 doc_id, ...}}
    각 라이브러리는 문서 본문을 `title + "\\n" + text`로 만들어 임베딩한다(SciFact와 같은 규칙).
    title이 영어라서 한국어 질의와 섞인다는 점은 bge-m3(다국어)이라 그대로 둔다.
    """
    cache = str(CACHE_ROOT / "ko_strategyqa")
    corpus_ds = load_dataset(KO_STRATEGYQA_ID, "corpus", split="corpus", cache_dir=cache)
    queries_ds = load_dataset(KO_STRATEGYQA_ID, "queries", split="queries", cache_dir=cache)
    qrels_ds = load_dataset(KO_STRATEGYQA_ID, "default", split=KO_STRATEGYQA_QRELS_SPLIT, cache_dir=cache)

    full_corpus = {row["_id"]: {"title": row["title"], "text": row["text"]} for row in corpus_ds}
    query_text = {row["_id"]: row["text"] for row in queries_ds}

    # dev qrels를 {qid: {doc_id}}로 모은다. 말뭉치·질의에 없는 id는 버려 KeyError를 막는다.
    all_qrels: dict[str, set[str]] = {}
    for row in qrels_ds:
        if row["score"] > 0 and row["corpus-id"] in full_corpus and row["query-id"] in query_text:
            all_qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])

    # 정렬 후 샘플링: 집합 순회 순서에 기대지 않아야 같은 seed가 항상 같은 질의를 고른다.
    rng = random.Random(seed)
    qids = rng.sample(sorted(all_qrels), min(n_queries, len(all_qrels)))
    qrels = {qid: all_qrels[qid] for qid in qids}
    queries = {qid: query_text[qid] for qid in qids}

    gold_ids = set().union(*qrels.values())
    rest = sorted(set(full_corpus) - gold_ids)
    distractor_ids = rng.sample(rest, min(n_distractors, len(rest)))
    corpus = {doc_id: full_corpus[doc_id] for doc_id in sorted(gold_ids) + distractor_ids}
    return corpus, queries, qrels


def load_korquad(n: int = 20, seed: int = 42) -> list[dict]:
    """KorQuAD 1.0 validation에서 서로 다른 context를 가진 질문 n개를 seed로 뽑는다.

    반환 항목: {"id", "question", "answers": [정답 구절, ...], "context"}
    한 문단에 질문이 여러 개 달려 있으므로 context 중복을 막아야 RAG 말뭉치(= 뽑힌 context n개)에서
    "질문마다 자기 문단이 정확히 하나" 있게 된다. 문단 id는 질문 id를 그대로 쓴다.
    """
    ds = load_dataset(KORQUAD_ID, split=KORQUAD_SPLIT, cache_dir=str(CACHE_ROOT / "korquad_v1"))
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)

    items, seen_contexts = [], set()
    for i in order:
        row = ds[i]
        if row["context"] in seen_contexts:
            continue
        seen_contexts.add(row["context"])
        # validation은 정답 후보가 여러 개이고 같은 문자열이 반복되기도 해서 순서를 지켜 중복만 뺀다.
        answers = list(dict.fromkeys(row["answers"]["text"]))
        items.append({"id": row["id"], "question": row["question"], "answers": answers, "context": row["context"]})
        if len(items) == n:
            break
    return items


# ---------------------------------------------------------------------------
# 한국어 답변 지표 — KorQuAD 1.0 공식 평가 스크립트(evaluate-v1.0.py)를 그대로 옮김
# https://korquad.github.io/dataset/evaluate-v1.0.py
#
# 명세 초안("공백·구두점 제거 후 문자 단위 EM")과의 차이: 공식 EM은 공백을 지우지 않고
# 연속 공백만 하나로 줄인다. 그래서 "서울 시" ≠ "서울시"(EM 0)이지만 F1은 공백을 무시해 1.0이다.
# 명세 지시대로 공식 방식을 따른다. 공식 방식도 조사는 떼지 않는다 → "서울에서" vs "서울"은 EM 0,
# 문자 F1 = 2·(2/4·2/2)/(2/4+2/2) ≈ 0.667. 영어 토큰 F1이라면 0점이었을 것이 한국어에서 부분 점수가 된다.
# ---------------------------------------------------------------------------
_KO_REMOVE = re.compile(r"['\"《》<>〈〉()‘’]")  # 공식 remove_(): 따옴표·괄호류를 공백으로
_PUNCT = set(string.punctuation)  # ASCII 구두점만. 「」·、 같은 전각 기호는 공식 스크립트도 남긴다.


def ko_normalize(s: str) -> str:
    """공식 normalize_answer: 기호→공백, 소문자, ASCII 구두점 제거, 연속 공백 정리. 관사 제거는 없다."""
    s = _KO_REMOVE.sub(" ", s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    return " ".join(s.split())


def _em(prediction: str, gold: str) -> float:
    return float(ko_normalize(prediction) == ko_normalize(gold))


def _char_f1(prediction: str, gold: str) -> float:
    # 공식: 정규화 후 공백으로 나눈 토큰을 다시 문자로 풀어 Counter 교집합 → 공백은 비교에서 빠진다.
    pred_chars = list(ko_normalize(prediction).replace(" ", ""))
    gold_chars = list(ko_normalize(gold).replace(" ", ""))
    num_same = sum((Counter(pred_chars) & Counter(gold_chars)).values())
    if num_same == 0:  # 공식 스크립트와 같게 빈 문자열끼리도 0점
        return 0.0
    precision = num_same / len(pred_chars)
    recall = num_same / len(gold_chars)
    return 2 * precision * recall / (precision + recall)


def ko_exact_match(prediction: str, answers: list[str]) -> float:
    """정답 후보 중 하나라도 정규화 후 완전히 같으면 1.0(공식 metric_max_over_ground_truths)."""
    return max(_em(prediction, a) for a in answers)


def ko_f1(prediction: str, answers: list[str]) -> float:
    """정답 후보별 문자 단위 F1의 최댓값."""
    return max(_char_f1(prediction, a) for a in answers)


if __name__ == "__main__":
    # 답변 지표 자기 점검(데이터·모델 접근 없음): uv run python 05_evaluation/06_benchmark_korean/shared/ko_bench_loader.py
    assert ko_normalize("《교향곡》 ") == "교향곡"
    assert ko_exact_match("'교향곡'.", ["교향곡"]) == 1.0
    assert ko_exact_match("서울 시", ["서울시"]) == 0.0  # 공식 EM은 공백을 남긴다
    assert ko_f1("서울 시", ["서울시"]) == 1.0           # F1은 공백 무시
    assert abs(ko_f1("서울에서", ["서울"]) - 2 / 3) < 1e-9  # 조사가 붙어도 부분 점수
    assert abs(ko_f1("5일", ["5일간"]) - 0.8) < 1e-9      # KorQuAD 논문 예시
    assert ko_f1("부산", ["서울", "부산"]) == 1.0          # 여러 정답 중 최댓값
    assert ko_f1("", ["서울"]) == 0.0
    print("ko_bench_loader 자기 점검 통과")
