"""
[주제] 검색 평가 공통 모듈 — shared (라이브러리 무관)

학습 목표
- 정답(gold) 청크를 "구절 포함 여부"로 정하는 방법을 본다. 청크 id가 바뀌어도 평가셋을 고칠 필요가 없다.
- Hit rate, Recall@k, MRR, nDCG@k를 순수 파이썬으로 계산하며 정의를 익힌다.

핵심 개념
- 입력은 모두 청크 id 리스트다. retrieved는 검색 순위대로, gold는 정답 id(순서 무관).
- 이진 관련도: 정답이면 1, 아니면 0. 점수 차등(2점, 1점 등)은 쓰지 않는다.

사용처: 05_evaluation 01~04의 langchain·llamaindex 구현, 05·06 벤치마크 로더(recall_at_k, ndcg_at_k).
불러오기: sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_retrieval_metrics" / "shared"))
자기 점검: uv run python 05_evaluation/01_retrieval_metrics/shared/eval_common.py (실행 미검증)
"""
import math
from pathlib import Path

# 04_rag 공통 규칙의 말뭉치. 경로는 저장소 루트 기준(루트에서 실행).
MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]

# gold_substrings는 data 파일에 글자 그대로 있는 구절(grep으로 확인). 정답 청크는 gold_ids()가 이 구절로 찾는다.
EVAL_SET = [
    # it_security_handbook.md
    {"question": "로그인에 5번 연속 실패하면 어떻게 되나요?",
     "reference": "계정이 30분 동안 잠긴다.",
     "gold_substrings": ["5번 연속 실패하면 계정이 30분 동안 잠긴다"]},
    {"question": "보안 키를 잃어버리면 언제까지 신고해야 하나요?",
     "reference": "24시간 안에 보안팀에 신고해야 한다.",
     "gold_substrings": ["24시간 안에 보안팀에 신고해야 한다"]},
    {"question": "극비 등급 자료를 외부로 보낼 수 있나요?",
     "reference": "극비 등급은 외부 전송 자체가 금지되며, 사내 문서 보관소에서만 열람한다.",
     "gold_substrings": ["극비 등급은 외부 전송 자체가 금지되며"]},
    # remote_work_policy.txt
    {"question": "재택근무는 언제까지 신청해야 하나요?",
     "reference": "전날 오후 6시까지 사내 포털에서 신청한다.",
     "gold_substrings": ["전날 오후 6시까지 사내 포털에서 신청한다"]},
    {"question": "재택근무 중 메신저에 접속해 있어야 하는 시간은 언제인가요?",
     "reference": "오전 10시부터 오후 4시까지.",
     "gold_substrings": ["오전 10시부터 오후 4시까지는 메신저에 접속"]},
    # 두 청크에 걸친 질문: 대상(remote_work_policy-00) + 횟수(remote_work_policy-01)
    {"question": "재택근무는 누가 신청할 수 있고, 일주일에 몇 번까지 가능한가요?",
     "reference": "입사 3개월이 지난 정규직 직원이 신청할 수 있고, 주 2회까지 가능하다.",
     "gold_substrings": ["입사 3개월이 지난 정규직 직원", "재택근무는 주 2회까지 가능하며"]},
    # onboarding_guide.md
    {"question": "신규 입사자 오리엔테이션은 언제 어디서 진행하나요?",
     "reference": "월요일 오전 9시 30분, 본사 3층 라운지에서 진행한다.",
     "gold_substrings": ["본사 3층 라운지에서 오리엔테이션"]},
    {"question": "코드 저장소 계정은 어느 부서가 발급하고 얼마나 걸리나요?",
     "reference": "플랫폼팀이 발급하며 2일이 걸린다.",
     "gold_substrings": ["| 코드 저장소 | 플랫폼팀 | 2일 |"]},
]


def split_into_chunks(path: Path) -> list[dict]:
    """04_rag 공통 청크 규칙. 라이브러리 객체 대신 dict를 돌려주고, 각 구현이 Document/TextNode로 바꾼다.

    반환: [{"id", "text", "source", "section"}, ...]
    """
    chunks: list[dict] = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if lines[0].startswith("#"):
            section = lines[0].lstrip("# ")
            lines = lines[1:]
            if not lines:  # 제목만 있는 문단은 section만 바꾸고 청크는 만들지 않는다
                continue
        text = "\n".join(lines).strip()
        if len(text) < 20:
            continue
        chunks.append({"id": f"{path.stem}-{len(chunks):02d}", "text": text,
                       "source": path.name, "section": section})
    return chunks


def gold_ids(chunks: list[dict], item: dict) -> list[str]:
    """gold_substrings 중 하나라도 본문에 포함한 청크 id(청크 순서, 중복 없음). 구절이 여러 청크에 있으면 모두 정답."""
    return [c["id"] for c in chunks if any(s in c["text"] for s in item["gold_substrings"])]


def hit_rate(retrieved: list[str], gold: list[str], k: int) -> float:
    """상위 k개 안에 정답이 하나라도 있으면 1, 없으면 0. 질문 평균을 내면 '적중률'이 된다."""
    return 1.0 if set(retrieved[:k]) & set(gold) else 0.0


def recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    """정답 중 상위 k개 안에 들어온 비율. 정답이 하나면 hit_rate와 같고, 여러 개일 때 차이가 난다."""
    if not gold:
        return 0.0
    return len(set(retrieved[:k]) & set(gold)) / len(set(gold))


def mrr(retrieved: list[str], gold: list[str]) -> float:
    """첫 정답 순위(1부터)의 역수. 정답이 없으면 0. k로 자르지 않으므로 retrieved 전체(여기서는 top 10)를 본다."""
    gold_set = set(gold)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in gold_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    """이진 관련도 nDCG. DCG = Σ rel_i / log2(i+1) (i는 1부터), IDCG는 min(len(gold), k)개 정답이 맨 앞에 있을 때."""
    gold_set = set(gold)
    dcg = sum(1.0 / math.log2(i + 2) for i, doc_id in enumerate(retrieved[:k]) if doc_id in gold_set)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_set), k)))
    return dcg / idcg if idcg else 0.0


if __name__ == "__main__":
    # 손으로 계산할 수 있는 예로 정의를 점검한다(실행 미검증: 사용자 결정으로 작성자는 돌리지 않음).
    # 1) 정답이 2위: k=1이면 놓치고 k=3이면 찾는다. MRR = 1/2.
    assert hit_rate(["a", "b", "c"], ["b"], 1) == 0.0
    assert hit_rate(["a", "b", "c"], ["b"], 3) == 1.0
    assert mrr(["a", "b", "c"], ["b"]) == 0.5
    # 2) 정답 2개 중 1위·3위: recall@1 = 1/2, nDCG@3 = (1 + 1/log2(4)) / (1 + 1/log2(3)) ≈ 0.920
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 1) == 0.5
    assert math.isclose(ndcg_at_k(["a", "b", "c"], ["a", "c"], 3), (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))
    # 3) 정답이 맨 앞에 모두 있으면 nDCG = 1, 하나도 없으면 MRR·nDCG = 0
    assert ndcg_at_k(["a", "c", "b"], ["a", "c"], 3) == 1.0
    assert mrr(["x", "y"], ["a"]) == 0.0 and ndcg_at_k(["x", "y"], ["a"], 2) == 0.0
    print("지표 자기 점검 통과")
