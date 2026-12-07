"""
[주제] 구조화 출력 (Structured Output) — LlamaIndex

학습 목표
- 자유 텍스트 대신 Pydantic 모델(타입·필드 설명·제약)로 LLM 출력을 받는다.
- 구조화 출력을 얻는 방식(Ollama JSON 스키마 강제 vs 출력 파서)의 차이를 본다.
- 받은 객체를 파이썬 코드에서 바로 집계·필터하는 이점을 본다.

핵심 개념
- structured_predict(Review, prompt): LLM 응답을 Review 객체로 바로 돌려준다.
  Ollama 통합은 이 호출을 Ollama의 `format=<JSON 스키마>`(서버 쪽 제약 디코딩)로 처리한다.
  즉 모델이 스키마 밖의 토큰을 아예 못 내도록 막는 방식이다(도구 호출 아님).
- LLMTextCompletionProgram: 프롬프트 끝에 "이 JSON 스키마로 답하라"는 지시문을 붙이고,
  자유 텍스트 응답에서 JSON을 찾아 파싱하는 출력 파서 방식. 모델이 지시를 어기면 파싱 단계에서 실패한다.
- Program: LlamaIndex에서 "프롬프트 + LLM + 출력 파싱"을 묶어 Pydantic 객체를 돌려주는 실행 단위.

실행: PYTHONIOENCODING=utf-8 uv run python 00_basics/02_structured_output/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import PromptTemplate
from llama_index.core.program import LLMTextCompletionProgram
from llama_index.llms.ollama import Ollama
from pydantic import BaseModel, Field, ValidationError

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

REVIEWS_PATH = Path("data/structured_output/reviews.txt")


# ---------------------------------------------------------------------------
# 스키마: LangChain 구현과 같은 정의. description은 JSON 스키마에 그대로 실려 LLM에게 전달된다.
# ---------------------------------------------------------------------------
class Sentiment(str, Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"


class Review(BaseModel):
    """상품 리뷰 한 개에서 뽑아낸 구조화 정보."""

    product: str = Field(description="리뷰 대상 상품 종류 (예: 이어폰, 청소기)")
    rating: int = Field(ge=1, le=5, description="리뷰어가 준 별점, 1~5 정수")
    sentiment: Sentiment = Field(description="리뷰 전체의 감정: positive / neutral / negative")
    pros: list[str] = Field(description="리뷰에서 언급한 장점 목록, 없으면 빈 리스트")
    cons: list[str] = Field(description="리뷰에서 언급한 단점 목록, 없으면 빈 리스트")
    needs_followup: bool = Field(
        description="교환·환불 요청, 고객센터 미응답 등 판매자 대응이 필요하면 true"
    )


PROMPT_STR = "다음 상품 리뷰에서 정보를 추출하세요.\n\n리뷰: {review}"


def main() -> None:
    reviews = REVIEWS_PATH.read_text(encoding="utf-8").strip().splitlines()

    # thinking=False: qwen3의 추론 출력(<think>)을 끈다. 켜 두면 JSON 앞에 추론 텍스트가 섞여 파싱이 깨질 수 있다.
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,
        request_timeout=120.0,
    )
    prompt = PromptTemplate(PROMPT_STR)

    # ── 1단계: 기본 방식 (structured_predict → Ollama JSON 스키마 강제) ──────────
    print("=" * 60)
    print("[1단계] structured_predict(Review, ...) — Ollama format=JSON 스키마")
    print("=" * 60)
    results: list[Review] = []
    for i, review in enumerate(reviews, 1):
        r = llm.structured_predict(Review, prompt, review=review)
        results.append(r)
        print(f"\n--- 리뷰 {i} ---\n{r.model_dump_json(indent=2)}")

    # ── 2단계: 다른 방식 (LLMTextCompletionProgram → 출력 파서) ──────────────────
    print("\n" + "=" * 60)
    print("[2단계] LLMTextCompletionProgram — 프롬프트 지시문 + 출력 파서")
    print("=" * 60)
    # from_defaults가 내부에 PydanticOutputParser를 만들어 프롬프트에 붙인다.
    program = LLMTextCompletionProgram.from_defaults(
        output_cls=Review, prompt_template_str=PROMPT_STR, llm=llm
    )
    # 이 방식은 스키마를 '강제'하지 않고 프롬프트 뒤에 지시문으로 붙인다. 실제로 LLM에 가는 프롬프트 앞 300자를 본다.
    # 참고: 설치 버전(core 0.14.26)에서는 스키마의 중괄호가 {{ }}로 이스케이프된 채 그대로 전달된다.
    print(f"[프롬프트 앞 300자]\n{program.prompt.format(llm=llm, review=reviews[0])[:300]}\n...")

    r2 = program(review=reviews[0])
    print(f"\n[결과]\n{r2.model_dump_json(indent=2)}")

    print("\n[1단계 결과와 필드별 비교 (리뷰 1)]")
    d1, d2 = results[0].model_dump(), r2.model_dump()
    for key in d1:
        mark = "같음" if d1[key] == d2[key] else "다름"
        print(f"  {key:15} {mark}  1단계={d1[key]!r}  2단계={d2[key]!r}")

    # ── 3단계: 검증 실패 체감 (LLM 없이) ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("[3단계] 범위를 벗어난 rating=7 검증")
    print("=" * 60)
    # 구조화 출력의 이점: LLM이 그럴듯하지만 틀린 값(rating=7)을 내도 Pydantic이 경계에서 바로 막는다.
    # 자유 텍스트였다면 이 값이 집계 코드까지 흘러가 평균을 조용히 오염시켰을 것이다.
    try:
        Review.model_validate(
            {
                "product": "이어폰",
                "rating": 7,
                "sentiment": "positive",
                "pros": ["음질"],
                "cons": [],
                "needs_followup": False,
            }
        )
        print("검증 통과 (예상과 다름)")
    except ValidationError as e:
        print(f"ValidationError 발생:\n{e}")

    # ── 4단계: 활용 (객체를 그대로 집계·필터) ───────────────────────────────────
    print("\n" + "=" * 60)
    print("[4단계] 1단계 결과 활용")
    print("=" * 60)
    avg = sum(r.rating for r in results) / len(results)
    followups = [r.product for r in results if r.needs_followup]
    print(f"평균 rating: {avg:.2f}")
    print(f"판매자 대응 필요 상품: {followups}")


if __name__ == "__main__":
    main()
