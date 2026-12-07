"""
[주제] 구조화 출력(Structured Output) — LangChain

학습 목표
- 자유 텍스트 대신 Pydantic 모델(타입·필드 설명·제약)로 LLM 출력을 받는다.
- 구조화 출력을 얻는 두 방식을 비교한다.
  1) with_structured_output: 모델 API 차원에서 출력 형식을 강제 (ChatOllama 기본값은
     method="json_schema" → Ollama의 `format` 파라미터에 JSON 스키마를 넘겨 디코딩 자체를 제약)
  2) PydanticOutputParser: 프롬프트에 "이런 JSON으로 답해" 지시문을 넣고, 받은 텍스트를 파싱
- 받은 객체를 파이썬 코드에서 바로 집계·필터한다.

핵심 개념
- Runnable: LangChain의 실행 단위. `invoke()`로 호출하고 `|`로 이어 붙인다(LCEL).
- with_structured_output(Schema): LLM을 "Schema 객체를 돌려주는 Runnable"로 감싼다.
- OutputParser: LLM의 텍스트 출력을 파이썬 객체로 바꾸는 후처리 Runnable.

실행: uv run python 00_basics/02_structured_output/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, ValidationError

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DATA_PATH = Path("data/structured_output/reviews.txt")


# ---------------------------------------------------------------------------
# 스키마: 필드 description은 LLM에게 전달되는 "설명서"다.
# with_structured_output은 JSON 스키마에, PydanticOutputParser는 포맷 지시문에 이 설명을 넣는다.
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


# LlamaIndex 구현(../llamaindex/main.py)의 PROMPT_STR과 글자 단위로 같다. 같은 입력으로 두 라이브러리 결과를 비교하기 위해서다.
PROMPT_STR = "다음 상품 리뷰에서 정보를 추출하세요.\n\n리뷰: {review}"


def step1_structured_output(llm: ChatOllama, reviews: list[str]) -> list[Review]:
    """[1단계] with_structured_output 기본 방식으로 리뷰 3개를 Review 객체로 추출."""
    print("=" * 70)
    print("[1단계] llm.with_structured_output(Review)  (기본 method=json_schema)")
    print("=" * 70)
    # 반환값은 문자열이 아니라 Review 인스턴스다. 파싱·검증은 LangChain이 대신 한다.
    structured_llm = llm.with_structured_output(Review)
    results = []
    for i, text in enumerate(reviews, start=1):
        review = structured_llm.invoke([("human", PROMPT_STR.format(review=text))])
        print(f"\n--- 리뷰 {i}: {text[:40]}...")
        print(review.model_dump_json(indent=2))
        results.append(review)
    return results


def step2_output_parser(llm: ChatOllama, review_text: str, baseline: Review) -> None:
    """[2단계] PydanticOutputParser 방식으로 같은 리뷰를 다시 추출해 1단계와 비교."""
    print("\n" + "=" * 70)
    print("[2단계] PydanticOutputParser + get_format_instructions()")
    print("=" * 70)
    parser = PydanticOutputParser(pydantic_object=Review)
    # 이 방식은 모델 API의 형식 강제 기능을 쓰지 않는다. 오직 프롬프트 지시문에 의존하므로
    # 모델이 지시를 어기면(설명 문장 추가, 필드 누락) 파싱 단계에서 OutputParserException이 난다.
    format_instructions = parser.get_format_instructions()
    print("\n[포맷 지시문 앞 300자 — 프롬프트에 이 텍스트가 그대로 삽입된다]")
    print(format_instructions[:300])

    prompt = ChatPromptTemplate.from_messages(
        # 지시문은 user 메시지 끝에 붙인다(LlamaIndex LLMTextCompletionProgram과 같은 위치).
        [("human", PROMPT_STR + "\n\n{format_instructions}")]
    ).partial(format_instructions=format_instructions)
    chain = prompt | llm | parser  # LCEL: 프롬프트 → LLM(텍스트) → 파서(Review)
    parsed = chain.invoke({"review": review_text})

    print("\n[파서 방식 결과]")
    print(parsed.model_dump_json(indent=2))

    print("\n[1단계(with_structured_output) vs 2단계(PydanticOutputParser) 필드별 비교]")
    a, b = baseline.model_dump(), parsed.model_dump()
    for field in Review.model_fields:
        mark = "같음" if a[field] == b[field] else "다름"
        print(f"  {field:15} {mark:4} | 1단계={a[field]!r} | 2단계={b[field]!r}")


def step3_validation_failure() -> None:
    """[3단계] LLM 없이 범위를 벗어난 rating을 넣어 Pydantic 검증 실패를 체감."""
    print("\n" + "=" * 70)
    print("[3단계] 검증 실패 시뮬레이션: rating=7")
    print("=" * 70)
    # 구조화 출력의 이점: LLM이 "별점 7점" 같은 잘못된 값을 내도 스키마(ge=1, le=5)가
    # 경계에서 막아 준다. 자유 텍스트였다면 잘못된 값이 조용히 집계에 섞였을 것이다.
    # 실제 LLM 호출에서도 이 ValidationError가 with_structured_output / 파서 내부에서 발생한다.
    bad = {
        "product": "이어폰",
        "rating": 7,
        "sentiment": "positive",
        "pros": ["음질"],
        "cons": [],
        "needs_followup": False,
    }
    try:
        Review.model_validate(bad)
        print("검증 통과 (예상과 다름)")
    except ValidationError as e:
        print(f"ValidationError 발생:\n{e}")


def step4_use_objects(reviews: list[Review]) -> None:
    """[4단계] 받은 객체를 그대로 파이썬 코드에서 집계·필터."""
    print("\n" + "=" * 70)
    print("[4단계] 객체 활용: 집계·필터")
    print("=" * 70)
    # 문자열 파싱 없이 속성 접근만으로 계산할 수 있다. rating은 이미 int로 검증됐다.
    avg = sum(r.rating for r in reviews) / len(reviews)
    followups = [r.product for r in reviews if r.needs_followup]
    print(f"평균 rating: {avg:.2f}")
    print(f"판매자 대응 필요(needs_followup=True) 상품: {followups}")


def main() -> None:
    reviews = [line for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    # reasoning=False: qwen3의 thinking 출력을 끈다. 켜 두면 <think> 텍스트가 섞여
    # 특히 2단계(텍스트 파싱 방식)에서 JSON 파싱이 깨질 수 있다.
    llm = ChatOllama(
        model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False
    )

    results = step1_structured_output(llm, reviews)
    step2_output_parser(llm, reviews[0], results[0])
    step3_validation_failure()
    step4_use_objects(results)


if __name__ == "__main__":
    main()
