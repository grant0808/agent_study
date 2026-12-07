# 구조화 출력 (Structured Output)

## 개념
LLM의 답을 자유 텍스트로 받으면 코드에서 쓰기 전에 문자열을 다시 해석해야 하고, 형식이 조금만 어긋나도 깨진다. 구조화 출력은 Pydantic 모델(필드 타입, 한국어 description, `ge=1, le=5` 같은 제약)로 "받고 싶은 모양"을 정의하고, LLM 출력을 그 모델의 객체로 받는다.
- **description은 LLM에게 가는 설명서다.** 모델의 JSON 스키마에 실려 프롬프트(또는 API 파라미터)로 전달된다. 그래서 두 구현은 description까지 글자 단위로 같게 맞췄다.
- **방식 1 — 스키마 강제(제약 디코딩)**: JSON 스키마를 Ollama API의 `format` 파라미터로 넘긴다. 서버가 디코딩 단계에서 스키마 밖의 토큰을 막으므로 형식이 깨질 일이 거의 없다. 도구 호출이 아니다.
- **방식 2 — 출력 파서**: 프롬프트 끝에 "이 JSON 스키마로 답하라"는 지시문을 붙이고, 돌아온 텍스트에서 JSON을 찾아 파싱한다. 모델이 지시를 어기면(설명 문장 추가, 필드 누락) 파싱 단계에서 실패한다.
- **검증**: 어느 방식이든 마지막에 Pydantic이 값을 검증한다. `rating=7`처럼 그럴듯하지만 틀린 값은 `ValidationError`로 경계에서 막혀, 집계 코드에 조용히 섞이지 않는다.
- 객체로 받으면 `r.rating`, `r.needs_followup`처럼 속성 접근만으로 평균·필터를 계산할 수 있다.

```mermaid
flowchart LR
    S[Pydantic Review<br/>타입·description·제약] --> J[JSON 스키마]
    J -->|방식 1: format 파라미터| O1[Ollama 제약 디코딩] --> V[Pydantic 검증]
    J -->|방식 2: 프롬프트 지시문| O2[Ollama 자유 텍스트] --> P[JSON 찾기·파싱] --> V
    V -->|통과| R[Review 객체 → 집계·필터]
    V -->|실패| E[ValidationError]
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 00_basics/02_structured_output/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 00_basics/02_structured_output/llamaindex/main.py
```
Ollama가 떠 있고 `qwen3:8b`(또는 `.env`의 `LLM_MODEL`)가 받아져 있어야 한다. 입력은 `data/structured_output/reviews.txt`(리뷰 3줄).

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 모델 생성 | `ChatOllama(..., temperature=0, reasoning=False)` | `Ollama(..., temperature=0, thinking=False, request_timeout=120.0)` |
| 스키마 | `Review(BaseModel)` + `Sentiment(str, Enum)` (두 파일 동일) | 같음 |
| 1단계 기본 방식 | `llm.with_structured_output(Review)` → `.invoke([("human", ...)])` | `llm.structured_predict(Review, PromptTemplate(PROMPT_STR), review=...)` |
| 1단계 내부 동작 | 기본 `method="json_schema"` → Ollama `format=<스키마>` | Ollama `format=<스키마>` (`model_json_schema()`) |
| 2단계 파서 방식 | `PydanticOutputParser(pydantic_object=Review)` + `get_format_instructions()` | `LLMTextCompletionProgram.from_defaults(output_cls=Review, prompt_template_str=...)` |
| 2단계 조립 | `ChatPromptTemplate.from_messages(...).partial(...) \| llm \| parser` | Program 객체가 프롬프트·LLM·파서를 묶음, `program(review=...)` |
| 3단계 검증 실패 | `Review.model_validate({... "rating": 7 ...})` → `ValidationError` | 같음 (순수 Pydantic) |
| 4단계 활용 | `sum(r.rating ...)`, `[r.product for r in ... if r.needs_followup]` | 같음 |

### 설계 차이
- **LangChain은 "LLM을 감싸 다른 Runnable로 만든다."** `with_structured_output(Review)`는 LLM을 "메시지를 받아 Review를 돌려주는 Runnable"로 바꾼다. 파서 방식도 `OutputParser`라는 독립 Runnable이라 `prompt | llm | parser`로 이어 붙인다. 프롬프트·모델·파서가 각각 따로 보이고, 지시문을 어디에 넣을지(`partial`)도 사용자가 직접 정한다.
- **LlamaIndex는 "LLM 메서드 + Program 객체"로 표현한다.** 기본 방식은 `llm.structured_predict(출력 클래스, 프롬프트, 변수)` 메서드 한 번이고, 파서 방식은 프롬프트·LLM·출력 파서를 한 객체로 묶은 `LLMTextCompletionProgram`이다. 지시문을 붙이는 일은 Program이 내부에서 처리한다(`from_defaults`가 `PydanticOutputParser`를 만들어 프롬프트 템플릿에 연결).
- **지시문 내용이 다르다.** LangChain은 `The output should be formatted as a JSON instance that conforms to the JSON schema below...`로 예시까지 설명하고, LlamaIndex는 `Here's a JSON schema to follow:` 뒤에 스키마를 붙인다. 두 구현은 앞부분 프롬프트(`PROMPT_STR`)와 위치(user 메시지 끝)를 맞췄으므로, 2단계 결과 차이는 이 지시문 차이에서 온다.
- **1단계는 두 라이브러리가 같은 메커니즘이다.** 정적 확인 결과 LLM에 가는 user 메시지가 글자 단위로 같고, `format`으로 넘기는 JSON 스키마도 같다. 라이브러리가 다른데도 1단계 결과가 다르다면 그것은 라이브러리 차이가 아니라 모델 쪽 비결정성이다.
- **thinking 끄기**: qwen3의 `<think>` 텍스트가 섞이면 특히 2단계 파싱이 깨질 수 있어 두 구현 모두 끈다(`reasoning=False` / `thinking=False`, 둘 다 Ollama `think=false`).

### 학습 포인트: LlamaIndex 2단계의 `{{ }}` 이스케이프
LlamaIndex 2단계에서 실제로 LLM에 가는 프롬프트를 찍으면 스키마의 중괄호가 `{{"$defs": {{"Sentiment": ...`처럼 두 겹이다. 구현 실수가 아니라 llama-index-core 0.14.26의 동작이다.
1. `PromptTemplate.format()`이 먼저 `{review}` 같은 변수를 채운 **뒤에** `output_parser.format(prompt)`로 지시문을 붙인다.
2. `PydanticOutputParser.format()`은 `get_format_string(escape_json=True)`를 쓰므로 `{`→`{{`, `}`→`}}`로 바꾼다.
3. 이 이스케이프는 "나중에 한 번 더 `.format()`될 템플릿"을 위한 것인데, 이 경로에서는 그 뒤에 다시 포맷하지 않는다. 그래서 `{{ }}`가 그대로 Ollama까지 간다.

배울 점: 출력 파서 방식에서는 **모델이 실제로 받는 프롬프트를 직접 찍어 보는 것**이 중요하다. 추상화가 지시문을 대신 붙여 주면 무엇이 붙었는지 보이지 않는다. 모델은 대개 두 겹 중괄호를 보고도 올바른 JSON을 내지만, 그대로 따라 하면 파싱이 실패할 수 있다. LangChain은 지시문을 `partial`로 변수 값으로 넣으므로 이 문제가 없다(변수 값은 다시 포맷되지 않는다).

### 실행 결과 비교
2026-12-07, qwen3:8b(Ollama), temperature=0으로 두 구현을 실행했다. 둘 다 오류 없이 끝났고, **1·2단계 추출 결과가 두 라이브러리에서 글자 단위로 같았다.** 두 라이브러리 모두 1단계는 Ollama `format`에 같은 JSON 스키마를 넘기므로 모델 입력이 같기 때문이다.

| 리뷰 | rating | sentiment | needs_followup | 기대값 |
| --- | --- | --- | --- | --- |
| 1 이어폰 | 3 | neutral | true | 3 / true ✅ |
| 2 무선 청소기 | 5 | positive | **true** | 5 / positive / **false** ❌ |
| 3 키보드 | 1 | negative | true | 1 / negative / true ✅ |

- **모델 판단 한계**: 리뷰 2는 단점("무게가 무거움")만 있고 대응 요청이 없는데 qwen3:8b가 `needs_followup=true`로 답했다. 필드 설명에 "단점·아쉬움만 적은 경우는 false"를 덧붙여 다시 돌려도 결과가 같아 되돌렸다. 스키마 형식은 지켜도 bool 판단은 모델 능력에 달려 있다. 더 큰 모델로 바꾸거나 few-shot 예시를 넣는 것이 다음 시도다.
- **2단계 방식 비교(리뷰 1)**: 파서 방식(LangChain `PydanticOutputParser`, LlamaIndex `LLMTextCompletionProgram`)도 product·rating·sentiment·needs_followup은 1단계와 같았다. 자유 서술 필드인 pros/cons는 달랐다(1단계는 3개를 정리한 문장, 2단계는 원문을 그대로 뽑은 1개).
- **`{{ }}` 이스케이프**: LlamaIndex 2단계는 두 겹 중괄호 스키마를 받고도 파싱에 성공했다. 이번 모델·입력에서는 문제가 드러나지 않았지만, 프롬프트가 의도와 다르게 들어간다는 사실은 그대로다.
- **4단계**: 평균 rating 3.00, 대응 필요 상품 `['이어폰', '무선 청소기', '키보드']`. 리뷰 2를 잘못 판단한 것이 그대로 집계에 반영된다. 구조화 출력은 타입만 검증하고 값이 맞는지는 검증하지 않는다.

## 더 공부할 것
- LangChain `with_structured_output`의 다른 method(`function_calling`, `json_mode`)와 `include_raw=True`로 파싱 실패를 잡아 보는 법
- LlamaIndex `llm.as_structured_llm(Review)`(명세의 다른 선택지)와 `FunctionCallingProgram`
- 파싱·검증 실패 시 재시도(오류 메시지를 다시 프롬프트에 넣기) — 실무에서는 출력 파서 방식에 거의 필수
- description 문구가 추출 품질에 주는 영향: 같은 스키마에서 description만 바꿔 결과를 비교해 보기
