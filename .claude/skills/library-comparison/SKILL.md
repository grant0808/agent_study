---
name: library-comparison
description: "같은 학습 과제를 LangChain과 LlamaIndex로 구현한 두 코드를 실행·검증하고 동등성을 교차 확인한 뒤, 주제 폴더 README(개념 정리 + 비교 노트)를 쓰는 방법. study-reviewer가 검토할 때 사용한다. 단일 라이브러리 프로젝트(08_projects)의 검토에도 점검표 1~2번을 적용한다."
---

# 두 구현 검증과 비교 노트

## 점검표

검토 보고서(`_workspace/{part}__{topic}/02_reviewer_report.md`)에 항목마다 `ok` / `fix` / `미검증`과 근거를 적는다.

1. **실행** — `uv run python {파일}`이 오류 없이 끝나는가. 출력 일부를 근거로 붙인다.
2. **명세 준수** — 명세의 학습 목표, 입력 데이터, 파라미터, 테스트 질문을 모두 다뤘는가.
3. **동등성** — 두 구현이 같은 조건에서 같은 일을 하는가. 다르면 의도된 차이(라이브러리 한계 등)인지, 실수인지 구분한다. chunk 크기 단위가 다른 것처럼 숨은 차이도 찾는다(LangChain splitter는 기본 글자 수, LlamaIndex `SentenceSplitter`는 토큰 수).
4. **최신 API** — `study-code-conventions/references/`의 "쓰지 않는 옛 API"를 쓰지 않았는가.
5. **학습성** — 파일 머리 docstring(학습 목표·핵심 개념·실행·대응 구현)이 있고, 핵심 단계에 "왜"를 설명하는 주석이 있는가.

판정: 라이브러리별로 1~4가 모두 `ok`(또는 Ollama 미연결로 인한 1번 `미검증`)이면 `pass`, 아니면 `fix`. 5번은 `fix` 사유가 되지만 사소하면 권고로 남긴다.

## README 형식

두 라이브러리가 모두 `pass`일 때 `{part}/{topic}/README.md`를 쓴다.

```markdown
# {주제명}

## 개념
{이 기법이 푸는 문제, 동작 원리, 언제 쓰는지 — 5~10줄. 흐름이 있으면 mermaid 다이어그램 하나}

## 실행
uv run python {part}/{topic}/langchain/main.py
uv run python {part}/{topic}/llamaindex/main.py

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| {단계} | `{클래스/함수}` | `{클래스/함수}` |

### 설계 차이
{같은 개념을 어떤 추상화로 표현하는지. 예: Document/Runnable 파이프 vs Node/Index 중심}

### 실행 결과 비교
{같은 질문에 대한 두 출력의 요약과 차이의 원인}

## 더 공부할 것
- {관련 다음 주제, 실무에서 주의할 점}
```

- 비교 표의 클래스 이름은 실제 코드에 쓴 것만 적는다. 쓰지 않은 API로 표를 채우지 않는다.
- 실행 미검증이면 "실행 결과 비교" 대신 미검증 사실과 실행 방법을 적는다.
