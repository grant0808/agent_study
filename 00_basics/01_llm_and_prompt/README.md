# LLM 호출과 프롬프트

## 개념
LLM 애플리케이션의 가장 작은 단위는 "메시지 목록을 보내고 응답 하나를 받는" 호출이다.
- **메시지 역할**: `system`은 모델의 역할·규칙을, `user`는 실제 질문을, `assistant`는 모델의 응답을 담는다. 질문이 같아도 system 메시지만 바꾸면 답의 말투와 깊이가 달라진다.
- **프롬프트 템플릿**: `{role}`, `{topic}` 같은 자리만 비워 둔 메시지 목록을 한 번 정의하고 값만 바꿔 재사용한다. 프롬프트를 코드에 흩어 놓지 않고 한곳에서 관리할 수 있다.
- **스트리밍**: 모델이 토큰을 만드는 대로 받는다. 전체 생성 시간은 그대로지만 첫 토큰까지 시간(TTFT)이 짧아져 사용자가 기다리는 느낌이 줄어든다.
- qwen3는 기본으로 `<think>` 추론을 출력할 수 있어 두 구현 모두 라이브러리 옵션으로 끈다(LangChain `reasoning=False`, LlamaIndex `thinking=False`, 둘 다 Ollama API의 `think=false`로 전달).

```mermaid
flowchart LR
    V[변수 dict] --> T[프롬프트 템플릿]
    T --> M[메시지 목록<br/>system + user]
    M --> L[챗 모델<br/>Ollama qwen3]
    L -->|비스트리밍| R[응답 전체]
    L -->|스트리밍| S[토큰 조각들]
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 00_basics/01_llm_and_prompt/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 00_basics/01_llm_and_prompt/llamaindex/main.py
```
Ollama가 떠 있고 `qwen3:8b`(또는 `.env`의 `LLM_MODEL`)가 받아져 있어야 한다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 모델 생성 | `ChatOllama(..., temperature=0, reasoning=False)` | `Ollama(..., temperature=0, thinking=False, request_timeout=120.0)` |
| 메시지 | `SystemMessage`, `HumanMessage` (문자열도 허용) | `ChatMessage(role="system"/"user", ...)` |
| 단순 호출 | `llm.invoke("질문")` → `.content` | `llm.chat([ChatMessage])` → `.message.content` |
| 템플릿 정의 | `ChatPromptTemplate.from_messages([("system", ...), ("user", ...)])` | `ChatPromptTemplate(message_templates=[ChatMessage, ...])` |
| 템플릿 채우기 | `prompt.invoke(vars).to_messages()` | `prompt.format_messages(**vars)` |
| 템플릿 + 호출 | `prompt \| llm \| StrOutputParser()` 체인의 `invoke(vars)` | `llm.chat(prompt.format_messages(**vars))` 두 단계 |
| 스트리밍 | `llm.stream(...)` → `chunk.content` | `llm.stream_chat(...)` → `chunk.delta` |

### 설계 차이
- **LangChain은 모든 것을 Runnable로 본다.** 프롬프트, 모델, 파서가 같은 인터페이스(`invoke`/`stream`)를 가지므로 `|`로 이어 체인 하나를 만들고, 체인 자체도 다시 Runnable이 된다. 그래서 템플릿을 채우는 일도 `prompt.invoke(vars)`이고, 모델 출력(`AIMessage`)에서 문자열을 꺼내는 일도 `StrOutputParser`라는 별도 단계로 표현한다.
- **LlamaIndex는 LLM 객체의 메서드 중심이다.** 템플릿은 `format_messages`로 메시지 목록을 만드는 도구일 뿐이고, 호출은 `llm.chat`/`llm.complete` 같은 메서드가 맡는다. 파이프 연산자가 없어 "채우기 → 호출"을 코드 두 줄로 직접 잇는다. 응답은 `ChatResponse.message.content`로 바로 문자열이라 파서가 필요 없다. LlamaIndex에서 조립 단위로 쓰는 것은 이후 주제의 Index·QueryEngine 같은 상위 객체다.
- **메시지 표현**: LangChain은 역할마다 클래스가 따로 있고(`SystemMessage`, `HumanMessage`, 출력 시 type은 `human`), LlamaIndex는 `ChatMessage` 하나에 `role` 필드(`user`)를 둔다.
- **스트리밍 조각**: LangChain `AIMessageChunk.content`는 이번 조각의 텍스트이고 조각끼리 `+`로 합칠 수 있다. LlamaIndex `ChatResponse`는 `delta`(이번 조각)와 `message.content`(지금까지 누적)를 함께 준다.
- **타임아웃**: LlamaIndex 구현만 `request_timeout=120.0`을 준다. 기본 타임아웃이 짧아 8B 모델의 첫 로딩에서 실패할 수 있기 때문이며, 응답 내용에는 영향이 없다.

### 실행 결과 비교
2026-12-07, qwen3:8b(Ollama), temperature=0으로 두 구현을 실행했다. 둘 다 오류 없이 끝났다.

| 항목 | LangChain | LlamaIndex |
| --- | --- | --- |
| 1단계 응답 | "RAG는 대규모 언어 모델과 문서 데이터베이스를 결합하여 …" | 글자 단위로 같음 |
| 2단계 a(초등학생 선생님) | "컴퓨터가 책이나 인터넷에서 배운 내용을 바탕으로 …" (반말·쉬운 말) | 같음 |
| 2단계 b(시니어 ML 엔지니어) | "Retrieval-Augmented Generation을 의미하며 …" (전문 용어) | 같음 |
| 3단계 `n` 문장 제한 | 2문장·2문장 지킴 | 2문장·2문장 지킴 |
| 4단계 TTFT / 스트리밍 전체 | 0.03초 / 2.80초 | 0.06초 / 4.22초 |
| 5단계 비스트리밍 전체 | 2.60초 | 4.22초 |
| `<think>` 블록 | 없음 (`reasoning=False`) | 없음 (`thinking=False`) |

- **system 메시지 효과**: 같은 질문인데 a는 반말·비유, b는 영문 풀네임과 전문 용어로 답했다. 역할 지정이 말투와 수준을 바꾼다.
- **스트리밍**: 두 구현 모두 전체 시간은 비스트리밍과 거의 같고, 첫 토큰은 0.1초 안에 나왔다. 스트리밍은 총 시간이 아니라 체감 대기 시간을 줄인다.
- **응답 차이**: temperature=0이라 대부분 같았지만 3단계 제주도 답의 둘째 문장, 4단계 bullet 문구는 달랐다. 로컬 모델도 완전 결정적이지는 않다.
- **시간 차이**: 두 구현의 시간 차이는 실행 순서(모델이 이미 메모리에 올라 있었는지)와 GPU 상태 영향이 커서, 라이브러리 성능 차이로 읽으면 안 된다.

## 더 공부할 것
- temperature=0이어도 로컬 모델 출력이 완전히 같지는 않을 수 있다. 두 라이브러리 응답 차이를 볼 때 같은 라이브러리로 여러 번 돌려 편차부터 확인한다.
- 비동기 호출(`ainvoke`/`astream`, `achat`/`astream_chat`)과 여러 요청 동시 처리.
- 구조화 출력(LangChain `with_structured_output`, LlamaIndex `as_structured_llm`) — 다음 주제들에서 응답을 문자열이 아닌 객체로 받는 방법.
- `reasoning=True`로 바꾸면 LangChain은 추론을 `additional_kwargs["reasoning_content"]`에, LlamaIndex는 `ThinkingBlock`에 따로 담는다. 추론 시간이 TTFT에 어떻게 반영되는지 비교해 볼 만하다.
