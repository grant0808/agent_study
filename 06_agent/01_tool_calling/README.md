# 도구 호출(Tool Calling) 한 번의 왕복

## 개념
도구 호출은 모델이 함수를 직접 실행하는 기능이 아니다. 코드가 도구의 **이름·설명·인자 JSON 스키마**를 요청에 붙여 보내면, 모델은 답 대신 "이 도구를 이 인자로 불러 달라"는 **호출 요청**을 돌려준다. 실행은 코드가 하고, 결과를 `tool` 역할 메시지로 대화에 붙여 모델을 한 번 더 부른다. 모델은 함수 본문을 볼 수 없고 스키마만 보고 도구를 고르므로, 이름과 설명이 곧 도구의 사용 설명서다.

이 주제는 질문마다 이 왕복을 **딱 한 번**만 한다. 1차 호출 → 도구 실행 → 2차 호출에서 모델이 또 도구를 요청하면(예: "한빛DB를 개발하는 팀" → "그 팀의 팀장"처럼 lookup이 두 번 필요한 질문) 요청만 보여 주고 멈춘다. "왕복을 모델이 그만 요청할 때까지 반복"하는 것이 다음 주제 02_react_agent의 에이전트 루프다.

```mermaid
flowchart LR
    Q[System + 질문] --> L1[1차 호출: 도구 스키마 첨부]
    L1 -->|요청 없음| A1[도구 호출 없음 + 답]
    L1 -->|호출 요청 n개| X[코드가 도구 실행]
    X --> M[assistant 요청 메시지 + tool 결과 메시지 n개 추가]
    M --> L2[2차 호출: 도구 스키마 유지]
    L2 -->|답| A2[최종 답]
    L2 -->|또 요청| S[요청 print + 루프가 필요하다 → 멈춤]
```

도구 원본 함수는 `shared/agent_tools.py` 한 곳에 있다(순수 파이썬, 06_agent 02~07·07_mcp·08_projects가 재사용).

| 도구 | 하는 일 | 오류일 때 |
| --- | --- | --- |
| `calculate(expression)` | ast로 숫자·`+ - * / // % **`·괄호·단항 부호만 계산(eval 없음). 정수는 정수, 실수는 소수 4자리 | `"계산 오류: {이유}"` |
| `lookup_org(keyword)` | `data/graph/company_org.txt`를 줄 → `". "` 문장으로 나눠 keyword가 든 문장을 줄바꿈으로 이음 | `"결과 없음"` |
| `days_between(start_date, end_date)` | YYYY-MM-DD 두 날짜의 end − start 일수 | `"날짜 오류: {이유}"` |

오류를 예외가 아니라 문자열로 돌려주는 이유: 예외는 프로그램을 멈추지만, 문자열은 tool 메시지로 모델에게 전달돼 모델이 읽고 다음 행동을 정할 수 있다. 두 구현은 없는 도구 이름과 인자 오류도 같은 방식으로 `"도구 오류: 없는 도구 {이름}"`, `"도구 오류: {e}"` 문자열로 돌려준다.

## 실행
루트에서 실행한다. Ollama(`qwen3:8b`)가 켜져 있어야 한다. 이 주제는 임베딩을 쓰지 않는다.

```
PYTHONIOENCODING=utf-8 uv run python 06_agent/01_tool_calling/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 06_agent/01_tool_calling/llamaindex/main.py
PYTHONIOENCODING=utf-8 uv run python 06_agent/01_tool_calling/shared/agent_tools.py   # 도구 assert 자기 점검
```

출력(두 구현이 줄 모양까지 같다): 1) 도구 세 개의 OpenAI 함수 호출 형식 스키마 2) 질문 4개마다 `요청: 이름({인자})  id=...`, `실행: 이름 → 결과 앞 100자`, 2차 답 또는 중단 문구 3) 질문별 최종 답.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 함수 → 도구 | `StructuredTool.from_function(func, name, description)` | `FunctionTool.from_defaults(fn, name, description)` |
| 스키마 보기 | `convert_to_openai_tool(tool)` | `tool.metadata.to_openai_tool()` |
| 도구 붙여 호출 | `llm.bind_tools(tools)` → `.invoke(messages)` | `llm.chat_with_tools(tools, chat_history=..., allow_parallel_tool_calls=True)` |
| 호출 요청 꺼내기 | `AIMessage.tool_calls` (`{"name","args","id"}` dict 목록) | `llm.get_tool_calls_from_response(resp, error_on_no_tool_call=False)` (`ToolSelection` 목록) |
| 도구 실행 | `tool.invoke(args)` (pydantic 스키마로 인자 검증 후 호출) | `tool(**tool_kwargs).content` (검증 없이 kwargs로 바로 호출) |
| 결과 메시지 | `ToolMessage(content, tool_call_id, name)` | `ChatMessage(role="tool", content, additional_kwargs={"tool_call_id","name"})` |
| 요청 메시지 보존 | 1차 `AIMessage`를 그대로 append | 1차 `resp.message`(`ToolCallBlock` 포함)를 그대로 append |
| thinking 끄기 | `ChatOllama(reasoning=False)` | `Ollama(thinking=False)` |

### 설계 차이
- **도구를 "어디에 묶는가".** LangChain은 `bind_tools`로 도구 스키마를 미리 묶은 **새 Runnable**을 만들고, 이후 호출은 메시지만 넘긴다. 도구 목록이 모델 객체 쪽 설정이 된다. LlamaIndex는 `chat_with_tools(tools, ...)`처럼 **매 호출마다 도구를 인자로 넘긴다**. 그래서 "2차 호출에서도 도구 바인딩 유지"가 LangChain에서는 같은 `llm_with_tools`를 다시 쓰는 것이고, LlamaIndex에서는 `tools`를 또 넘기는 것이다.
- **호출 요청의 표현.** LangChain은 요청을 메시지의 필드(`AIMessage.tool_calls`)로 둔다. 메시지 하나가 "내용 + 요청 목록"을 함께 가진다. LlamaIndex는 메시지 내용을 블록 목록으로 보고 요청을 `ToolCallBlock`으로 담은 뒤, LLM 객체의 메서드(`get_tool_calls_from_response`)가 이를 `ToolSelection`으로 꺼낸다. 요청을 해석하는 책임이 메시지가 아니라 LLM 클래스에 있다.
- **인자 검증.** LangChain `StructuredTool`은 함수 시그니처로 pydantic 모델을 만들고 `invoke` 때 인자를 검증한다(이름·타입이 틀리면 검증 오류). LlamaIndex `FunctionTool.call`은 스키마는 만들지만 실행 때 검증하지 않고 원본 함수를 kwargs로 부른다(이름이 틀리면 파이썬 TypeError). 두 구현 모두 이 예외를 `"도구 오류: {e}"`로 바꾸므로 문구 앞부분은 같고 `{e}` 내용만 다르다.
- **병렬 요청.** LangChain은 모델이 낸 요청을 `tool_calls`에 모두 담는다. LlamaIndex Ollama 구현은 `allow_parallel_tool_calls`가 기본값 False면 `force_single_tool_call`로 **첫 요청 하나만 남긴다**(llama-index-llms-ollama 0.12.0 `base.py` `_validate_chat_with_tools_response`). 그래서 LlamaIndex 구현은 True로 켜서 두 구현 모두 요청을 전부 실행하게 맞췄다.
- **chat_history 변경.** LlamaIndex `_prepare_chat_with_tools`는 넘긴 `chat_history` 리스트에 직접 append한다. 그래서 복사본(`list(history)`)을 넘긴다. LangChain `invoke(messages)`는 리스트를 바꾸지 않는다.

### tool_call_id는 실제로 Ollama까지 가는가 (설치본 소스 확인)
명세는 "도구 결과를 tool_call_id로 요청에 연결"하라고 하고 두 구현 모두 그렇게 붙인다. 그러나 Ollama 서버 요청에서는 **두 라이브러리 모두 이 id가 빠진다**. 실제로 결과와 요청을 잇는 것은 "assistant의 tool_calls 다음에 tool 메시지가 순서대로 온다"는 **메시지 순서**뿐이다.

| 확인 지점 | LangChain (langchain-ollama 1.2.0) | LlamaIndex (llama-index-llms-ollama 0.12.0) |
| --- | --- | --- |
| 요청 id는 어디서 오나 | Ollama 응답에 id가 없어 `_get_tool_calls_from_response`가 `id=str(uuid4())`로 만든다(`chat_models.py` 209~222행) | `get_tool_calls_from_response`가 주석 "tool ids not provided by Ollama"와 함께 `tool_id=tool_call.tool_name`으로 채운다(`base.py` 365~397행). 같은 도구를 두 번 요청하면 id가 겹친다 |
| tool 메시지 변환 | `_convert_messages_to_ollama_messages`가 ToolMessage를 `{"role": "tool", "content", "images", "tool_call_id"}` dict로 만든다. `name`은 넣지 않는다(1020~1089행) | `_convert_to_ollama_messages`는 `blocks`와 `additional_kwargs["tool_calls"]`만 읽는다. `tool_call_id`·`name`은 dict에 들어가지 않는다(245~309행) |
| 서버 요청 직전 | ollama 파이썬 클라이언트 0.6.5 `_copy_messages`가 dict를 `Message.model_validate`로 다시 만든다(`ollama/_client.py` 1379~1383행). `Message`에는 `tool_call_id` 필드가 없고(`tool_name`은 있음, `ollama/_types.py` 304행~) pydantic 기본 설정이 모르는 키를 버리므로 여기서 빠진다 | 처음부터 넣지 않으므로 해당 없음 |
| 결과 | 서버에 가는 tool 메시지: role, content | 서버에 가는 tool 메시지: role, content |

그래서 이 주제의 `id=` 출력 값도 다르다. LangChain은 매번 새 uuid, LlamaIndex는 도구 이름이다. tool_call_id는 OpenAI 호환 API처럼 id를 실제로 주고받는 백엔드를 위한 **라이브러리 쪽 추상화**다. 두 라이브러리 모두 같은 코드를 백엔드만 바꿔 쓸 수 있도록 메시지에 id 자리를 두지만, Ollama 어댑터에서는 쓰이지 않는다. ollama `Message.tool_name` 필드가 있지만 두 어댑터 모두 채우지 않는다(위 버전 기준).

### 실행 결과 비교
**실행 미검증**: 사용자 결정으로 두 main.py와 shared 함수(자기 점검 포함)를 실행하지 않았다(Ollama 호출 없음). 검토는 py_compile, 모듈 import(main 미호출), inspect, 설치본 소스 대조, 손계산까지만 했다. 결과 수치와 모델 출력은 없다.

코드로 확인한 것:
- 두 구현은 같은 shared 함수, 글자 그대로 같은 도구 이름·설명(`TOOL_DESCRIPTIONS`), 시스템 프롬프트, 질문 4개, 중단 문구(`LOOP_NEEDED`)를 쓴다. print 줄 모양과 오류 문자열도 같다.
- shared assert 기대값은 company_org.txt와 손으로 대조했다: `lookup_org("한빛DB")`는 4문장, `calculate("(1280+640)*3")`은 `"5760"`, `days_between("2026-12-24", "2027-01-02")`는 `"9"`.
- 질문 3의 정답 근거는 "플랫폼팀은 ... 한빛DB를 개발한다."와 "박서연은 플랫폼팀의 팀장이고, ..."가 서로 다른 문장이라, `lookup_org("한빛DB")` 결과에는 팀장 이름이 없다. 그래서 모델이 2차 호출에서 `lookup_org("플랫폼팀")` 같은 요청을 다시 내고 중단 문구가 나올 수 있다(모델 행동이라 실행해야 안다).

직접 실행할 때 볼 것:
- 스키마 JSON: 두 라이브러리가 같은 함수에서 만든 `parameters`가 같은지(인자 이름 `expression`, `keyword`, `start_date`·`end_date`, 타입 string, required).
- 질문 1·2: 모델이 암산하지 않고 calculate·days_between을 부르는지. 시스템 프롬프트의 "계산은 반드시 calculate 도구로 한다"가 효과가 있는지.
- 질문 3: 1차에서 어떤 keyword를 고르는지, 2차에서 답하는지 또 요청하는지. 두 라이브러리가 같은 모델·temperature 0이어도 메시지 직렬화가 조금 달라 결과가 갈릴 수 있다.
- 질문 4: "도구 호출 없음"으로 끝나는지.

## 더 공부할 것
- 02_react_agent: 2차 호출의 "또 요청"을 멈추지 않고 실행해 모델이 답할 때까지 반복하는 루프. 이 주제의 `answer_once`를 while 문으로 바꾸는 것이 출발점이다.
- tool_call_id가 실제로 쓰이는 백엔드(OpenAI 호환 API)에서는 assistant의 tool_calls와 tool 메시지 id가 맞지 않으면 요청이 거부된다. Ollama에서 되던 코드도 백엔드를 바꾸면 이 연결이 중요해진다.
- 같은 도구를 한 번에 두 번 요청하면 LlamaIndex Ollama 구현은 id가 둘 다 도구 이름이라 구분이 안 된다. 순서에 기대는 구조의 한계다.
- LangChain은 `tool.invoke(tool_call)`(dict 대신 tool call 통째로)로 부르면 ToolMessage를 자동으로 만들어 준다. 이 주제는 tool_call_id 연결이 보이도록 직접 만들었다.
- 도구 설명은 모델이 도구를 고르는 유일한 근거다. `lookup_org` 설명의 "사람 이름이나 팀 이름 하나를 keyword로 준다"를 지우면 keyword 선택이 어떻게 바뀌는지 비교해 볼 수 있다.
