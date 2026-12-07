"""
[주제] LLM 호출과 프롬프트 — LlamaIndex

학습 목표
- 챗 모델을 한 번 호출하고, system/user 메시지 역할이 응답에 주는 영향을 본다.
- 프롬프트 템플릿에 변수를 채워 재사용한다.
- 스트리밍으로 토큰을 받는 대로 출력하고, 첫 토큰까지 시간(TTFT)과 전체 시간을 비교한다.

핵심 개념
- ChatMessage: role(system/user/assistant)과 content를 가진 메시지 한 개.
- llm.chat(messages): 메시지 목록을 보내 ChatResponse 하나를 받는다(LangChain의 invoke에 해당).
- ChatPromptTemplate: 메시지 목록 형태의 템플릿. format_messages(**변수)로 ChatMessage 목록을 만든다.
  LlamaIndex에는 LCEL 같은 파이프 연산자가 없어서 "템플릿 채우기 → llm.chat" 두 줄로 잇는다.
- llm.stream_chat(messages): 제너레이터. 조각마다 r.delta(새로 생긴 텍스트)를 준다.

실행: uv run python 00_basics/01_llm_and_prompt/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import time

from dotenv import load_dotenv
from llama_index.core.llms import ChatMessage
from llama_index.core.prompts import ChatPromptTemplate
from llama_index.llms.ollama import Ollama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

QUESTION = "RAG를 한 문장으로 설명해줘."
SYSTEM_PROMPTS = {
    "a. 초등학생 선생님": "너는 초등학생에게 설명하는 선생님이다. 쉬운 비유를 써라.",
    "b. 시니어 ML 엔지니어": "너는 시니어 ML 엔지니어다. 전문 용어로 간결하게 답하라.",
}
TEMPLATE_VARS = [
    {"role": "여행 가이드", "n": 2, "topic": "제주도 겨울 여행"},
    {"role": "백엔드 개발자", "n": 3, "topic": "마이크로서비스 아키텍처"},
]
STREAM_QUESTION = "벡터 데이터베이스가 필요한 이유를 3가지 bullet로 설명해줘."


def title(text: str) -> None:
    print(f"\n{'=' * 60}\n{text}\n{'=' * 60}")


def main() -> None:
    # thinking=False: Ollama API에 think=false를 보내 qwen3의 <think> 추론을 끄고 답변만 받는다.
    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        request_timeout=120.0,
        thinking=False,
    )

    # 1. 단순 호출: user 메시지 하나만 보낸다.
    title("1. [단순 호출]")
    response = llm.chat([ChatMessage(role="user", content=QUESTION)])
    print(response.message.content)

    # 2. 메시지 역할: 질문은 같고 system 메시지만 바꾼다 → 말투·깊이가 달라지는지 본다.
    title("2. [메시지 역할]")
    for name, system in SYSTEM_PROMPTS.items():
        messages = [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=QUESTION),
        ]
        print(f"\n--- {name} ---")
        print(llm.chat(messages).message.content)

    # 3. 프롬프트 템플릿: {변수} 자리를 비워 둔 메시지 목록을 한 번 정의하고 값만 바꿔 재사용한다.
    title("3. [프롬프트 템플릿]")
    prompt = ChatPromptTemplate(
        message_templates=[
            ChatMessage(role="system", content="너는 {role}이다. 답은 {n}문장 이내로 한국어로 한다."),
            ChatMessage(role="user", content="{topic}의 장단점을 알려줘."),
        ]
    )
    for i, variables in enumerate(TEMPLATE_VARS):
        messages = prompt.format_messages(**variables)
        if i == 0:
            # 템플릿이 실제로 어떤 메시지 목록으로 바뀌는지 한 번 보여 준다.
            print("[템플릿을 채운 최종 메시지]")
            for m in messages:
                print(f"  {m.role.value}: {m.content}")
        print(f"\n--- role={variables['role']}, n={variables['n']}, topic={variables['topic']} ---")
        print(llm.chat(messages).message.content)

    # 4. 스트리밍: 생성되는 조각(delta)을 받는 대로 출력한다.
    title("4. [스트리밍]")
    stream_messages = [ChatMessage(role="user", content=STREAM_QUESTION)]
    start = time.perf_counter()
    ttft = None
    for chunk in llm.stream_chat(stream_messages):
        # 빈 조각(메타데이터만 있는 조각)은 첫 토큰으로 치지 않는다.
        if chunk.delta and ttft is None:
            ttft = time.perf_counter() - start
        print(chunk.delta or "", end="", flush=True)
    stream_total = time.perf_counter() - start
    print(f"\n\n첫 토큰까지(TTFT): {ttft or 0:.2f}초 / 전체: {stream_total:.2f}초")

    # 5. 비교: 같은 질문을 비스트리밍으로. 사용자는 전체 응답이 끝날 때까지 아무것도 못 본다.
    title("5. [비교 출력]")
    start = time.perf_counter()
    llm.chat(stream_messages)
    normal_total = time.perf_counter() - start
    print(f"비스트리밍 전체 시간: {normal_total:.2f}초")
    print(f"스트리밍   전체 시간: {stream_total:.2f}초 (첫 토큰 {ttft or 0:.2f}초)")
    print(
        "→ 총 생성 시간은 비슷하다. 스트리밍은 총 시간을 줄이는 게 아니라 "
        "첫 글자가 보이기까지의 체감 대기 시간(TTFT)을 줄인다."
    )


if __name__ == "__main__":
    main()
