"""
[주제] LLM 호출과 프롬프트 — LangChain

학습 목표
- 챗 모델을 한 번 호출(invoke)하고, system 메시지가 답변 스타일을 어떻게 바꾸는지 본다.
- ChatPromptTemplate에 변수를 채워 재사용하고, LCEL 파이프(prompt | llm | parser)로 잇는다.
- 스트리밍으로 첫 토큰까지 시간(TTFT)과 전체 시간을 비교한다.

핵심 개념
- Message: SystemMessage(역할·규칙), HumanMessage(사용자 질문), AIMessage(모델 응답)
- Runnable: invoke/stream을 공통으로 갖는 LangChain 실행 단위. 프롬프트·모델·파서 모두 Runnable이다.
- LCEL: `a | b | c`로 Runnable을 이어 한 체인으로 만드는 문법

실행: uv run python 00_basics/01_llm_and_prompt/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import os
import time

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

QUESTION = "RAG를 한 문장으로 설명해줘."
STREAM_QUESTION = "벡터 데이터베이스가 필요한 이유를 3가지 bullet로 설명해줘."


def title(text: str) -> None:
    print(f"\n{'=' * 60}\n{text}\n{'=' * 60}")


def main() -> None:
    # reasoning=False: qwen3의 <think> 추론을 Ollama 쪽에서 끄고 최종 답만 받는다.
    # (None이면 모델 기본값을 따라 <think> 블록이 content에 섞일 수 있다.)
    llm = ChatOllama(
        model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False
    )

    # 1. 단순 호출: 문자열 하나를 넘기면 HumanMessage 하나로 취급된다.
    title("1. [단순 호출]")
    print(llm.invoke(QUESTION).content)

    # 2. 메시지 역할: 질문은 같고 system 메시지만 바꿔 답변 톤·수준 차이를 본다.
    title("2. [메시지 역할]")
    systems = {
        "a. 초등학생 선생님": "너는 초등학생에게 설명하는 선생님이다. 쉬운 비유를 써라.",
        "b. 시니어 ML 엔지니어": "너는 시니어 ML 엔지니어다. 전문 용어로 간결하게 답하라.",
    }
    for label, system in systems.items():
        reply = llm.invoke([SystemMessage(system), HumanMessage(QUESTION)])
        print(f"\n--- {label} ---\n{reply.content}")

    # 3. 프롬프트 템플릿: {변수} 자리만 바꿔 같은 프롬프트 구조를 재사용한다.
    title("3. [프롬프트 템플릿]")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "너는 {role}이다. 답은 {n}문장 이내로 한국어로 한다."),
            ("user", "{topic}의 장단점을 알려줘."),
        ]
    )
    # StrOutputParser: AIMessage에서 .content 문자열만 꺼낸다.
    chain = prompt | llm | StrOutputParser()
    variable_sets = [
        {"role": "여행 가이드", "n": 2, "topic": "제주도 겨울 여행"},
        {"role": "백엔드 개발자", "n": 3, "topic": "마이크로서비스 아키텍처"},
    ]
    # 템플릿이 실제로 어떤 메시지 목록이 되는지 한 번 보여 준다(LLM 호출 없음).
    print("[템플릿을 채운 메시지 목록]")
    for m in prompt.invoke(variable_sets[0]).to_messages():
        print(f"  {m.type}: {m.content}")
    for variables in variable_sets:
        print(f"\n--- {variables} ---\n{chain.invoke(variables)}")

    # 4. 스트리밍: 토큰 조각(AIMessageChunk)을 받는 대로 출력한다.
    title("4. [스트리밍]")
    start = time.perf_counter()
    ttft = None
    for chunk in llm.stream(STREAM_QUESTION):
        if ttft is None and chunk.content:  # 빈 조각(메타데이터만)은 첫 토큰으로 치지 않는다.
            ttft = time.perf_counter() - start
        print(chunk.content, end="", flush=True)
    stream_total = time.perf_counter() - start
    print(f"\n\n첫 토큰까지(TTFT): {ttft or 0:.2f}초 / 전체: {stream_total:.2f}초")

    # 5. 비교: 같은 질문을 비스트리밍으로 호출하면 전체 답이 나올 때까지 아무것도 보이지 않는다.
    title("5. [비교 출력]")
    start = time.perf_counter()
    llm.invoke(STREAM_QUESTION)
    invoke_total = time.perf_counter() - start
    print(f"비스트리밍 전체: {invoke_total:.2f}초")
    print(f"스트리밍 전체:   {stream_total:.2f}초 (TTFT {ttft or 0:.2f}초)")
    print(
        "정리: 두 방식의 전체 시간은 비슷하다. 스트리밍은 총 생성 시간을 줄이지 않고,\n"
        "      사용자가 첫 글자를 보기까지의 체감 대기 시간(TTFT)을 줄인다."
    )


if __name__ == "__main__":
    main()
