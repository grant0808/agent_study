"""
[07_mcp 03] RAG를 MCP 서버로 감싸기 — 클라이언트(LangChain 서버 호출, LLM 에이전트 없음)

학습 목표
- ./server.py(LangChain RAG)를 stdio 자식 프로세스로 띄워 search_docs·ask_docs를 직접 부른다.
- 서버 시작 시간(= 인덱스 구축 포함)과 도구 호출별 시간을 나눠 본다. 인덱스는 시작 시 한 번만 만들어진다.

핵심 개념
- 이 클라이언트 코드는 mcp SDK만 쓰고 LangChain을 import하지 않는다. ../llamaindex/main.py와 같은 코드다.
  서버가 어떤 라이브러리로 만들어졌든 클라이언트는 같은 방식으로 부른다 — 이것이 MCP로 감싸는 이유다.
- initialize 응답은 서버 lifespan(인덱스 구축)이 끝난 뒤 온다. 그래서 initialize까지의 시간을 "서버 시작 시간"으로 잰다.
- 서버의 stderr 로그는 이 터미널에 그대로 섞여 나온다(stdout만 프로토콜 통로).

실행: PYTHONIOENCODING=utf-8 uv run python 07_mcp/03_rag_as_mcp/langchain/main.py
서버: ./server.py
대응 구현: ../llamaindex/main.py
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import asyncio
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_PATH = Path(__file__).resolve().parent / "server.py"

RQ_QUESTIONS = [
    "보안 사고는 발견 후 얼마 안에 신고해야 하나요?",
    "재택근무 신청은 언제까지 해야 하나요?",
]


def _text(contents) -> str:
    """TextContent 목록에서 텍스트만 이어 붙인다."""
    return "\n".join(c.text for c in contents if hasattr(c, "text"))


async def _timed_call(session: ClientSession, name: str, args: dict) -> None:
    start = time.perf_counter()
    result = await session.call_tool(name, args)
    elapsed = time.perf_counter() - start
    print(f"\n--- {name}({args}) isError={result.isError} [{elapsed:.2f}s]\n{_text(result.content)}")


async def main() -> None:
    # 서버를 지금 쓰는 파이썬(가상환경)으로 띄운다. 그래야 서버도 같은 패키지를 본다.
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_PATH)])
    start = time.perf_counter()
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        init = await session.initialize()
        print(f"== 서버 {init.serverInfo.name} 시작(인덱스 구축 포함): {time.perf_counter() - start:.2f}s")

        # 1) 도구 목록: 이름·설명·입력 스키마 요약(인자 이름과 타입, 기본값).
        print("\n== 1) list_tools")
        for tool in (await session.list_tools()).tools:
            props = tool.inputSchema.get("properties", {})
            args = ", ".join(f"{k}: {v.get('type')}" + (f" = {v['default']}" if "default" in v else "")
                             for k, v in props.items())
            print(f"- {tool.name}({args}): {tool.description}")

        # 2) 질문마다 검색 결과와 답변. 각 호출 시간에는 인덱스 구축이 들어가지 않는다.
        print("\n== 2) 질문별 search_docs(top_k=3) / ask_docs")
        for q in RQ_QUESTIONS:
            print(f"\n=== 질문: {q}")
            await _timed_call(session, "search_docs", {"query": q, "top_k": 3})
            await _timed_call(session, "ask_docs", {"question": q})


if __name__ == "__main__":
    asyncio.run(main())
