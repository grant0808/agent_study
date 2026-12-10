"""
[07_mcp 03] RAG를 MCP 서버로 감싸기 — 클라이언트(LlamaIndex 서버 호출, LLM 에이전트 없음)

학습 목표
- 서버를 stdio 자식 프로세스로 띄워 list_tools → call_tool(search_docs, ask_docs)을 직접 부른다.
- 서버 시작(인덱스 구축) 시간과 도구 호출별 시간을 재서, "인덱스는 시작 시 한 번"의 효과를 본다.

핵심 개념
- 클라이언트 코드는 mcp SDK만 쓰므로 LangChain 쪽과 똑같다. 차이는 서버 구현(./server.py)에만 있다.
- 설치본 FastMCP는 lifespan(인덱스 구축)을 마친 뒤 initialize에 응답한다.
  그래서 initialize까지 걸린 시간 ≈ 프로세스 기동 + 인덱스 구축 시간이다.
- MCP 클라이언트 API는 async라서 main을 asyncio.run으로 돌린다.

실행: PYTHONIOENCODING=utf-8 uv run python 07_mcp/03_rag_as_mcp/llamaindex/main.py
실행 미검증(사용자 결정으로 실행하지 않음): py_compile·import 확인까지만 했다.
대응 구현: ../langchain/main.py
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
