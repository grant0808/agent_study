"""
[07_mcp 03] RAG를 MCP 서버로 감싸기 — LangChain 서버

학습 목표
- LangChain으로 만든 RAG(InMemoryVectorStore 검색 + ChatOllama 답변)를 MCP 도구 두 개로 내놓는다.
  클라이언트는 이 서버가 LangChain으로 만들어졌는지 모른다. 도구 이름·설명·inputSchema만 본다.
- 인덱스를 "언제" 만들지 본다: 도구 호출마다 만들면 매번 임베딩을 다시 하므로, 서버 시작 시 한 번 만든다.

핵심 개념
- lifespan: FastMCP(lifespan=...)에 넘기는 async 컨텍스트 매니저. 서버가 요청을 받기 전에 한 번 들어가고
  (여기서 인덱스 구축), yield한 값은 도구 안에서 ctx.request_context.lifespan_context로 꺼낸다.
  설치본 mcp 1.30.0의 저수준 Server.run은 lifespan에 먼저 들어간 뒤 세션을 만든다.
  그래서 클라이언트의 initialize 응답은 인덱스 구축이 끝난 뒤에 온다(= 클라이언트가 재는 "서버 시작 시간").
- import 시점에는 아무것도 만들지 않는다. 다른 파일이 이 모듈을 import하거나 inspect해도 Ollama를 부르지 않는다.
- Context: 도구 함수에 `ctx: Context` 인자를 두면 FastMCP가 주입한다. inputSchema에는 나타나지 않는다.
- stdio 서버에서 stdout은 프로토콜 통로다. print는 쓰지 않고 로그는 stderr로 보낸다.

사용: 07_mcp/04, 08_projects/03이 자식 프로세스로 띄운다. 도구 이름·설명·인자를 바꾸지 않는다.
직접 기동: uv run python 07_mcp/03_rag_as_mcp/langchain/server.py  (stdio로 대기)
클라이언트: ./main.py
대응 구현: ../llamaindex/server.py
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from mcp.server.fastmcp import Context, FastMCP

# 다른 작업 폴더에서 자식 프로세스로 떠도 data와 shared를 찾도록 이 파일 위치 기준으로 루트를 잡는다.
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "05_evaluation" / "01_retrieval_metrics" / "shared"))
from eval_common import MAIN_CORPUS, split_into_chunks  # noqa: E402

load_dotenv(ROOT / ".env")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n"
    "문맥:\n{context}\n\n질문: {question}"
)
ASK_TOP_K = 3


def log(msg: str) -> None:
    """stdout은 MCP 메시지 통로이므로 로그는 반드시 stderr로 보낸다."""
    print(f"[langchain-rag] {msg}", file=sys.stderr, flush=True)


def build_rag() -> dict:
    """청크 → Document → InMemoryVectorStore(bge-m3, 코사인), 그리고 답변 체인(LCEL)을 만든다."""
    # eval_common의 MAIN_CORPUS는 루트 기준 상대 경로라서 ROOT를 앞에 붙인다(작업 폴더와 무관하게).
    chunks = [c for p in MAIN_CORPUS for c in split_into_chunks(ROOT / p)]
    docs = [Document(page_content=c["text"],  # 본문만 임베딩된다.
                     metadata={"id": c["id"], "source": c["source"], "section": c["section"]})
            for c in chunks]
    store = InMemoryVectorStore(embedding=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL))
    store.add_documents(docs, ids=[c["id"] for c in chunks])
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    # LCEL: 프롬프트 → LLM → 문자열. 서버도 일반 LangChain 코드와 똑같이 체인을 쓴다.
    chain = ChatPromptTemplate.from_template(ANSWER_PROMPT) | llm | StrOutputParser()
    return {"store": store, "chain": chain, "n_chunks": len(chunks)}


@asynccontextmanager
async def lifespan(server: FastMCP):
    """서버 시작 시 한 번 인덱스를 만든다. 도구 호출마다 다시 임베딩하지 않기 위해서다."""
    start = time.perf_counter()
    rag = build_rag()
    log(f"인덱스 구축 완료: 청크 {rag['n_chunks']}개, {time.perf_counter() - start:.2f}s")
    yield rag


mcp = FastMCP("langchain-rag", lifespan=lifespan)


def _search(rag: dict, query: str, k: int) -> list[tuple[Document, float]]:
    # InMemoryVectorStore의 점수는 코사인 유사도(클수록 가깝다).
    return rag["store"].similarity_search_with_score(query, k=k)


@mcp.tool(name="search_docs",
          description="사내 보안·재택근무·온보딩 문서에서 query와 관련된 청크를 찾아 [id] 본문 형식으로 돌려준다.")
def search_docs(query: str, ctx: Context, top_k: int = 3) -> str:
    rag = ctx.request_context.lifespan_context
    k = max(1, min(10, top_k))  # 외부 입력이므로 1~10으로 자른다.
    results = _search(rag, query, k)
    log(f"search_docs(query={query!r}, top_k={top_k}->{k}) → {[d.metadata['id'] for d, _ in results]}")
    return "\n\n".join(f"[{d.metadata['id']}] (score={s:.4f}) {d.page_content}" for d, s in results)


@mcp.tool(name="ask_docs", description="사내 문서를 근거로 질문에 답하고 근거 청크 id를 함께 돌려준다.")
def ask_docs(question: str, ctx: Context) -> str:
    rag = ctx.request_context.lifespan_context
    results = _search(rag, question, ASK_TOP_K)
    context = "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d, _ in results)
    answer = rag["chain"].invoke({"context": context, "question": question}).strip()
    ids = [d.metadata["id"] for d, _ in results]
    log(f"ask_docs(question={question!r}) 근거 {ids}")
    return f"{answer}\n\n근거: {', '.join(ids)}"


if __name__ == "__main__":
    # 기본 전송은 stdio. lifespan(인덱스 구축)은 run 안에서 들어간다.
    mcp.run()
