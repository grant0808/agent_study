"""
[07_mcp 03] RAG를 MCP 서버로 감싸기 — LlamaIndex 서버

학습 목표
- LlamaIndex로 만든 RAG(VectorStoreIndex + Ollama)를 MCP 도구 두 개(search_docs, ask_docs)로 내놓는다.
  그러면 LangChain 에이전트, IDE, 데스크톱 앱 등 어떤 MCP 클라이언트도 같은 검색·답변을 쓸 수 있다.
- 인덱스는 "서버 시작 시 한 번" 만든다. 도구 호출마다 만들면 호출마다 임베딩 비용을 다시 낸다.

핵심 개념
- lifespan: FastMCP(lifespan=...)에 넘기는 async 컨텍스트 매니저. 설치본(mcp 1.30.0)의 lowlevel
  Server.run은 세션을 열기 "전에" lifespan에 들어가므로, 인덱스 구축이 끝나야 initialize 응답이 나간다.
  yield한 값은 도구 안에서 ctx.request_context.lifespan_context로 꺼낸다.
  모듈 전역에서 만들지 않은 이유: import만 해도 Ollama 임베딩이 돌면 안 되기 때문이다(검사·재사용이 쉬워짐).
- stdio 서버의 stdout은 JSON-RPC 통로다. print를 쓰면 프로토콜이 깨지므로 로그는 stderr로만 쓴다.
- TextNode: LlamaIndex의 청크 단위(본문 + metadata + id). id_를 청크 id로 지정해 근거 id로 그대로 쓴다.

사용: ./main.py, 07_mcp/04가 자식 프로세스로 띄운다. 도구 이름·설명·인자를 바꾸지 않는다.
직접 기동: uv run python 07_mcp/03_rag_as_mcp/llamaindex/server.py  (stdio로 대기)
실행 미검증(사용자 결정으로 실행하지 않음): py_compile·import·inspect 확인까지만 했다.
대응 구현: ../langchain/server.py
"""
import os
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from mcp.server.fastmcp import Context, FastMCP

# 다른 작업 폴더에서 자식 프로세스로 떠도 같은 파일을 찾도록 이 파일 위치 기준으로 루트를 잡는다.
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "05_evaluation" / "01_retrieval_metrics" / "shared"))
from eval_common import MAIN_CORPUS as _CORPUS_REL, split_into_chunks  # noqa: E402

load_dotenv(ROOT / ".env")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# eval_common의 경로는 루트 기준 상대 경로라, 서버가 어느 cwd에서 떠도 되도록 ROOT를 붙인다.
MAIN_CORPUS = [ROOT / p for p in _CORPUS_REL]
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n"
    "문맥:\n{context}\n\n질문: {question}"
)
ASK_TOP_K = 3


def log(msg: str) -> None:
    """stdout은 MCP 통로라서 로그는 stderr로 보낸다."""
    print(msg, file=sys.stderr, flush=True)


@dataclass
class RagState:
    """lifespan이 만들어 도구들에 건네는 상태."""
    index: VectorStoreIndex
    llm: Ollama


def build_nodes() -> list[TextNode]:
    """공통 청크 규칙(shared split_into_chunks) → TextNode. 본문만 임베딩되도록 metadata 키를 모두 뺀다."""
    nodes = []
    for path in MAIN_CORPUS:
        for c in split_into_chunks(path):
            metadata = {"id": c["id"], "source": c["source"], "section": c["section"]}
            nodes.append(TextNode(
                id_=c["id"], text=c["text"], metadata=metadata,
                # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다. LangChain과 같게 본문만 쓴다.
                excluded_embed_metadata_keys=list(metadata),
                excluded_llm_metadata_keys=list(metadata),
            ))
    return nodes


@asynccontextmanager
async def lifespan(_: FastMCP) -> AsyncIterator[RagState]:
    """서버 시작 시 1회: 청크 → 임베딩 → 인메모리 인덱스(SimpleVectorStore, 코사인)."""
    start = time.perf_counter()
    nodes = build_nodes()
    # Settings 전역 대신 객체에 직접 넘긴다. Settings.llm을 안 건드리므로 기본 OpenAI LLM도 만들어지지 않는다.
    embed = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    index = VectorStoreIndex(nodes, embed_model=embed)
    llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0,
                 thinking=False, request_timeout=120.0)
    log(f"[llamaindex-rag] 인덱스 구축 완료: 청크 {len(nodes)}개, {time.perf_counter() - start:.2f}s")
    yield RagState(index=index, llm=llm)


mcp = FastMCP("llamaindex-rag", lifespan=lifespan)


@mcp.tool(description="사내 보안·재택근무·온보딩 문서에서 query와 관련된 청크를 찾아 [id] 본문 형식으로 돌려준다.")
async def search_docs(query: str, top_k: int = 3, ctx: Context = None) -> str:
    # ctx: Context 인자는 FastMCP가 채워 주며 inputSchema에는 나오지 않는다.
    state: RagState = ctx.request_context.lifespan_context
    top_k = max(1, min(10, top_k))  # 외부 입력이므로 1~10으로 자른다
    results = await state.index.as_retriever(similarity_top_k=top_k).aretrieve(query)
    return "\n\n".join(f"[{r.node.node_id}] (score={r.score:.4f}) {r.node.get_content()}" for r in results)


@mcp.tool(description="사내 문서를 근거로 질문에 답하고 근거 청크 id를 함께 돌려준다.")
async def ask_docs(question: str, ctx: Context = None) -> str:
    state: RagState = ctx.request_context.lifespan_context
    results = await state.index.as_retriever(similarity_top_k=ASK_TOP_K).aretrieve(question)
    context = "\n\n".join(f"[{r.node.node_id}] {r.node.get_content()}" for r in results)
    # 명세의 ANSWER_PROMPT를 그대로 채워 LLM에 한 번 보낸다(as_query_engine의 기본 프롬프트를 쓰지 않음).
    response = await state.llm.acomplete(ANSWER_PROMPT.format(context=context, question=question))
    ids = ", ".join(r.node.node_id for r in results)
    return f"{response.text.strip()}\n\n근거: {ids}"


if __name__ == "__main__":
    # 기본 전송은 stdio. 여기서 stdout에 아무것도 쓰지 않는다.
    mcp.run()
