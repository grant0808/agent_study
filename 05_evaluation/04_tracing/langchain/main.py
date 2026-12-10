"""
[주제] 추적(Tracing): Phoenix + OpenInference — LangChain

학습 목표
- OpenTelemetry의 trace(요청 한 번의 전체 기록)와 span(그 안의 단계 하나)이 무엇인지 본다.
- RAG 체인 한 번의 호출이 검색(RETRIEVER) → 프롬프트(CHAIN) → LLM(LLM) span으로 쪼개져 기록되는 것을 Phoenix UI에서 본다.
- 계측기가 자동으로 만드는 span 위에 사용자 지정 span("rag_session")을 직접 얹어 두 질문을 한 trace로 묶는다.

핵심 개념
- TracerProvider: span을 만들어 내보내는(export) 공장. phoenix.otel.register()가 Phoenix로 보내도록 설정해 준다.
- Instrumentor: 라이브러리 내부에 훅을 걸어 span을 자동으로 만드는 계측기. LangChainInstrumentor는
  LangChain의 콜백(run 시작·끝)을 받아 run 하나를 span 하나로 바꾼다. span 이름 = run 이름(Runnable.get_name()).
- span kind(OpenInference): run_type이 retriever면 RETRIEVER, llm이면 LLM, 그 밖(parser, lambda 등)은 CHAIN.
- 루트 run의 부모 span은 "현재 OTel 컨텍스트"에서 찾으므로, with tracer.start_as_current_span(...) 안에서
  체인을 부르면 체인 span이 그 사용자 span 아래에 붙는다.

사전 준비: docker compose -f 05_evaluation/04_tracing/shared/docker-compose.yml up -d
실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/04_tracing/langchain/main.py  (실행 미검증)
대응 구현: ../llamaindex/main.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from openinference.instrumentation.langchain import LangChainInstrumentor
from phoenix.otel import register

# 01 주제의 shared(청크 규칙·말뭉치)를 파일 위치 기준으로 불러온다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_retrieval_metrics" / "shared"))
from eval_common import MAIN_CORPUS, split_into_chunks  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PHOENIX_ENDPOINT = os.getenv("PHOENIX_ENDPOINT", "http://localhost:6006/v1/traces")

LIBRARY = "langchain"
PROJECT_NAME = f"05_tracing_{LIBRARY}"
TOP_K = 3

ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context}\n\n질문: {question}"
)

QUESTIONS = [
    "로그인에 몇 번 연속 실패하면 계정이 잠기나요?",
    "재택근무는 일주일에 몇 번까지 할 수 있나요?",
]


def format_context(docs: list[Document]) -> str:
    """검색된 청크를 "[id] 본문" 형식으로 빈 줄을 사이에 두고 잇는다.

    RunnableLambda로 감싸면 함수 이름(format_context)이 그대로 CHAIN span 이름이 된다.
    """
    return "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in docs)


def main() -> None:
    # 1) 추적 설정: Phoenix로 span을 보내는 TracerProvider를 만든다.
    #    batch=False(설치본 기본) → SimpleSpanProcessor: span이 끝날 때마다 바로 전송한다(학습용으로 즉시 보임).
    print("=== 1) 추적 설정 ===")
    tracer_provider = register(project_name=PROJECT_NAME, endpoint=PHOENIX_ENDPOINT, batch=False)
    # 2) 계측: 이 줄 이후 LangChain의 모든 Runnable 호출이 span으로 기록된다(코드 수정 없이).
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

    # 3) 기본 RAG: 01 shared의 청크 → 인메모리 벡터 저장소(코사인) → top 3 검색.
    print("\n=== 2) 기본 RAG 구성 ===")
    chunks = [c for path in MAIN_CORPUS for c in split_into_chunks(path)]
    docs = [
        Document(page_content=c["text"], metadata={"id": c["id"], "source": c["source"], "section": c["section"]})
        for c in chunks
    ]
    vector_store = InMemoryVectorStore(embedding=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL))
    vector_store.add_documents(docs, ids=[d.metadata["id"] for d in docs])
    print(f"청크 {len(docs)}개 저장 (임베딩: {EMBED_MODEL})")

    # as_retriever()를 쓰는 이유: run_type이 "retriever"여야 계측기가 RETRIEVER span으로 기록하고
    # 검색된 문서(retrieval.documents)를 span 속성에 남긴다. @chain 함수로 감싸면 CHAIN span이 되어 문서 목록이 안 보인다.
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    # run_name을 주면 루트 span 이름이 기본값 "RunnableSequence" 대신 "rag_chain"이 된다.
    rag_chain = (
        {"context": retriever | RunnableLambda(format_context), "question": RunnablePassthrough()}
        | PromptTemplate.from_template(ANSWER_PROMPT)
        | llm
        | StrOutputParser()
    ).with_config(run_name="rag_chain")

    # 4)~5) 사용자 지정 span: 두 질문을 한 trace(rag_session) 아래에 묶는다.
    #       start_as_current_span은 이 span을 "현재 컨텍스트"로 만들어, 그 안의 rag_chain span들이 자식으로 붙는다.
    print("\n=== 3) 질문 실행 (span: rag_session) ===")
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("rag_session") as span:
        span.set_attribute("question_count", 2)
        for q in QUESTIONS:
            answer = rag_chain.invoke(q)
            print(f"\n질문: {q}\n답변: {answer}")

    # 6) 프로그램이 끝나기 전에 남은 span을 모두 내보낸다(batch=True일 때 특히 필요, False여도 안전).
    tracer_provider.force_flush()
    print(f"\nhttp://localhost:6006 에서 프로젝트 {PROJECT_NAME} 확인")


if __name__ == "__main__":
    main()
