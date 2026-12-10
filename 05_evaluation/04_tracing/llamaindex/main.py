"""
[주제] 추적(Tracing, Arize Phoenix + OpenInference) — LlamaIndex

학습 목표
- OpenTelemetry의 trace(요청 한 번의 전체 기록)와 span(그 안의 단계 하나)이 무엇인지 본다.
- 기본 RAG 한 번의 query()가 검색·임베딩·응답 합성·LLM 호출 span으로 쪼개져 기록되는 모습을
  Phoenix UI에서 본다.
- 계측기(자동 span)와 직접 만든 span("rag_session")이 한 트리로 이어지는 원리(현재 context)를 본다.

핵심 개념
- TracerProvider: span을 만들고 내보내는(export) 공장. `phoenix.otel.register()`가 OTLP 내보내기를
  붙인 provider를 만들어 준다. batch=False면 span이 끝날 때마다 바로 보낸다(학습용으로 즉시 보이게).
- LlamaIndexInstrumentor(OpenInference): LlamaIndex 내부의 instrumentation dispatcher에 span 핸들러를
  등록한다. LlamaIndex는 `@dispatcher.span`이 붙은 메서드(query, retrieve, synthesize, chat ...)마다
  span을 열기 때문에, 계측기는 그 이벤트를 OTel span으로 옮겨 적기만 하면 된다.
  LangChain 쪽은 콜백(BaseCallbackHandler)으로 Runnable 실행을 가로채는 방식이라 span 단위가 다르다.
- span 이름: 계측기 소스(_handler.new_span)는 dispatcher id의 앞부분 `{실제 클래스}.{메서드}`를 이름으로 쓴다.
  그래서 "BaseRetriever.retrieve"가 아니라 "VectorIndexRetriever.retrieve"처럼 실제 클래스 이름이 보인다.

Phoenix에서 예상되는 span 트리(실행 미검증, 설치본 소스에서 읽은 것. 순서·중첩은 실제와 다를 수 있음)
  rag_session                                   ← 직접 만든 span (question_count=2)
  └ RetrieverQueryEngine.query                  (CHAIN, 질문 1개당 하나)
    └ RetrieverQueryEngine._query
      ├ VectorIndexRetriever.retrieve           (RETRIEVER: 검색된 청크 3개와 점수)
      │ └ VectorIndexRetriever._retrieve
      │   └ OllamaEmbedding.get_query_embedding (EMBEDDING: 질문 임베딩)
      └ CompactAndRefine.synthesize             (CHAIN: 응답 합성)
        └ CompactAndRefine.get_response
          └ ... Ollama.predict → Ollama.chat    (LLM: 입력 프롬프트, 토큰 수, 지연 시간)
  인덱스를 만들 때의 OllamaEmbedding.get_text_embedding_batch span은 rag_session 밖이라 별도 trace로 남는다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
사전 준비: docker compose -f 05_evaluation/04_tracing/shared/docker-compose.yml up -d
실행: PYTHONIOENCODING=utf-8 uv run python 05_evaluation/04_tracing/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from phoenix.otel import register

# 01 주제의 shared(청크 규칙·말뭉치)를 파일 위치 기준으로 가져온다.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "01_retrieval_metrics" / "shared")
)
from eval_common import MAIN_CORPUS, split_into_chunks  # noqa: E402

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PHOENIX_ENDPOINT = os.getenv("PHOENIX_ENDPOINT", "http://localhost:6006/v1/traces")

PROJECT_NAME = "05_tracing_llamaindex"
TOP_K = 3
QUESTIONS = [
    "로그인에 몇 번 연속 실패하면 계정이 잠기나요?",
    "재택근무는 일주일에 몇 번까지 할 수 있나요?",
]

# 두 구현이 글자 단위로 같은 문구. LangChain의 {context}·{question}을
# LlamaIndex QueryEngine이 채우는 변수 이름 {context_str}·{query_str}로만 바꿨다.
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context_str}\n\n질문: {query_str}"
)


def build_nodes() -> list[TextNode]:
    """eval_common의 청크 dict → TextNode. 문맥 문자열이 "[{id}] {text}"가 되도록 템플릿을 맞춘다."""
    nodes = []
    for path in MAIN_CORPUS:
        for c in split_into_chunks(path):
            nodes.append(
                TextNode(
                    id_=c["id"],
                    text=c["text"],
                    metadata={"id": c["id"], "source": c["source"], "section": c["section"]},
                    # 임베딩은 본문만(기본값은 metadata를 본문 앞에 붙여 임베딩한다).
                    excluded_embed_metadata_keys=["id", "source", "section"],
                    # LLM 문맥에는 id만 "[id] 본문" 형태로 남긴다.
                    excluded_llm_metadata_keys=["source", "section"],
                    metadata_template="[{value}]",
                    text_template="{metadata_str} {content}",
                )
            )
    return nodes


def main() -> None:
    # ------------------------------------------------------------ 1) 추적 설정
    # register()는 OTLP(HTTP) 내보내기를 붙인 TracerProvider를 만들고 전역 provider로도 등록한다.
    # 계측은 RAG 객체를 만들기 전에 켜야 인덱스 구축 단계(임베딩)부터 기록된다.
    tracer_provider = register(
        project_name=PROJECT_NAME,  # Phoenix UI의 프로젝트 이름. 두 구현을 프로젝트로 나눠 비교한다.
        endpoint=PHOENIX_ENDPOINT,
        batch=False,  # span이 끝나는 즉시 전송(SimpleSpanProcessor). 운영에서는 True(BatchSpanProcessor).
    )
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    print(f"[1] Phoenix 추적 켬: project={PROJECT_NAME}, endpoint={PHOENIX_ENDPOINT}")

    # ------------------------------------------------------------ 2) 기본 RAG 구성
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,  # qwen3의 <think> 추론 출력 끔
        request_timeout=120.0,
    )
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    nodes = build_nodes()
    index = VectorStoreIndex(nodes)  # 메모리 SimpleVectorStore, 코사인 유사도
    query_engine = index.as_query_engine(
        similarity_top_k=TOP_K,
        text_qa_template=PromptTemplate(ANSWER_PROMPT),
    )
    print(f"[2] 청크 {len(nodes)}개로 인덱스 구성 (top_k={TOP_K})")

    # ------------------------------------------------------------ 3) 사용자 지정 span 안에서 질의
    # 계측기 span은 부모가 없으면 "현재 context"의 span을 부모로 삼는다(separate_trace_from_runtime_context
    # 기본값 False). 그래서 아래 with 블록 안의 두 query()는 rag_session 아래 한 trace로 묶인다.
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("rag_session") as span:
        span.set_attribute("question_count", 2)
        for q in QUESTIONS:
            response = query_engine.query(q)
            ids = [sn.node.id_ for sn in response.source_nodes]
            print(f"\nQ: {q}\nA: {str(response).strip()}\n근거: {ids}")

    # ------------------------------------------------------------ 4) 전송 마무리
    # 프로세스가 끝나기 전에 남은 span을 모두 내보낸다(batch=True일 때 특히 필요).
    tracer_provider.force_flush()
    print(f"\nhttp://localhost:6006 에서 프로젝트 {PROJECT_NAME} 확인")


if __name__ == "__main__":
    main()
