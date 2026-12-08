"""
[주제] 기본 벡터 RAG — LlamaIndex

학습 목표
- RAG 기본 흐름(적재 → 청크 → 임베딩 → 저장 → 검색 → 프롬프트 → 생성)을 한 파일에서 끝까지 본다.
- 검색된 문맥이 답변을 제한하는 모습을 본다(문서에 없는 질문 → "문서에서 찾을 수 없습니다").

핵심 개념
- TextNode: LlamaIndex의 청크 단위. 본문(text)과 metadata, 그리고 "LLM·임베딩에 metadata를
  어떻게 붙일지"를 정하는 템플릿을 함께 가진다.
- VectorStoreIndex: 노드를 임베딩해 벡터 저장소(기본: 메모리 SimpleVectorStore, 코사인 유사도)에 넣는다.
- QueryEngine: 검색(retriever) → 문맥 조립 → 프롬프트 → LLM 호출을 한 객체로 묶은 것.
  LangChain은 이 단계를 LCEL로 직접 잇고(retriever, prompt | llm | parser),
  LlamaIndex는 `index.as_query_engine(...)` 한 줄이 전부 맡는다. 대신 문맥 문자열은
  엔진 안의 ResponseSynthesizer가 만들므로, 형식을 바꾸려면 노드 템플릿을 건드려야 한다.

실행 미검증: 사용자 결정으로 실행하지 않고 py_compile과 import, 클래스·인자 확인만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/01_vector_rag/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]
TOP_K = 3

QUESTIONS = [
    "로그인에 몇 번 연속 실패하면 계정이 잠기나요?",
    "재택근무는 일주일에 몇 번까지 할 수 있나요?",
    "코드 저장소 계정은 발급까지 얼마나 걸리나요?",
    "회사 주차장은 몇 대까지 댈 수 있나요?",  # 문서에 없음 → "문서에서 찾을 수 없습니다" 기대
]

# 두 구현이 글자 단위로 같은 문구. LangChain의 {context}·{question}을
# LlamaIndex QueryEngine이 채우는 변수 이름 {context_str}·{query_str}로만 바꿨다.
ANSWER_PROMPT = (
    "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라."
    "\n\n문맥:\n{context_str}\n\n질문: {query_str}"
)


# ---------------------------------------------------------------- 1) 적재·청크
def split_paragraphs(path: Path) -> list[tuple[str, str]]:
    """명세의 청크 규칙으로 (section, 본문) 목록을 만든다. 라이브러리와 무관한 순수 파이썬.

    LangChain 구현과 글자 단위로 같은 청크를 만들기 위해 라이브러리 분할기를 쓰지 않는다.
    """
    chunks = []
    section = ""
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        first, _, rest = para.partition("\n")
        if first.startswith("#"):
            section = first.lstrip("#").strip()  # "## 1. 비밀번호 정책" → "1. 비밀번호 정책"
            para = rest.strip()
            if not para:  # 제목만 있는 문단은 청크가 아니다
                continue
        if len(para) < 20:
            continue
        chunks.append((section, para))
    return chunks


def build_nodes() -> list[TextNode]:
    """파일별 청크 → TextNode. id는 f"{stem}-{순번:02d}"."""
    nodes = []
    for path in MAIN_CORPUS:
        for i, (section, text) in enumerate(split_paragraphs(path)):
            chunk_id = f"{path.stem}-{i:02d}"
            nodes.append(
                TextNode(
                    id_=chunk_id,
                    text=text,
                    metadata={"id": chunk_id, "source": path.name, "section": section},
                    # 임베딩에는 본문만 넣는다. 기본값은 "key: value" 줄을 본문 앞에 붙여 임베딩하므로
                    # 빼지 않으면 같은 bge-m3라도 LangChain과 점수가 달라진다.
                    excluded_embed_metadata_keys=["id", "source", "section"],
                    # LLM 문맥에는 id만 남긴다(source·section은 뺌). 아래 두 템플릿과 합쳐
                    # QueryEngine이 만드는 청크 문자열이 명세 형식 "[{id}] {text}"가 된다.
                    excluded_llm_metadata_keys=["source", "section"],
                    metadata_template="[{value}]",  # 기본값 "{key}: {value}"
                    text_template="{metadata_str} {content}",  # 기본값 "{metadata_str}\n\n{content}"
                )
            )
    return nodes


def main() -> None:
    # LlamaIndex는 Settings에 전역 기본 모델을 둔다. 지정하지 않으면 OpenAI를 찾다가 키 오류가 난다.
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,  # qwen3의 <think> 추론 출력 끔
        request_timeout=120.0,
    )
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    print("=== 1) 청크 만들기 ===")
    nodes = build_nodes()
    print(f"청크 수: {len(nodes)}")
    for n in nodes[:3]:
        print(f"- [{n.id_}] section={n.metadata['section']!r} | {n.text[:60]!r}")
    # 템플릿이 의도대로 동작하는지 눈으로 확인: 임베딩 입력은 본문만, LLM 입력은 "[id] 본문"
    print(f"  임베딩 입력 앞부분: {nodes[0].get_content(MetadataMode.EMBED)[:40]!r}")
    print(f"  LLM 문맥 앞부분 : {nodes[0].get_content(MetadataMode.LLM)[:40]!r}")

    print("\n=== 2) 임베딩·저장 ===")
    # 노드를 그대로 넘긴다(from_documents가 아니므로 분할기가 다시 돌지 않는다).
    index = VectorStoreIndex(nodes, show_progress=False)
    print(f"VectorStoreIndex(기본 SimpleVectorStore, 메모리)에 {len(nodes)}개 저장")

    # 검색 + 문맥 조립 + 프롬프트 + LLM을 묶은 엔진. 기본 response_mode="compact"는
    # 청크 문자열들을 "\n\n"으로 이어 {context_str}에 넣는다(3개 청크는 한 번의 LLM 호출에 들어감).
    query_engine = index.as_query_engine(
        similarity_top_k=TOP_K,
        text_qa_template=PromptTemplate(ANSWER_PROMPT),
    )

    results = []
    for q in QUESTIONS:
        print(f"\n=== 3) 검색 + 4) 생성: {q} ===")
        # query() 한 번에 검색과 생성이 모두 일어난다. 검색 결과는 response.source_nodes에 남는다.
        response = query_engine.query(q)
        for sn in response.source_nodes:
            print(f"- [{sn.node.id_}] score={sn.score:.4f} (코사인 유사도) | {sn.node.text[:60]!r}")
        answer = str(response).strip()
        ids = [sn.node.id_ for sn in response.source_nodes]
        print(f"답변: {answer}")
        results.append((q, answer, ids))

    print("\n=== 5) 질문별 답변과 근거 id ===")
    for q, answer, ids in results:
        print(f"Q: {q}\nA: {answer}\n근거: {ids}\n")


if __name__ == "__main__":
    main()
