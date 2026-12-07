"""
[주제] 부모·자식 청킹(Auto-merging) — LlamaIndex

학습 목표
- 작은 청크(자식)는 질문과 의미가 또렷하게 겹쳐 검색이 정확하고, 큰 청크(부모)는 LLM에
  줄 문맥이 풍부하다. 이 트레이드오프를 "작게 검색, 크게 반환"으로 푼다.
- LlamaIndex Auto-merging은 LangChain ParentDocumentRetriever와 다르다.
  - LangChain: 자식이 하나만 걸려도 항상 그 부모 문서를 돌려준다.
  - LlamaIndex: 같은 부모의 자식이 "충분히 많이"(비율 > simple_ratio_thresh) 걸렸을 때만
    자식들을 부모 하나로 합친다. 조건을 못 넘으면 자식 청크가 그대로 남는다.

핵심 개념
- HierarchicalNodeParser: 문서를 여러 크기로 겹겹이 나눈다(여기선 800 → 200).
  큰 노드는 작은 노드의 부모가 되고, 노드끼리 PARENT/CHILD 관계로 연결된다.
- Leaf node(잎 노드): 가장 작은 단계의 노드. 벡터 인덱스에는 잎 노드만 넣는다.
- Docstore: 노드를 id로 꺼내 보는 저장소. 부모 노드는 임베딩하지 않고 여기에만 둔다.
  AutoMergingRetriever가 합칠 때 부모를 docstore에서 꺼내 오기 때문이다.
- AutoMergingRetriever: 잎 노드를 검색한 뒤, 부모별로 "검색된 자식 수 / 전체 자식 수"를 계산해
  simple_ratio_thresh를 넘으면 부모로 바꿔치기한다.

실행: PYTHONIOENCODING=utf-8 uv run python 02_chunking/03_parent_child/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import HierarchicalNodeParser, SentenceSplitter, get_leaf_nodes
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/chunking/it_security_handbook.md")
PARENT_SIZE = 800  # 글자 수
CHILD_SIZE = 200  # 글자 수
CHILD_TOP_K = 3  # a. 자식만 검색할 때
BASE_TOP_K = 6  # b. AutoMergingRetriever 안쪽 검색기
MERGE_RATIO = 0.5  # 부모 자식 중 이 비율을 "넘게" 걸리면 부모로 합친다

QUESTIONS = [
    "관리자 계정 비밀번호 규칙은?",
    "보안 키를 잃어버리면 어떻게 해야 해?",
    "기밀 파일을 외부에 보내는 방법은?",
]
ANSWER_PROMPT = "다음 문서만 보고 한국어로 짧게 답하라.\n\n{context}\n\n질문: {question}"


def preview(text: str, n: int) -> str:
    return text[:n].replace("\n", "⏎")


def build_parser() -> HierarchicalNodeParser:
    """부모 800자, 자식 200자로 나누는 계층 파서.

    from_defaults(chunk_sizes=[800, 200])만 쓰면 SentenceSplitter가 "토큰" 기준으로 자른다.
    LangChain 구현(RecursiveCharacterTextSplitter, 글자 기준)과 크기를 맞추려고
    tokenizer=list(문자열 → 글자 목록, 즉 1글자 = 1토큰)를 준 SentenceSplitter를 직접 넘긴다.
    node_parser_ids를 주면 chunk_sizes는 함께 줄 수 없다(라이브러리가 ValueError를 낸다).
    """
    def splitter(size: int) -> SentenceSplitter:
        return SentenceSplitter(chunk_size=size, chunk_overlap=0, tokenizer=list)

    return HierarchicalNodeParser.from_defaults(
        node_parser_ids=["parent_800", "child_200"],  # 앞이 위 단계(부모)
        node_parser_map={"parent_800": splitter(PARENT_SIZE), "child_200": splitter(CHILD_SIZE)},
    )


def print_nodes(title: str, results: list[NodeWithScore]) -> None:
    print(f"  {title}")
    for r in results:
        # 합쳐진 부모 노드인지 자식 노드인지 구분해 보여 준다(자식이 있으면 부모).
        kind = "부모" if r.node.child_nodes else "자식"
        print(f"    [{kind}] score={r.score:.4f} {len(r.node.get_content()):>4}자 | {preview(r.node.get_content(), 80)}")


def main() -> None:
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    # thinking=False: qwen3의 추론(<think>) 출력을 끈다. temperature=0으로 답을 고정한다.
    Settings.llm = Ollama(
        model=LLM_MODEL, base_url=OLLAMA_BASE_URL, request_timeout=120.0, temperature=0, thinking=False
    )

    # metadata가 비어 있어야 SentenceSplitter가 청크 크기에서 metadata 길이를 빼지 않는다.
    doc = Document(text=DATA_PATH.read_text(encoding="utf-8"))

    # ── 1. [분할] ───────────────────────────────────────────────
    print("=== 1. [분할] HierarchicalNodeParser ===")
    all_nodes = build_parser().get_nodes_from_documents([doc])  # 부모 + 자식 전부
    leaf_nodes = get_leaf_nodes(all_nodes)  # 자식(잎)만
    leaf_ids = {n.node_id for n in leaf_nodes}
    parent_nodes = [n for n in all_nodes if n.node_id not in leaf_ids]
    print(f"부모 {len(parent_nodes)}개, 자식 {len(leaf_nodes)}개")

    for i, p in enumerate(parent_nodes, start=1):
        print(f"  부모 #{i} id={p.node_id[:8]} {len(p.get_content()):>4}자 자식 {len(p.child_nodes or [])}개 | {preview(p.get_content(), 60)}")

    parent_no = {p.node_id: i for i, p in enumerate(parent_nodes, start=1)}
    print("자식 → 부모 연결 (앞 5개)")
    for i, c in enumerate(leaf_nodes[:5], start=1):
        # parent_node: PARENT 관계에 저장된 부모 id. AutoMerging은 이 연결을 따라 올라간다.
        pid = c.parent_node.node_id
        print(f"  자식 #{i} id={c.node_id[:8]} {len(c.get_content()):>3}자 → 부모 #{parent_no[pid]} (id={pid[:8]}) | {preview(c.get_content(), 60)}")

    # ── 인덱스 구성 ─────────────────────────────────────────────
    # 부모·자식 모두 docstore에 넣고(합칠 때 부모를 꺼내야 하므로), 임베딩은 자식만 한다.
    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(all_nodes)
    index = VectorStoreIndex(leaf_nodes, storage_context=storage_context)

    child_retriever = index.as_retriever(similarity_top_k=CHILD_TOP_K)
    auto_merging = AutoMergingRetriever(
        index.as_retriever(similarity_top_k=BASE_TOP_K),
        storage_context,
        simple_ratio_thresh=MERGE_RATIO,
        verbose=True,  # 합쳐질 때 "Merging N nodes into parent node ..."를 출력한다
    )

    for q in QUESTIONS:
        print(f"\n=== 질문: {q} ===")
        # ── 2. [비교 검색] ──────────────────────────────────────
        print_nodes(f"a. 자식만 검색 (top_k={CHILD_TOP_K})", child_retriever.retrieve(q))
        merged = auto_merging.retrieve(q)
        print_nodes(f"b. AutoMerging (base top_k={BASE_TOP_K}, ratio>{MERGE_RATIO})", merged)

        # ── 3. [답변] b의 결과만 컨텍스트로 쓴다 ───────────────────
        context = "\n\n".join(r.node.get_content() for r in merged)
        answer = Settings.llm.complete(ANSWER_PROMPT.format(context=context, question=q))
        print(f"  답변: {str(answer).strip()}")


if __name__ == "__main__":
    main()
