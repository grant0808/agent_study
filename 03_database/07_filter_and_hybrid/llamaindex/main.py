"""
[주제] 필터 시점과 하이브리드 검색 — LlamaIndex

학습 목표
- 사전 필터(DB가 조건을 먼저 적용한 뒤 top_k)와 사후 필터(top_k를 받은 뒤 파이썬에서 거름)의
  결과 개수 차이를 숫자로 본다. 사후 필터는 k개보다 적게, 심하면 0개가 남는다.
- sparse(BM25 키워드) + dense(임베딩) 하이브리드가 숫자·약어 질문에서 dense 단독보다 나은 경우를 본다.

핵심 개념
- dense 벡터: bge-m3 임베딩(1024차원). 뜻이 비슷하면 가깝다. 숫자·고유명사에는 약하다.
- sparse 벡터: 단어(토큰) 번호 → 가중치만 저장하는 희소 벡터. BM25는 "질문 단어가 문장에 그대로 있는가"를 본다.
- Qdrant named vectors: point 하나에 dense("text-dense")와 sparse("text-sparse-new") 두 벡터를 이름 붙여 저장한다.
- VectorStoreQueryMode: LlamaIndex 검색기가 벡터 저장소에 요청하는 모드. DEFAULT(dense), SPARSE, HYBRID.
- relative_score_fusion: LlamaIndex의 QdrantVectorStore 기본 융합 함수. dense·sparse 결과 점수를
  각각 min-max 정규화한 뒤 alpha(기본 0.5)로 가중합한다. 융합은 Qdrant 서버가 아니라 파이썬에서 한다.

실행 미검증: 사용자 결정으로 이 파일은 실행하지 않았다(py_compile·import만 확인).
첫 실행 때 fastembed가 Qdrant/bm25 모델을 내려받는다.

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/07_filter_and_hybrid/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
LOCAL_PATH = Path("storage/03_database__07_filter_and_hybrid__llamaindex")
COLLECTION = "handbook_hybrid"
SPARSE_MODEL = "Qdrant/bm25"
TOP_K = 3

Q1 = "계정이 잠기면 어떻게 풀어?"
Q2 = "SMS 인증을 못 쓰는 이유"
FILTER_SECTION = "보안 사고 신고"  # Q1의 답이 없는 절을 일부러 고른다

# 하이브리드 비교 질문 → 1위 문장에 들어 있어야 하는 판정 키워드
# MDM 기대 문장(s018)의 실제 표기는 "모바일 기기 관리(MDM) 앱을 설치"라 키워드를 "(MDM) 앱을 설치"로 잡는다.
HYBRID_QUESTIONS = {
    "내선 9119": "내선 9119",
    "MDM": "(MDM) 앱을 설치",
    Q2: "심 스와핑",
    "계정 공유해도 돼?": "다른 사람과 함께 쓰는 것",
}
MODES = {
    "dense": VectorStoreQueryMode.DEFAULT,
    "sparse": VectorStoreQueryMode.SPARSE,
    "hybrid": VectorStoreQueryMode.HYBRID,
}
# 모드마다 점수의 뜻이 다르다. 셋 다 "클수록 가깝다"인 유사도 계열이다(거리 아님).
SCORE_LABEL = {
    "dense": "코사인 유사도",
    "sparse": "BM25 점수",
    "hybrid": "융합 점수(0~1)",
}


def load_nodes() -> list[TextNode]:
    """jsonl 한 줄 = TextNode 하나 = Qdrant point 하나."""
    nodes = []
    for line in DATA_PATH.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        nodes.append(
            TextNode(
                # Qdrant point id는 UUID나 양의 정수만 받으므로 "s001"에서 항상 같은 UUID를 만든다.
                id_=str(uuid.uuid5(uuid.NAMESPACE_URL, rec["id"])),
                text=rec["text"],
                metadata={"id": rec["id"], "section": rec["section"], "section_no": rec["section_no"]},
                # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다. LangChain과 같은 조건이 되도록 뺀다.
                # sparse(BM25) 인코딩도 같은 get_content(EMBED) 결과를 쓰므로 여기서 함께 빠진다.
                excluded_embed_metadata_keys=["id", "section", "section_no"],
                excluded_llm_metadata_keys=["id", "section", "section_no"],
            )
        )
    return nodes


def show(title: str, results, label: str) -> None:
    print(f"\n{title}  → {len(results)}개")
    for r in results:
        m = r.node.metadata
        print(f"  {label}={r.score:.4f}  id={m['id']}  [{m['section']}]  {r.node.get_content()[:50]}")


def main() -> None:
    # 검색만 하므로 LLM은 쓰지 않는다(None이 아니면 기본값 OpenAI를 찾는다).
    Settings.llm = None
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    client = QdrantClient(path=str(LOCAL_PATH))  # 로컬 모드: 설치 없이 파일에 저장
    # 다시 실행해도 결과가 같도록 지운다. QdrantVectorStore 생성자보다 먼저 지워야 한다:
    # 생성자가 기존 컬렉션의 sparse 벡터 이름을 보고 옛 SPLADE 인코더로 바꿀지 판단하기 때문이다.
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    # enable_hybrid=True면 첫 add 때 컬렉션을 dense(코사인) + sparse 두 named vector로 만든다.
    # fastembed_sparse_model="Qdrant/bm25"는 IDF 모델 목록에 있어서 sparse 설정에 modifier=IDF가 붙는다.
    # 즉 BM25의 IDF(드문 단어일수록 큰 가중치)는 Qdrant가 컬렉션 통계로 계산한다.
    vector_store = QdrantVectorStore(
        collection_name=COLLECTION,
        client=client,
        enable_hybrid=True,
        fastembed_sparse_model=SPARSE_MODEL,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    # Node마다 dense 임베딩(Ollama)과 sparse 벡터(fastembed BM25)를 함께 만들어 upsert한다.
    index = VectorStoreIndex(load_nodes(), storage_context=storage_context)
    print(f"[준비] 컬렉션 '{COLLECTION}': point {client.count(COLLECTION).count}개")
    print(f"       named vectors: dense='{vector_store.dense_vector_name}', sparse='{vector_store.sparse_vector_name}'")

    # ---------------------------------------------------------------
    # [1단계] 사전 필터 vs 사후 필터
    # ---------------------------------------------------------------
    # (a) 사전 필터: MetadataFilters → QdrantVectorStore가 Qdrant Filter로 번역해 검색 요청에 싣는다.
    #     DB가 조건에 맞는 point 안에서 top_k를 고르므로 해당 절에 문장이 3개 이상이면 항상 3개가 나온다.
    #     (질문과 관련은 없어도 "그 절에서 가장 가까운 3개"다.)
    pre_filters = MetadataFilters(filters=[MetadataFilter(key="section", value=FILTER_SECTION)])
    pre = index.as_retriever(similarity_top_k=TOP_K, filters=pre_filters).retrieve(Q1)
    show(f'[1-a] 사전 필터: Q1 "{Q1}" + section == "{FILTER_SECTION}"', pre, SCORE_LABEL["dense"])

    # (b) 사후 필터: 필터 없이 top_k=3을 먼저 받고 파이썬에서 같은 조건으로 거른다.
    #     top 3 안에 그 절 문장이 없으면 0개가 된다. LlamaIndex에는 "사후 필터" 기능이 따로 없어 직접 거른다.
    raw = index.as_retriever(similarity_top_k=TOP_K).retrieve(Q1)
    show(f'[1-b] 필터 없이 top_k={TOP_K}', raw, SCORE_LABEL["dense"])
    post = [r for r in raw if r.node.metadata["section"] == FILTER_SECTION]
    show(f'[1-b] 사후 필터: 위 결과에서 section == "{FILTER_SECTION}"만 남김', post, SCORE_LABEL["dense"])
    print(f"\n[1] 결과 개수 비교: 사전 필터 {len(pre)}개 vs 사후 필터 {len(post)}개 (요청 top_k={TOP_K})")

    # ---------------------------------------------------------------
    # [2단계] dense vs sparse vs hybrid
    # ---------------------------------------------------------------
    # 같은 index에서 vector_store_query_mode만 바꾼다.
    #   DEFAULT: dense 벡터만 검색
    #   SPARSE : sparse(BM25) 벡터만 검색
    #   HYBRID : dense top_k와 sparse top_k를 각각 받아 relative_score_fusion으로 합친 뒤 top_k
    # (LangChain QdrantVectorStore HYBRID는 Qdrant 서버의 RRF 융합을 쓴다. 융합 방식이 다르다.)
    retrievers = {
        name: index.as_retriever(similarity_top_k=TOP_K, vector_store_query_mode=mode)
        for name, mode in MODES.items()
    }
    top1: dict[tuple[str, str], str] = {}  # (질문, 모드) → 1위 문장
    for q in HYBRID_QUESTIONS:
        print(f'\n[2] 질문: "{q}"')
        for name, retriever in retrievers.items():
            results = retriever.retrieve(q)
            if not results:  # sparse는 질문 단어가 하나도 안 겹치면 결과가 없을 수 있다
                top1[(q, name)] = ""
                print(f"  {name:<6} (결과 없음)")
                continue
            r = results[0]
            top1[(q, name)] = r.node.get_content()
            print(
                f"  {name:<6} 1위 {SCORE_LABEL[name]}={r.score:.4f}  id={r.node.metadata['id']}  "
                f"{r.node.get_content()[:50]}"
            )

    # ---------------------------------------------------------------
    # [3단계] 요약: 1위가 기대 문장인가 (문장 안 키워드 포함 여부로 판정)
    # ---------------------------------------------------------------
    print("\n[3] 1위가 기대 문장인가 (O/X)")
    print(f"  {'질문':<20} {'기대 키워드':<16} " + " ".join(f"{n:<6}" for n in MODES))
    for q, keyword in HYBRID_QUESTIONS.items():
        marks = " ".join(f"{('O' if keyword in top1[(q, n)] else 'X'):<6}" for n in MODES)
        print(f"  {q:<20} {keyword:<16} {marks}")

    client.close()


if __name__ == "__main__":
    main()
