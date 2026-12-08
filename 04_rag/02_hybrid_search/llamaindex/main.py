"""
[주제] 하이브리드 검색 (BM25 + 벡터, RRF 결합) — LlamaIndex

학습 목표
- 키워드 검색(BM25)과 의미 검색(벡터)이 잘 찾는 질문이 다르다는 것을 본다.
  약어("MDM")·숫자("9119")는 BM25가, 말바꿈("휴대폰을 분실" ↔ "원격으로 지울")은 벡터가 유리하다.
- 두 결과를 RRF(Reciprocal Rank Fusion)로 합치는 원리를 본다.
  RRF는 점수 크기(BM25 점수 vs 코사인 유사도, 단위가 다르다) 대신 "몇 위였나"만 써서 합친다.
  문서 d의 점수 = Σ_검색기 1 / (k + rank_d),  k=60

핵심 개념
- Node(TextNode): LlamaIndex의 청크 단위. 본문 + metadata + id
- BaseRetriever: `_retrieve(QueryBundle) -> list[NodeWithScore]` 하나만 구현하면 검색기가 된다.
- QueryFusionRetriever: 여러 검색기 결과를 합치는 검색기. mode="reciprocal_rerank"가 RRF.
  num_queries=1이면 질의를 LLM으로 늘리지 않으므로 LLM 호출이 없다.
- LlamaIndex 기본 BM25 검색기(llama-index-retrievers-bm25)는 Windows에서 pystemmer 빌드가
  실패해 설치하지 않았다. 그래서 rank_bm25의 BM25Okapi로 BM25 검색기를 직접 만든다.
  (LangChain은 BM25Retriever를 기본 제공한다. 이 차이가 학습 포인트.)

한계
- TOKENIZE는 한국어 형태소 분석을 하지 않는다. "인증을"과 "인증은"이 서로 다른 토큰이 되어
  BM25가 조사만 다른 같은 단어를 못 맞춘다. 실제 서비스라면 형태소 분석기(Kiwi 등)를 쓴다.

실행 미검증(사용자 결정으로 실행하지 않음): py_compile·import 확인까지만 했다.
실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/02_hybrid_search/llamaindex/main.py
대응 구현: ../langchain/main.py
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from rank_bm25 import BM25Okapi

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

MAIN_CORPUS = [
    Path("data/chunking/it_security_handbook.md"),
    Path("data/parsing/remote_work_policy.txt"),
    Path("data/parsing/onboarding_guide.md"),
]

QUESTIONS = [
    "MDM이 뭐야?",
    "내선 9119는 언제 걸어?",
    "휴대폰을 분실했을 때 회사 데이터는 어떻게 되나요?",
    "SMS 인증을 써도 되나요?",
]
# 키워드가 본문에 든 청크를 "기대 청크(정답 근거)"로 본다.
EXPECT = ["MDM", "9119", "원격으로 지울", "심 스와핑"]

CANDIDATE_K = 5  # 각 검색기가 내는 후보 수
FINAL_K = 3  # RRF로 합친 뒤 최종으로 쓰는 수

ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"


def TOKENIZE(text: str) -> list[str]:
    """BM25용 토큰화(LangChain 구현과 같은 함수).

    영문·숫자 덩어리와 한글 덩어리를 토큰으로 자른다. 형태소 분석이 없어
    "인증을"과 "인증은"은 다른 토큰이다(조사가 붙은 채로 남는다).
    """
    return re.findall(r"[0-9A-Za-z]+|[가-힣]+", text.lower())


# ---------------------------------------------------------------------------
# 1) 청크: 두 구현이 글자 단위로 같은 청크를 만들도록 직접 분할한다.
# ---------------------------------------------------------------------------
def load_chunks() -> list[TextNode]:
    nodes: list[TextNode] = []
    for path in MAIN_CORPUS:
        section = ""
        seq = 0
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            para = para.strip()
            if not para:
                continue
            lines = para.split("\n")
            if lines[0].startswith("#"):
                section = lines[0].lstrip("#").strip()
                para = "\n".join(lines[1:]).strip()
                if not para:
                    continue
            if len(para) < 20:
                continue
            chunk_id = f"{path.stem}-{seq:02d}"
            seq += 1
            metadata = {"id": chunk_id, "source": path.name, "section": section}
            nodes.append(
                TextNode(
                    id_=chunk_id,
                    text=para,
                    metadata=metadata,
                    # LlamaIndex는 기본으로 metadata를 본문 앞에 붙여 임베딩한다.
                    # LangChain과 같은 조건(본문만 임베딩)이 되도록 모든 키를 뺀다.
                    excluded_embed_metadata_keys=list(metadata),
                    excluded_llm_metadata_keys=list(metadata),
                )
            )
    return nodes


# ---------------------------------------------------------------------------
# 2) BM25 검색기: LlamaIndex 기본 BM25가 설치돼 있지 않아 직접 구현한다.
# ---------------------------------------------------------------------------
class RankBM25Retriever(BaseRetriever):
    """rank_bm25.BM25Okapi로 만든 BM25 검색기.

    BaseRetriever를 상속하면 `.retrieve()`, QueryFusionRetriever 연결 등
    LlamaIndex 검색기 기능을 그대로 쓸 수 있다. `_retrieve`만 구현하면 된다.
    """

    def __init__(self, nodes: list[TextNode], similarity_top_k: int) -> None:
        self._nodes = nodes
        self._top_k = similarity_top_k
        # 색인 시점에 모든 청크를 토큰화해 단어 빈도·IDF를 계산해 둔다.
        self._bm25 = BM25Okapi([TOKENIZE(n.text) for n in nodes])
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        scores = self._bm25.get_scores(TOKENIZE(query_bundle.query_str))
        # LangChain BM25Retriever와 같은 get_top_n(np.argsort 역순)을 써서 동점 순서까지 맞춘다.
        # 점수 0인 청크도 걸러내지 않고 상위 k개를 낸다.
        ranked = self._bm25.get_top_n(TOKENIZE(query_bundle.query_str), list(range(len(self._nodes))), n=self._top_k)
        return [NodeWithScore(node=self._nodes[i], score=float(scores[i])) for i in ranked]


def print_results(title: str, score_kind: str, results: list[NodeWithScore]) -> None:
    print(f"  [{title}]")
    for rank, r in enumerate(results, 1):
        preview = r.node.get_content().replace("\n", " ")[:60]
        print(f"    {rank}. {r.node.node_id:<26} {score_kind}={r.score:.4f}  {preview}")


def expected_rank(results: list[NodeWithScore], expected_ids: set[str]) -> str:
    """기대 청크가 결과 몇 위에 처음 나오는지. 없으면 '-'."""
    for rank, r in enumerate(results, 1):
        if r.node.node_id in expected_ids:
            return f"{rank}위"
    return "-"


def main() -> None:
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,
        request_timeout=120.0,
    )
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 1) 청크
    nodes = load_chunks()
    print(f"=== 1) 청크: {len(nodes)}개 ===")
    for n in nodes:
        print(f"  {n.node_id:<26} section={n.metadata['section']!r}  {n.text.replace(chr(10), ' ')[:60]}")

    # 2) BM25 검색기 (키워드 일치 기반, 임베딩 없음)
    bm25 = RankBM25Retriever(nodes, similarity_top_k=CANDIDATE_K)

    # 3) 벡터 검색기 (bge-m3 임베딩, 기본 인메모리 저장소, 코사인 유사도)
    index = VectorStoreIndex(nodes)
    vector = index.as_retriever(similarity_top_k=CANDIDATE_K)

    # 4) RRF 결합 검색기
    # - mode="reciprocal_rerank": 각 검색기 결과를 순위로만 합친다(내부 k=60 고정).
    # - num_queries=1: 원 질문만 쓴다(질의 생성 LLM 호출 없음).
    # - use_async=False: 학습 코드라 순차 실행으로 흐름을 단순하게 둔다.
    hybrid = QueryFusionRetriever(
        [bm25, vector],
        mode="reciprocal_rerank",
        num_queries=1,
        similarity_top_k=FINAL_K,
        use_async=False,
    )

    # 5) 질문마다 세 검색 결과 비교
    print("\n=== 2~4) 질문별 검색 결과 ===")
    table = []
    hybrid_results: dict[str, list[NodeWithScore]] = {}
    for question, keyword in zip(QUESTIONS, EXPECT):
        expected_ids = {n.node_id for n in nodes if keyword in n.text}
        print(f"\nQ: {question}  (기대 키워드 {keyword!r} → 기대 청크 {sorted(expected_ids)})")
        print(f"  BM25 토큰: {TOKENIZE(question)}")
        bm25_res = bm25.retrieve(question)
        vec_res = vector.retrieve(question)
        hyb_res = hybrid.retrieve(question)
        hybrid_results[question] = hyb_res
        print_results("BM25", "bm25", bm25_res)
        print_results("벡터", "cosine", vec_res)
        print_results("하이브리드(RRF)", "rrf", hyb_res)
        table.append((question, keyword, expected_ids, bm25_res, vec_res, hyb_res))

    print("\n=== 5) 비교 표: top 3 id (*=기대 청크), 괄호는 기대 청크 순위(BM25·벡터는 후보 5개 안) ===")
    for question, keyword, expected_ids, bm25_res, vec_res, hyb_res in table:
        print(f"\nQ: {question}  [기대 {keyword!r}]")
        for name, res in (("BM25", bm25_res), ("벡터", vec_res), ("하이브리드", hyb_res)):
            ids = ", ".join(r.node.node_id + ("*" if r.node.node_id in expected_ids else "") for r in res[:FINAL_K])
            print(f"  {name:<6} ({expected_rank(res, expected_ids):>3}) {ids}")

    # 6) 하이브리드 결과로 답변
    # 명세의 context 형식("[id] 본문")을 맞추려고 query engine 대신 프롬프트를 직접 만든다.
    print("\n=== 6) 하이브리드 결과로 답변 ===")
    for question in QUESTIONS:
        results = hybrid_results[question]
        context = "\n\n".join(f"[{r.node.node_id}] {r.node.get_content()}" for r in results)
        answer = Settings.llm.complete(ANSWER_PROMPT.format(context=context, question=question))
        print(f"\nQ: {question}")
        print(f"A: {str(answer).strip()}")
        print(f"근거 청크: {[r.node.node_id for r in results]}")


if __name__ == "__main__":
    main()
