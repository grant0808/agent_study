"""
[주제] 임베디드 벡터 DB 3종(Chroma, FAISS, LanceDB) — LangChain

학습 목표
- 서버 없이 파일로 쓰는 벡터 DB 3종을 같은 데이터·같은 벡터로 LangChain에 붙인다.
- 저장 방식, 메타데이터 필터 방식, 다시 열기(persist/load) 방법이 DB마다 어떻게 다른지 본다.

핵심 개념
- VectorStore: LangChain이 벡터 DB를 감싸는 공통 인터페이스(add_texts, similarity_search ...).
- Document: page_content(문장) + metadata(dict)로 된 LangChain의 문서 단위.
- 저장 방식
  - Chroma : chroma.sqlite3(메타데이터·문장) + HNSW 인덱스 폴더(벡터). 쓰는 즉시 디스크에 반영.
  - FAISS  : index.faiss(벡터 인덱스만) + index.pkl(docstore = 문장·메타데이터, pickle). save_local을 불러야 저장됨.
  - LanceDB: Lance 컬럼 포맷 파일(*.lance 폴더). 벡터·문장·메타데이터가 한 테이블의 컬럼.

공정성: 37문장과 질문 3개의 임베딩을 Ollama로 한 번만 계산해 세 DB에 같은 벡터를 넣는다.
- FAISS는 `FAISS.from_embeddings`로 벡터를 직접 넣을 수 있다(기본 제공).
- Chroma·LanceDB의 LangChain 래퍼는 벡터를 직접 받는 공개 메서드가 없다(add_texts가 내부에서
  embed_documents를 부름). 그래서 미리 계산한 벡터를 돌려주는 PrecomputedEmbeddings를 직접 만들어 넘긴다.
- 검색도 모두 `*_by_vector` 메서드에 미리 계산한 질문 벡터를 넣는다.

점수: 세 DB 모두 기본 거리 함수가 L2(제곱 유클리드) 거리다. 작을수록 가깝다(유사도 아님).

실행: PYTHONIOENCODING=utf-8 uv run python 03_database/02_embedded_db/langchain/main.py
대응 구현: ../llamaindex/main.py
"""
import json
import os
import shutil
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS, LanceDB
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")  # 이 주제에서는 LLM을 쓰지 않는다
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_PATH = Path("data/vectordb/handbook_sentences.jsonl")
STORAGE = Path("storage/03_database__02_embedded_db__langchain")
QUESTIONS = ["계정이 잠기면 어떻게 풀어?", "SMS 인증을 못 쓰는 이유", "극비 자료는 외부로 보낼 수 있어?"]
TOP_K = 3
FILTER_SECTION = "비밀번호 정책"


class PrecomputedEmbeddings(Embeddings):
    """미리 계산한 벡터를 텍스트로 찾아 돌려주는 Embeddings.

    직접 구현: Chroma·LanceDB 래퍼가 벡터를 직접 받지 않아서, add_texts 안에서 불리는
    embed_documents가 Ollama를 다시 부르지 않고 같은 벡터를 돌려주게 한다.
    """

    def __init__(self, cache: dict[str, list[float]]):
        self.cache = cache

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.cache[t] for t in texts]  # 캐시에 없는 텍스트면 KeyError: 몰래 다시 임베딩하지 않기 위해

    def embed_query(self, text: str) -> list[float]:
        return self.cache[text]


def load_rows() -> list[dict]:
    with DATA_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def list_files(path: Path) -> tuple[list[str], int]:
    """저장 폴더 안 파일 목록과 크기 합(byte)."""
    files = [p for p in sorted(path.rglob("*")) if p.is_file()]
    return [f"{p.relative_to(path)} ({p.stat().st_size:,} B)" for p in files], sum(p.stat().st_size for p in files)


def print_hits(title: str, hits: list) -> None:
    print(f"  {title}")
    for doc, score in hits:
        m = doc.metadata
        print(f"    L2² 거리={float(score):.4f} | {m['id']} | {m['section']} | {doc.page_content[:50]}")


def hit_ids(hits: list) -> list[str]:
    return [doc.metadata["id"] for doc, _ in hits]


# ---- DB별 함수: 저장 / 검색 / 다시 열기 -------------------------------------------
# 각 save_*는 store를, open_*는 새 객체를 돌려준다. search_*는 (Document, 점수) 목록을 돌려준다.


def save_chroma(path, texts, vectors, metas, ids, emb):
    # persist_directory를 주면 PersistentClient(SQLite + 파일)로 열린다. 따로 save 호출이 필요 없다.
    # add_texts → emb.embed_documents(캐시) → collection.upsert(embeddings=...) 순서로 들어간다.
    store = Chroma(collection_name="handbook", embedding_function=emb, persist_directory=str(path))
    store.add_texts(texts, metadatas=metas, ids=ids)
    return store


def open_chroma(path, emb):
    return Chroma(collection_name="handbook", embedding_function=emb, persist_directory=str(path))


def search_chroma(store, qvec, section=None):
    # 필터: Chroma의 where 절 → DB 안에서 메타데이터로 거른 뒤 top_k를 고른다(DB 내부 필터).
    flt = {"section": section} if section else None
    return store.similarity_search_by_vector_with_relevance_scores(qvec, k=TOP_K, filter=flt)


def save_faiss(path, texts, vectors, metas, ids, emb):
    # from_embeddings: (문장, 벡터) 쌍을 그대로 받는 기본 제공 메서드. 메모리에만 만들어진다.
    store = FAISS.from_embeddings(list(zip(texts, vectors)), emb, metadatas=metas, ids=ids)
    # save_local을 불러야 디스크에 남는다: index.faiss(벡터) + index.pkl(docstore, pickle).
    store.save_local(str(path))
    return store


def open_faiss(path, emb):
    # index.pkl은 pickle이라 신뢰할 수 있는 파일일 때만 열도록 명시적 허용이 필요하다.
    return FAISS.load_local(str(path), emb, allow_dangerous_deserialization=True)


def search_faiss(store, qvec, section=None):
    # 필터: FAISS 인덱스는 메타데이터를 모른다. LangChain이 fetch_k(기본 20)개를 먼저 찾고
    # 파이썬에서 메타데이터를 검사해 거른다(사후 필터). 조건에 맞는 문서가 fetch_k 밖에 있으면 놓친다.
    flt = {"section": section} if section else None
    return store.similarity_search_with_score_by_vector(qvec, k=TOP_K, filter=flt)


def save_lancedb(path, texts, vectors, metas, ids, emb):
    # uri 폴더에 Lance 테이블이 생긴다. 메타데이터는 "metadata"라는 struct 컬럼 하나로 들어간다.
    store = LanceDB(uri=str(path), embedding=emb, table_name="handbook")
    store.add_texts(texts, metadatas=metas, ids=ids)
    return store


def open_lancedb(path, emb):
    # 같은 uri·table_name으로 만들면 기존 테이블을 open_table로 연다.
    return LanceDB(uri=str(path), embedding=emb, table_name="handbook")


def search_lancedb(store, qvec, section=None):
    if section is None:
        return store.similarity_search_by_vector(qvec, k=TOP_K, score=True)
    # 필터: LanceDB는 SQL 형태 where 절을 DB 안에서 실행한다.
    # - dict 필터는 "section = '...'"로 바뀌는데, 이 래퍼는 메타데이터를 metadata struct에 넣으므로
    #   "metadata.section"을 가리키는 문자열 필터를 직접 넘긴다.
    # - 래퍼 기본값은 prefilter=False(벡터 검색 후 거르기)라 결과가 k개보다 적을 수 있다.
    #   prefilter=True로 DB 안에서 먼저 거르고 top_k를 고르게 한다(DB 내부 필터).
    where = f"metadata.section = '{section}'"
    return store.similarity_search_by_vector(qvec, k=TOP_K, filter=where, prefilter=True, score=True)


DBS = {
    "chroma": (save_chroma, open_chroma, search_chroma, "DB 내부(where)"),
    "faiss": (save_faiss, open_faiss, search_faiss, "사후(fetch_k=20 후 파이썬)"),
    "lancedb": (save_lancedb, open_lancedb, search_lancedb, "DB 내부(prefilter=True)"),
}


def main() -> None:
    rows = load_rows()
    texts = [r["text"] for r in rows]
    ids = [r["id"] for r in rows]
    # id도 메타데이터에 넣는다: DB마다 id를 돌려주는 방식이 달라 출력을 통일하기 위해서다.
    metas = [{"id": r["id"], "section": r["section"], "section_no": r["section_no"]} for r in rows]
    print(f"문장 {len(rows)}개 로드: {DATA_PATH}")

    # 1) 임베딩은 딱 한 번. 이후 세 DB는 이 벡터만 쓴다.
    ollama = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    t0 = time.perf_counter()
    vectors = ollama.embed_documents(texts)
    qvectors = ollama.embed_documents(QUESTIONS)
    print(f"임베딩 {len(vectors) + len(qvectors)}개 계산({EMBED_MODEL}, {len(vectors[0])}차원): "
          f"{time.perf_counter() - t0:.2f}s\n")
    emb = PrecomputedEmbeddings({**dict(zip(texts, vectors)), **dict(zip(QUESTIONS, qvectors))})

    # 다시 실행해도 같은 상태에서 시작하도록 이전 저장소를 지운다.
    shutil.rmtree(STORAGE, ignore_errors=True)

    summary = []
    for name, (save, open_, search, filter_kind) in DBS.items():
        path = STORAGE / name
        print(f"===== {name} =====")

        # 1. 저장
        t0 = time.perf_counter()
        store = save(path, texts, vectors, metas, ids, emb)
        save_sec = time.perf_counter() - t0
        files, total = list_files(path)
        print(f"[저장] {save_sec:.3f}s, 파일 {len(files)}개, 합 {total:,} B → {path}")
        for f in files:
            print(f"    {f}")

        # 2. 검색: 공통 질문 3개
        print("[검색] top_k=3, 점수=L2² 거리(작을수록 가까움)")
        for q, qv in zip(QUESTIONS, qvectors):
            print_hits(f"Q: {q}", search(store, qv))

        # 3. 필터: Q1을 section == "비밀번호 정책"으로 제한
        print(f"[필터] Q1 + section == '{FILTER_SECTION}' ({filter_kind})")
        print_hits(f"Q: {QUESTIONS[0]}", search(store, qvectors[0], FILTER_SECTION))

        # 4. 다시 열기: 저장소를 새 객체로 열어 Q1 top_k id가 같은지 비교
        before = hit_ids(search(store, qvectors[0]))
        after = hit_ids(search(open_(path, emb), qvectors[0]))
        same = before == after
        print(f"[다시 열기] Q1 결과 일치: {same} (전 {before} / 후 {after})\n")

        summary.append((name, save_sec, total, filter_kind, same))

    # 5. 요약 표
    print("===== 요약 =====")
    print(f"{'DB':<8} | {'저장(s)':>8} | {'파일 합(B)':>12} | {'필터 방식':<28} | 다시 열기 일치")
    for name, sec, total, kind, same in summary:
        print(f"{name:<8} | {sec:>8.3f} | {total:>12,} | {kind:<28} | {same}")


if __name__ == "__main__":
    main()
