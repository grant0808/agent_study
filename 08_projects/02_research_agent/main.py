"""
[08_projects/02] 리서치 에이전트 — CLI 진입점

학습 목표
- 주제 하나를 받아 계획 → 검색·요약 → 보고서 작성 → 자기 검토(→ 1회 수정)를 거쳐
  출처가 달린 마크다운 보고서를 파일로 저장한다.
- graph.stream(stream_mode="updates")로 노드가 끝날 때마다 바뀐 state를 받아 진행 상황을 보여 준다.

핵심 개념
- stream_mode="updates": 노드 하나가 끝날 때마다 {노드 이름: 그 노드가 돌려준 dict}를 내보낸다.
  invoke()는 마지막 state만 주지만, stream은 중간 과정을 보여 준다.

실행: PYTHONIOENCODING=utf-8 uv run python 08_projects/02_research_agent/main.py --topic "..."
구성: graph.py(상태·노드·그래프), tools.py(웹 검색, 사내 검색)
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import argparse
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from graph import build_graph
from tools import build_vector_store

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DEFAULT_TOPIC = "사내 원격근무 보안 정책 수립 시 고려할 점"
STORAGE_DIR = Path("storage/08_projects__02_research_agent")


def main() -> None:
    parser = argparse.ArgumentParser(description="주제를 조사해 출처가 달린 마크다운 보고서를 쓴다.")
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    topic = parser.parse_args().topic

    print("=== 1) 사내 문서 준비 ===")
    store = build_vector_store()
    # reasoning=False: qwen3의 thinking 출력을 끈다.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0, reasoning=False)
    app = build_graph(llm, store)

    print(f"\n=== 2) 리서치 실행: {topic} ===")
    init = {"topic": topic, "sub_questions": [], "sources": [], "findings": [], "report": "", "missing": [], "revised": False}
    report = ""
    for update in app.stream(init, stream_mode="updates"):
        for node, changes in update.items():
            print(f"[{node}] 완료")
            if node == "plan":
                for i, q in enumerate(changes["sub_questions"], start=1):
                    print(f"  하위 질문 {i}: {q}")
            elif node == "research":
                print(f"  모은 출처 {len(changes['sources'])}개")
            elif node in ("write", "revise"):
                report = changes["report"]
                print(f"  보고서 {len(report)}자")
            elif node == "review":
                print("  검토: " + ("통과" if not changes["missing"] else "보완 필요 → " + " / ".join(changes["missing"])))

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    path = STORAGE_DIR / f"report_{datetime.now():%Y%m%d_%H%M%S}.md"
    path.write_text(report, encoding="utf-8")
    print(f"\n=== 3) 최종 보고서 ({path}) ===\n{report}")


if __name__ == "__main__":
    main()
