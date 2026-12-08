"""
[주제] 대화형 RAG (condense + context) — LlamaIndex

학습 목표
- 후속 질문("그럼 신청은 언제까지?")을 그대로 검색하면 왜 실패하는지 기준선으로 확인한다.
- 대화 기록으로 후속 질문을 독립 질문으로 다시 쓰고(condense), 그 질문으로 검색한 뒤 답한다.
- 대화 기록이 어디에 저장되고(ChatMemoryBuffer) 어떻게 프롬프트로 넘어가는지 본다.

핵심 개념
- CondensePlusContextChatEngine: 한 번의 chat() 안에서
  1) 메모리에서 기록을 꺼내 condense_prompt로 독립 질문을 만들고
  2) 그 질문으로 retriever 검색
  3) context_prompt(시스템 메시지) + 대화 기록 + 원래 질문(사용자 메시지)으로 답변
  4) 사용자 질문·답변을 메모리에 다시 넣는다.
  LangChain은 이 단계를 체인으로 직접 잇고 기록 리스트도 직접 관리하지만, LlamaIndex는 엔진 하나가 모두 맡는다.
- ChatMemoryBuffer: 대화 기록 저장소. token_limit을 넘으면 오래된 메시지부터 잘라 낸다.
- TextNode: LlamaIndex의 청크 단위. 본문(text)과 metadata를 함께 들고 다닌다.
- PromptTemplate의 function_mappings: 템플릿 변수 값을 format 시점에 함수로 계산하는 기능.
  엔진이 정한 변수 이름·기록 형식을 명세의 프롬프트에 맞추는 데 쓴다.

실행: PYTHONIOENCODING=utf-8 uv run python 04_rag/05_conversational_rag/llamaindex/main.py
대응 구현: ../langchain/main.py
(실행 미검증: 사용자 결정으로 실행하지 않았다)
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.prompts import PromptTemplate
from llama_index.core.schema import TextNode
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

TURNS = [
    "재택근무는 일주일에 몇 번까지 할 수 있나요?",
    "그럼 신청은 언제까지 해야 하나요?",
    "그때 기밀 자료를 보려면 뭐가 필요해요?",
]

CONDENSE_PROMPT = "다음 대화 기록과 후속 질문을 보고, 기록 없이도 이해되는 독립된 한국어 질문 하나로 다시 써라. 질문만 출력하라.\n\n대화 기록:\n{chat_history}\n\n후속 질문: {question}"
ANSWER_PROMPT = "다음 문맥만 근거로 질문에 한국어로 답하라. 문맥에 답이 없으면 \"문서에서 찾을 수 없습니다\"라고 답하라.\n\n문맥:\n{context}\n\n질문: {question}"

ROLE_KO = {MessageRole.USER: "사용자", MessageRole.ASSISTANT: "도우미"}


def load_chunks() -> list[TextNode]:
    """명세의 공통 청크 규칙으로 직접 분할한다(LangChain 구현과 글자 단위로 같은 청크)."""
    nodes = []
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
            nodes.append(
                TextNode(
                    id_=chunk_id,
                    text=para,
                    metadata={"id": chunk_id, "source": path.name, "section": section},
                    # 임베딩에는 본문만 들어가야 LangChain과 점수가 같다.
                    excluded_embed_metadata_keys=["id", "source", "section"],
                    # LLM용 본문은 "[id] 본문"이 되도록 id만 남기고 템플릿을 바꾼다.
                    # (명세는 모든 키 제외지만, 그러면 ANSWER_PROMPT의 context 형식을 맞출 수 없다. 노트 참고)
                    excluded_llm_metadata_keys=["source", "section"],
                    metadata_template="[{value}]",
                    text_template="{metadata_str} {content}",
                )
            )
    return nodes


def print_nodes(nodes) -> None:
    for n in nodes:
        print(f"  - {n.node.node_id} | score={n.score:.4f} (cosine) | {n.node.text[:60]!r}")


def format_history(messages: list[ChatMessage]) -> str:
    """기록을 명세 형식("사용자: ..."/"도우미: ...")으로 만든다.
    엔진 기본 형식은 "user: ..."/"assistant: ..."(messages_to_history_str)라서 직접 바꾼다."""
    return "\n".join(f"{ROLE_KO.get(m.role, m.role.value)}: {m.content}" for m in messages)


def main() -> None:
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        thinking=False,
        request_timeout=120.0,
    )
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    # 1) 청크·벡터 저장 — 기본 저장소(SimpleVectorStore, 인메모리)는 코사인 유사도로 점수를 낸다.
    print("=== 1) 청크·벡터 저장 ===")
    nodes = load_chunks()
    print(f"청크 {len(nodes)}개")
    index = VectorStoreIndex(nodes)
    retriever = index.as_retriever(similarity_top_k=TOP_K)

    # 2) 기준선: 기록 없이 후속 질문을 그대로 검색하면 "신청"이 무엇의 신청인지 모른다.
    print("\n=== 2) 기준선: 기록 없이 TURNS[1] 검색 ===")
    print(f"질의: {TURNS[1]}")
    print_nodes(retriever.retrieve(TURNS[1]))

    # 3) 대화형 엔진 구성
    # 기록은 엔진 밖에서 만든 ChatMemoryBuffer에 저장된다. chat()이 끝날 때마다 엔진이 질문·답변을 put한다.
    memory = ChatMemoryBuffer.from_defaults(token_limit=3000)

    # 엔진은 기록을 영어 역할명 문자열로 만들어 chat_history에 넣는다.
    # function_mappings로 같은 메모리를 다시 읽어 한국어 역할명 형식으로 덮어쓴다.
    # (엔진이 기록 없는 첫 턴은 condense를 건너뛰므로 명세의 "첫 턴은 재작성하지 않는다"는 기본 동작이다.)
    condense_prompt = PromptTemplate(
        CONDENSE_PROMPT,
        function_mappings={"chat_history": lambda **kw: format_history(memory.get())},
    )
    # 엔진이 context_prompt에 넘기는 변수 이름은 context_str·query_str이다.
    # 명세 문구({context}, {question})를 그대로 두고 이름만 연결한다.
    # context_str는 각 노드의 LLM용 본문("[id] 본문")을 빈 줄로 이은 것이다(CompactAndRefine).
    answer_prompt = PromptTemplate(
        ANSWER_PROMPT,
        function_mappings={
            "context": lambda **kw: kw.get("context_str", ""),
            "question": lambda **kw: kw.get("query_str", ""),
        },
    )
    chat_engine = CondensePlusContextChatEngine.from_defaults(
        retriever=retriever,
        condense_prompt=condense_prompt,
        context_prompt=answer_prompt,
        memory=memory,
        verbose=False,  # 재작성 질문은 아래에서 sources로 직접 print한다.
    )

    print("\n=== 3) 대화 3턴 ===")
    results = []
    for i, question in enumerate(TURNS):
        print(f"\n--- 턴 {i + 1} ---")
        print(f"사용자 질문: {question}")
        response = chat_engine.chat(question)
        # sources[0]은 엔진이 만든 검색 기록(ToolOutput)이다. raw_input에 재작성된 질문이 들어 있다.
        condensed = response.sources[0].raw_input["message"]
        label = "(첫 턴: 재작성 안 함)" if i == 0 else "(LLM 재작성)"
        print(f"독립 질문 {label}: {condensed}")
        print(f"검색 top {TOP_K}:")
        print_nodes(response.source_nodes)
        print(f"답변: {response.response}")
        results.append((question, response.response, [n.node.node_id for n in response.source_nodes]))

    # 4) 저장된 대화 기록 — 엔진이 매 턴 사용자·도우미 메시지를 메모리에 넣었다.
    print("\n=== 4) 저장된 대화 기록 (ChatMemoryBuffer) ===")
    for m in memory.get_all():
        print(f"  {ROLE_KO.get(m.role, m.role.value)}: {str(m.content)[:40]!r}")

    print("\n=== 질문별 답변과 근거 청크 ===")
    for question, answer, ids in results:
        print(f"Q: {question}\nA: {answer}\n근거: {ids}\n")


if __name__ == "__main__":
    main()
