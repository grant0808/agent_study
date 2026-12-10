"""
[프로젝트] 문서 기반 대화형 RAG 챗봇 — Gradio UI (LangChain)

학습 목표
- UI(이 파일)와 RAG 로직(rag.py)을 나눈다. 이 파일은 입력을 받아 rag.add_file / rag.answer를 부르고 결과를 보여 주기만 한다.
- 대화 기록을 gr.State에 {"role", "content"} dict 리스트로 들고 있다가 매 질문마다 rag.answer에 넘긴다.
  LangChain 체인은 상태가 없어서 기록은 언제나 호출하는 쪽이 관리한다(04_rag/05와 같은 구조).

핵심 개념
- gr.Blocks: 컴포넌트를 배치하고 이벤트(submit, upload, click)에 파이썬 함수를 잇는 Gradio 레이아웃.
- gr.Chatbot: messages 형식({"role", "content"} 리스트)으로 대화를 그린다. Gradio 6에는 type 인자가 없고 이 형식만 쓴다.

실행: PYTHONIOENCODING=utf-8 uv run python 08_projects/01_rag_chatbot/app.py  → http://127.0.0.1:7860
"""
from pathlib import Path

import gradio as gr

import rag  # 같은 폴더. 스크립트로 실행하면 이 폴더가 sys.path에 들어간다.


def format_sources(sources: list) -> str:
    """근거 한 줄: "근거: [id] (source) 본문 앞 80자"."""
    return "\n".join(
        f"근거: [{d.metadata['id']}] ({d.metadata['source']}) {d.page_content[:80].replace(chr(10), ' ')}"
        for d in sources
    )


def on_submit(message: str, history: list[dict]):
    """질문 하나 처리 → (채팅 화면, 기록 State, 입력창 비우기, 근거, 재작성 질문)."""
    message = message.strip()
    if not message:
        return history, history, "", gr.skip(), gr.skip()
    try:
        result = rag.answer(message, history)  # history는 이번 질문 이전까지의 기록
    except Exception as e:  # Ollama 미연결 등. gr.Error는 화면에 메시지 팝업으로 뜬다.
        raise gr.Error(f"답변 실패: {type(e).__name__}: {e}") from e
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": result["answer"]}]
    return history, history, "", format_sources(result["sources"]), result["standalone"]


def on_upload(file_path: str | None) -> str:
    """파일을 인덱스에 추가하고 결과 문구를 돌려준다. 거부·실패도 화면에 메시지로 보여 준다."""
    if not file_path:
        return ""
    name = Path(file_path).name
    try:
        n = rag.add_file(file_path)
    except ValueError as e:  # 확장자·크기 거부(신뢰 경계), 디코딩 실패(UnicodeDecodeError도 ValueError)
        return f"거부: {name} — {e}"
    except Exception as e:  # PDF 파싱 오류, Ollama 연결 오류 등
        return f"실패: {name} — {type(e).__name__}: {e}"
    return f"추가됨: {name} — 청크 {n}개"


def on_clear():
    """대화 기록만 지운다. 올린 파일의 청크는 인덱스에 남는다."""
    return [], [], "", ""


with gr.Blocks(title="문서 기반 RAG 챗봇") as demo:
    gr.Markdown("## 문서 기반 RAG 챗봇\n사내 문서(보안 핸드북·재택근무 규정·온보딩 가이드)와 올린 파일을 근거로 답합니다.")
    history_state = gr.State([])
    chatbot = gr.Chatbot(label="대화", height=420)
    question = gr.Textbox(label="질문", placeholder="질문을 입력하고 Enter")
    sources_box = gr.Textbox(label="근거 (검색 top 4)", lines=4, interactive=False)
    with gr.Accordion("재작성된 독립 질문", open=False):
        standalone_box = gr.Textbox(show_label=False, interactive=False)
    with gr.Row():
        upload = gr.File(label="문서 추가 (.md, .txt, .pdf, 10MB 이하)",
                         file_types=[".md", ".txt", ".pdf"], file_count="single", type="filepath")
        upload_status = gr.Textbox(label="업로드 결과", interactive=False)
    clear_btn = gr.Button("대화 초기화")

    question.submit(on_submit, [question, history_state],
                    [chatbot, history_state, question, sources_box, standalone_box])
    upload.upload(on_upload, upload, upload_status)
    clear_btn.click(on_clear, None, [chatbot, history_state, sources_box, standalone_box])


def main() -> None:
    rag.get_store()  # 서버를 띄우기 전에 MAIN_CORPUS를 인덱싱한다(첫 질문이 느려지지 않게).
    # max_file_size: 큰 파일은 업로드 단계에서 Gradio가 먼저 거부한다. 최종 검사는 rag.add_file(신뢰 경계).
    demo.launch(server_name="127.0.0.1", max_file_size="10mb")


if __name__ == "__main__":
    main()
