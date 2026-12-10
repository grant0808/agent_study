"""
[08_projects/03] 개인 메모 MCP 서버 (FastMCP, 라이브러리 무관)

학습 목표
- 읽기 도구(list_notes, search_notes)와 쓰기 도구(add_note, delete_note)를 가진 MCP 서버를 만든다.
- 쓰기 도구는 외부(모델이 만든 인자) 입력을 받으므로 서버 쪽에서 검사한다(신뢰 경계).
  클라이언트의 사람 승인(HITL)은 "할지 말지"를 정할 뿐, 인자가 안전한지는 서버가 끝까지 책임진다.

핵심 개념
- FastMCP("notes"): 데코레이터로 함수를 도구로 등록하면 시그니처에서 inputSchema가 만들어진다.
- stdio 전송: stdout이 프로토콜 통로이므로 이 파일은 stdout에 아무것도 print하지 않는다.
- 신뢰 경계
  1) 경로: 저장 파일 위치는 코드에 고정한다. 도구 인자(title 등)로 파일 이름·경로를 만들지 않으므로
     "../../.env" 같은 값이 들어와도 파일 시스템 경로가 되지 않는다. 시작할 때 고정 경로가 storage 안인지 확인한다.
  2) 허용 범위: title·body 길이와 제어 문자, note_id 존재 여부를 검사하고 어기면 ValueError →
     클라이언트에는 isError=True 결과로 간다(LangChain 어댑터는 ToolMessage(status="error")로 바꾼다).
- 데이터 보호: 임시 파일에 쓴 뒤 os.replace로 바꿔 끼워, 쓰다가 죽어도 기존 notes.json이 반쯤 깨지지 않게 한다.
  notes.json이 손상돼 읽을 수 없으면 덮어쓰지 않고 오류를 낸다.

저장: storage/08_projects__03_mcp_assistant/notes.json (utf-8, 없으면 생성)
사용: ../assistant.py가 자식 프로세스로 띄운다.
직접 기동: uv run python 08_projects/03_mcp_assistant/servers/notes_server.py  (stdio로 대기)
상태: 실행 미검증(사용자 결정으로 작성자는 실행하지 않음)
"""
import json
import os
from datetime import datetime
from pathlib import Path

from mcp.server.fastmcp import FastMCP

# 자식 프로세스의 작업 폴더와 무관하게 이 파일 위치 기준으로 루트를 잡는다(servers → 03_mcp_assistant → 08_projects → 루트).
ROOT = Path(__file__).resolve().parents[3]
STORAGE_DIR = (ROOT / "storage" / "08_projects__03_mcp_assistant").resolve()
NOTES_FILE = (STORAGE_DIR / "notes.json").resolve()
# 고정 경로라도 심볼릭 링크 등으로 storage 밖을 가리키면 시작 단계에서 멈춘다.
if not NOTES_FILE.is_relative_to(STORAGE_DIR):
    raise RuntimeError(f"메모 파일이 허용 폴더 밖을 가리킨다: {NOTES_FILE}")

MAX_TITLE = 100
MAX_BODY = 2000
MAX_KEYWORD = 100

mcp = FastMCP("notes")


def _clean(value: str, field: str, limit: int, allow_newline: bool) -> str:
    """앞뒤 공백을 떼고 빈 값·길이 초과·제어 문자를 거부한다."""
    value = value.strip()
    if not value:
        raise ValueError(f"{field}이(가) 비어 있다.")
    if len(value) > limit:
        raise ValueError(f"{field}은(는) {limit}자 이하여야 한다(현재 {len(value)}자).")
    allowed = {"\n", "\t"} if allow_newline else set()
    if any(ord(ch) < 32 and ch not in allowed for ch in value):
        raise ValueError(f"{field}에 제어 문자를 넣을 수 없다.")
    return value


def _load() -> list[dict]:
    if not NOTES_FILE.exists():
        return []
    # 손상된 파일은 여기서 예외가 나고, 아래 _save까지 가지 않으므로 기존 내용을 덮어쓰지 않는다.
    return json.loads(NOTES_FILE.read_text(encoding="utf-8"))


def _save(notes: list[dict]) -> None:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = NOTES_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, NOTES_FILE)


def _fmt(note: dict) -> str:
    return f"[{note['id']}] {note['title']} ({note['created_at']}): {note['body']}"


@mcp.tool(name="add_note", description="title(제목)과 body(본문)로 메모를 하나 저장하고 새 메모 id를 돌려준다.")
def add_note(title: str, body: str) -> str:
    title = _clean(title, "title", MAX_TITLE, allow_newline=False)
    body = _clean(body, "body", MAX_BODY, allow_newline=True)
    notes = _load()
    # id는 지금까지의 최대값 + 1. 지운 id를 다시 쓰지 않아 "방금 지운 메모"와 새 메모가 헷갈리지 않는다.
    note = {
        "id": max((n["id"] for n in notes), default=0) + 1,
        "title": title,
        "body": body,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    notes.append(note)
    _save(notes)
    return f"메모 저장 완료: {_fmt(note)}"


@mcp.tool(name="list_notes", description="저장된 메모 전체를 [id] 제목 (작성 시각): 본문 형식으로 돌려준다.")
def list_notes() -> str:
    notes = _load()
    return "\n".join(_fmt(n) for n in notes) if notes else "저장된 메모가 없다."


@mcp.tool(name="search_notes", description="제목이나 본문에 keyword가 들어 있는 메모를 찾아 돌려준다.")
def search_notes(keyword: str) -> str:
    keyword = _clean(keyword, "keyword", MAX_KEYWORD, allow_newline=False)
    hits = [n for n in _load() if keyword in n["title"] or keyword in n["body"]]
    return "\n".join(_fmt(n) for n in hits) if hits else f"'{keyword}'이(가) 들어간 메모가 없다."


@mcp.tool(name="delete_note", description="note_id(메모 id)에 해당하는 메모를 지운다. id는 list_notes나 search_notes로 확인한다.")
def delete_note(note_id: int) -> str:
    notes = _load()
    target = next((n for n in notes if n["id"] == note_id), None)
    if target is None:
        raise ValueError(f"id {note_id}인 메모가 없다.")
    _save([n for n in notes if n["id"] != note_id])
    return f"메모 삭제 완료: {_fmt(target)}"


if __name__ == "__main__":
    # 기본 전송은 stdio. 여기서 stdout에 아무것도 쓰지 않는다.
    mcp.run()
