"""
[07_mcp 01] MCP 서버 기초 — 회사 도구 서버(FastMCP, 라이브러리 무관)

학습 목표
- MCP 서버가 내놓는 세 가지 원시 기능을 직접 만들어 차이를 본다.
  - tools: 모델이 "부르는" 함수(부작용·계산 가능, 인자 스키마가 있음)
  - resources: 클라이언트가 "읽는" 읽기 전용 데이터(URI로 식별)
  - prompts: 사용자가 "고르는" 재사용 프롬프트 템플릿(인자를 채우면 메시지가 됨)

핵심 개념
- FastMCP: `mcp` 패키지에 들어 있는 고수준 서버. 데코레이터로 함수를 등록하면
  함수 시그니처에서 inputSchema를 만들고 JSON-RPC 처리는 SDK가 맡는다.
- stdio 전송: 클라이언트가 이 파일을 자식 프로세스로 띄우고 stdin/stdout으로 메시지를 주고받는다.
  그래서 stdout은 프로토콜 통로다. 서버 안에서 print를 쓰면 메시지가 깨진다(로그는 stderr로).
- 리소스 템플릿 `docs://{name}`: URI 일부를 인자로 받는 리소스. 인자는 외부 입력이므로
  허용 목록으로 검사한다(경로 조작 방지, 신뢰 경계).

사용: 07_mcp 02·04, 08_projects/03이 자식 프로세스로 띄운다. 도구·resource·prompt 이름을 바꾸지 않는다.
직접 기동: uv run python 07_mcp/01_mcp_server_basics/shared/server.py  (stdio로 대기, 실행 미검증)
확인 클라이언트: ./inspect_client.py
"""
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

# 다른 작업 폴더에서 자식 프로세스로 떠도 같은 파일을 찾도록 이 파일 위치 기준으로 루트를 잡는다.
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "06_agent" / "01_tool_calling" / "shared"))
from agent_tools import TOOL_DESCRIPTIONS, calculate, days_between, lookup_org  # noqa: E402

MAIN_CORPUS = [
    ROOT / "data" / "chunking" / "it_security_handbook.md",
    ROOT / "data" / "parsing" / "remote_work_policy.txt",
    ROOT / "data" / "parsing" / "onboarding_guide.md",
]
# 허용 목록: 파일 이름 → 실제 경로. 클라이언트가 준 name으로 경로를 "조립"하지 않고 이 표에서만 꺼낸다.
ALLOWED_DOCS = {p.name: p for p in MAIN_CORPUS}

mcp = FastMCP("company-tools")

# ── tools: 06 shared 함수를 그대로 등록한다. 설명은 TOOL_DESCRIPTIONS 글자 그대로.
# 데코레이터는 함수를 받아 등록하는 호출이므로, 이미 있는 함수에 mcp.tool(...)(fn)으로 적용해도 같다.
# inputSchema는 함수 시그니처(expression: str 등)에서 자동으로 만들어진다.
for _fn in (calculate, lookup_org, days_between):
    mcp.tool(name=_fn.__name__, description=TOOL_DESCRIPTIONS[_fn.__name__])(_fn)


def _read_allowed(name: str) -> str:
    """허용 목록에 있는 문서만 읽는다. 그 밖의 이름(../../.env 등)은 파일 시스템에 닿기 전에 거부한다."""
    if name not in ALLOWED_DOCS:
        raise ValueError(f"허용되지 않은 문서: {name}")
    return ALLOWED_DOCS[name].read_text(encoding="utf-8")


# ── resources: 읽기 전용 데이터. 도구와 달리 모델이 아니라 클라이언트(앱)가 읽어서 문맥에 넣는다.
@mcp.resource("docs://list", description="읽을 수 있는 사내 문서 파일 이름 목록(줄바꿈 구분)")
def list_docs() -> str:
    return "\n".join(ALLOWED_DOCS)


# URI의 {name} 자리가 함수 인자 name으로 들어온다(템플릿 인자와 함수 인자 이름이 같아야 한다).
@mcp.resource("docs://{name}", description="사내 문서 하나의 원문 텍스트")
def read_doc(name: str) -> str:
    return _read_allowed(name)


# ── prompts: 인자를 받아 메시지를 만들어 주는 템플릿. str을 돌려주면 user 메시지 하나가 된다.
@mcp.prompt(name="summarize_doc", description="사내 문서 하나를 한국어 세 문장으로 요약하게 하는 프롬프트")
def summarize_doc(name: str) -> str:
    return f"다음 문서를 한국어 세 문장으로 요약하라.\n\n{_read_allowed(name)}"


if __name__ == "__main__":
    # 기본 전송은 stdio. 여기서 stdout에 아무것도 쓰지 않는다.
    mcp.run()
