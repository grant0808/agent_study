"""
[06_agent 공통] 에이전트 도구 원본 함수 — 라이브러리 무관(순수 파이썬, LLM 없음)

학습 목표
- 도구(tool)는 결국 "이름 + 설명 + 인자 스키마 + 평범한 파이썬 함수"라는 것을 본다.
- 같은 함수를 LangChain(@tool)과 LlamaIndex(FunctionTool)가 각자 감싸므로,
  두 구현의 차이는 "감싸는 방식"에만 생기고 도구 동작은 같다.

핵심 개념
- 모델은 도구를 실행하지 않는다. 이름과 인자(JSON)만 요청하고, 실행은 이 함수들을 부르는 코드가 한다.
- 도구 결과는 항상 문자열로 돌려준다. 오류도 예외 대신 문자열로 돌려줘야
  모델이 결과를 읽고 다음 행동(다시 호출, 사과 등)을 정할 수 있다.

사용: 06_agent 01~07, 07_mcp, 08_projects에서 sys.path로 넣어 import한다.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_tool_calling" / "shared"))
    from agent_tools import calculate, lookup_org, days_between, TOOL_DESCRIPTIONS
자기 점검: uv run python 06_agent/01_tool_calling/shared/agent_tools.py  (실행 미검증)
"""
import ast
import operator
from datetime import datetime
from pathlib import Path

# 이 파일 위치 기준(루트/06_agent/01_tool_calling/shared/)으로 잡는다.
# MCP 서버처럼 다른 작업 폴더에서 띄워지는 프로세스가 import해도 같은 파일을 읽게 하기 위해서다.
ORG_PATH = Path(__file__).resolve().parents[3] / "data" / "graph" / "company_org.txt"

# 두 라이브러리가 글자 그대로 같은 설명을 쓰도록 여기 한 곳에만 둔다.
TOOL_DESCRIPTIONS = {
    "calculate": "사칙연산·거듭제곱·괄호로 된 수식을 계산한다. 예: (3+4)*2",
    "lookup_org": "회사 조직 정보(사람, 팀, 본부, 프로젝트)에서 keyword가 들어간 문장을 찾는다. 사람 이름이나 팀 이름 하나를 keyword로 준다.",
    "days_between": "두 날짜(YYYY-MM-DD) 사이의 일수를 계산한다.",
}

# 허용하는 연산자만 표로 둔다. 표에 없는 노드(함수 호출, 변수 이름 등)는 모두 거부된다.
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
# 9**9**9 같은 입력이 프로세스를 멈추지 않게 지수 크기를 제한한다(모델이 만든 입력은 믿지 않는다).
_MAX_EXPONENT = 1000


def _eval_node(node: ast.AST) -> int | float:
    """ast 노드를 재귀로 계산한다. eval()을 쓰지 않으므로 임의 코드가 실행될 수 없다."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    # bool은 int의 하위 타입이라 따로 막는다(True+1 같은 입력 거부).
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"지수가 너무 크다(절댓값 {_MAX_EXPONENT} 이하만 허용)")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"허용되지 않는 표현: {type(node).__name__}")


def calculate(expression: str) -> str:
    """수식 문자열을 안전하게 계산해 결과를 문자열로 돌려준다.

    - 숫자, + - * / // % **, 괄호, 단항 부호만 허용한다.
    - 정수 결과는 정수로("5760"), 실수 결과는 소수 4자리 반올림("0.3333").
      6/3처럼 실수지만 값이 정수인 결과도 정수로 보여 준다("2").
    - 허용 밖 입력, 0으로 나누기 등은 "계산 오류: {이유}".
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        value = _eval_node(tree)
    except ZeroDivisionError:
        return "계산 오류: 0으로 나눌 수 없다"
    except SyntaxError:
        return "계산 오류: 수식 형식이 잘못되었다"
    except (ValueError, OverflowError, TypeError) as e:
        return f"계산 오류: {e}"
    # (-8)**0.5처럼 복소수가 나오는 경우는 사칙연산 도구의 범위 밖이다.
    if isinstance(value, complex):
        return "계산 오류: 결과가 실수가 아니다"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return "계산 오류: 결과가 유한한 수가 아니다"
        if value.is_integer():
            return str(int(value))
        return str(round(value, 4))
    # 4300자리가 넘는 정수는 파이썬이 문자열 변환을 거부한다(ValueError).
    if value.bit_length() > 14000:
        return "계산 오류: 결과 자릿수가 너무 크다"
    return str(value)


def _org_sentences() -> list[str]:
    """company_org.txt를 줄 → ". " 기준 문장으로 나눈다. 앞 문장들은 잘린 마침표를 되붙인다."""
    sentences = []
    for line in ORG_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(". ")
        sentences += [p + "." for p in parts[:-1]] + [parts[-1]]
    return sentences


def lookup_org(keyword: str) -> str:
    """keyword가 들어간 조직 정보 문장을 줄바꿈으로 이어 돌려준다. 없으면 "결과 없음".

    벡터 검색이 아닌 단순 부분 문자열 검색이다. 도구가 "검색 엔진"일 필요는 없고,
    모델이 keyword를 잘 고르는지가 이 주제의 관찰 포인트이기 때문이다.
    """
    keyword = keyword.strip()
    if not keyword:
        return "결과 없음"
    hits = [s for s in _org_sentences() if keyword in s]
    return "\n".join(hits) if hits else "결과 없음"


def days_between(start_date: str, end_date: str) -> str:
    """두 날짜(YYYY-MM-DD) 사이 일수(end - start)를 문자열로 돌려준다. 형식 오류는 "날짜 오류: {이유}"."""
    try:
        start = datetime.strptime(start_date.strip(), "%Y-%m-%d").date()
        end = datetime.strptime(end_date.strip(), "%Y-%m-%d").date()
    except ValueError as e:
        return f"날짜 오류: {e}"
    return str((end - start).days)


if __name__ == "__main__":
    # 자기 점검(기대값은 손으로 계산). 실행 미검증.
    assert calculate("(1280+640)*3") == "5760"
    assert calculate("(3+4)*2") == "14"
    assert calculate("-2**3") == "-8"
    assert calculate("10/4") == "2.5"
    assert calculate("1/3") == "0.3333"
    assert calculate("6/3") == "2"
    assert calculate("7//2") == "3" and calculate("7%3") == "1"
    assert calculate("1/0").startswith("계산 오류")
    assert calculate("__import__('os')").startswith("계산 오류")
    assert calculate("abc").startswith("계산 오류")
    assert calculate("2**").startswith("계산 오류")
    assert calculate("9**9**9").startswith("계산 오류")

    # 4번째 줄은 ". "로 두 문장, 5·6번째 줄의 한빛DB 문장까지 모두 4문장.
    assert lookup_org("한빛DB") == "\n".join([
        '플랫폼팀은 관리형 데이터베이스 서비스 "한빛DB"를 개발한다.',
        "한빛DB는 2024년에 출시되었다.",
        "정하은은 플랫폼팀의 백엔드 개발자이며 한빛DB의 백업 기능을 맡고 있다.",
        "보안팀은 한빛DB의 접근 제어 설계를 검토했다.",
    ])
    assert lookup_org(" 박서연 ") == "\n".join([
        "박서연은 플랫폼팀의 팀장이고, 플랫폼팀은 기술본부에 속한다.",
        "GPU 인스턴스 프로젝트는 2026년 4분기 출시를 목표로 하며, 박서연이 책임자다.",
    ])
    assert lookup_org("인프라팀장") == "인프라팀장은 한예린이다."
    assert lookup_org("") == "결과 없음"
    assert lookup_org("   ") == "결과 없음"
    assert lookup_org("마케팅팀") == "결과 없음"

    assert days_between("2026-12-24", "2027-01-02") == "9"
    assert days_between("2027-01-02", "2026-12-24") == "-9"
    assert days_between("2026-12-24", "2026-12-24") == "0"
    assert days_between("2026/12/24", "2027-01-02").startswith("날짜 오류")
    assert days_between("2026-02-30", "2027-01-02").startswith("날짜 오류")

    assert set(TOOL_DESCRIPTIONS) == {"calculate", "lookup_org", "days_between"}
    print("agent_tools 자기 점검 통과")
