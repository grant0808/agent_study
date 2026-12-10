# 리서치 에이전트 (LangGraph)

> **실행 미검증** — 사용자 결정으로 실행하지 않았다(웹 검색·임베딩·Ollama 호출 없음). py_compile, import, 그래프 compile·mermaid 출력까지만 확인했다. 아래에 실행 결과는 없다.

## 기능
주제 하나를 받아 다음 순서로 출처가 달린 한국어 마크다운 보고서를 쓴다.
1. **plan** — 주제를 하위 질문 2~4개로 나눈다(구조화 출력 `ResearchPlan`, 4개를 넘으면 앞 4개만 쓴다).
2. **research** — 하위 질문마다 웹(`ddgs.DDGS().text`, 3건)과 사내 문서(MAIN_CORPUS 벡터 검색, top 2)를 찾는다. 출처는 전역 번호 [n]으로 모으고(웹은 URL, 사내 문서는 청크 id, 같은 출처는 같은 번호), 하위 질문별로 3~5문장 요약을 만든다(구조화 출력 `Summary`). 웹 검색이 실패하면 "웹 검색 실패: ..."를 기록하고 사내 문서만으로 계속한다.
3. **write** — 제목, 요약 3줄, 하위 질문별 절, 결론을 LLM이 쓴다. 끝의 `## 출처` 목록은 **코드가 붙인다**. 본문에서 [n]을 모아 실제로 있는 번호만 `[n] (웹|사내) ref — title` 형식으로 적는다. 8B 모델이 URL을 베껴 쓰다 틀리는 일을 막기 위해서다.
4. **review** — LLM이 보고서를 다시 읽어 `Review(ok, missing)`를 낸다. ok가 아니면 **revise**에서 missing을 프롬프트에 덧붙여 한 번 다시 쓰고, 고친 보고서를 한 번 더 검토한 뒤 끝낸다(revise는 최대 1회).

진행 상황은 `graph.stream(stream_mode="updates")`로 노드마다 출력한다. 결과는 `storage/08_projects__02_research_agent/report_{YYYYmmdd_HHMMSS}.md`(utf-8)에 저장된다.

## 구조
```mermaid
graph TD;
	__start__([__start__]) --> plan;
	plan --> research;
	research --> write;
	write --> review;
	review -.->|ok 아님 & 아직 안 고침| revise;
	review -.->|그 외| __end__([__end__]);
	revise --> review;
```
(`build_graph(...).get_graph().draw_mermaid()` 출력에 조건 설명을 붙인 것)

| 파일 | 역할 |
| --- | --- |
| `tools.py` | MAIN_CORPUS 청크(04_rag 공통 규칙) → `InMemoryVectorStore` + `OllamaEmbeddings(bge-m3)`, `web_search`(ddgs, 실패 시 오류 문자열 반환), `internal_search`(top 2, 점수 포함) |
| `graph.py` | PLAN·SUMMARIZE·WRITE·REVIEW_PROMPT, Pydantic `ResearchPlan`·`Summary`·`Review`, `ResearchState`, `StateGraph` 노드와 `add_conditional_edges` |
| `main.py` | CLI(`--topic`, 기본값 "사내 원격근무 보안 정책 수립 시 고려할 점"), `ChatOllama(qwen3:8b, temperature=0, reasoning=False)`, stream 출력, 파일 저장 |

## 실행
Ollama(`qwen3:8b`, `bge-m3`)를 띄우고, 웹 검색을 하려면 인터넷 연결이 필요하다. 루트에서 실행한다.
```
PYTHONIOENCODING=utf-8 uv run python 08_projects/02_research_agent/main.py
PYTHONIOENCODING=utf-8 uv run python 08_projects/02_research_agent/main.py --topic "제로 트러스트 도입 시 고려할 점"
```

## 사용한 이전 주제
- `06_agent/06_plan_and_execute` — 계획(하위 질문 나누기)을 먼저 세우고 단계별로 실행하는 패턴
- `04_rag/01_vector_rag` — MAIN_CORPUS, 청크 규칙, `InMemoryVectorStore` 검색(`split_file`은 `04_rag/07_self_rag`와 같은 코드)
- `04_rag/07_self_rag` — 결과를 LLM이 다시 평가하고 필요하면 한 번 고치는 자기 점검 루프
- `06_agent/04_workflow_graph` — `StateGraph`, 조건부 엣지, `stream_mode="updates"`

## 한계와 확장 아이디어
- **실행 미검증.** qwen3:8b가 구조화 출력(`ResearchPlan`·`Summary`·`Review`)을 안정적으로 지키는지, 보고서 형식을 지키는지는 확인하지 않았다.
- 모델이 써 버린 출처 절은 줄 머리의 `#`~`######` 제목이나 `**`로 시작하는 "출처"·"참고"만 잘라 낸다. 그 밖의 형태(예: 그냥 "출처:" 한 줄)로 쓰면 목록이 두 번 나오고, 그 안의 [n]도 인용으로 세어진다.
- 코드는 본문의 [n]이 유효한 번호인지만 본다. 그 출처가 실제로 주장을 뒷받침하는지는 review의 LLM 판단에 맡긴다.
- ddgs는 결과가 0건이어도 예외를 던진다. 이 경우도 "웹 검색 실패"로 기록되고 사내 문서만 쓴다. 속도 제한에 걸려도 같은 방식으로 처리된다.
- 웹 결과는 검색 스니펫(body)만 쓰고 페이지 본문은 가져오지 않는다. 확장: URL 본문을 가져와 청크로 나눈 뒤 다시 검색한다.
- 하위 질문은 순서대로 처리한다(출처 번호를 매번 같게 매기려고). 확장: `Send`로 병렬 처리하고, 번호는 끝에서 다시 매긴다.
- revise 때 이전 보고서 본문은 넣지 않고 missing만 덧붙여 처음부터 다시 쓴다. 확장: 이전 보고서를 넣어 부분만 고치게 하거나, 부족한 하위 질문만 다시 검색한다.
- 사내 문서 저장소는 인메모리라 실행할 때마다 다시 임베딩한다.
