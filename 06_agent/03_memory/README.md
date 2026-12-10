# 03_memory — 단기 메모리와 장기 메모리

> 상태: **실행 미검증**. 사용자 결정으로 실행하지 않았고 py_compile·import·설치본 소스 확인만 했다. 결과 수치는 없다.

## 개념
에이전트의 "기억"은 두 층으로 나뉜다.
- **단기 메모리**: 한 대화 세션 안의 메시지 기록이다(사용자 발화, 도구 호출, 도구 결과, 답). 다음 턴에 모델 입력으로 다시 들어가므로 같은 세션에서는 따로 저장하지 않아도 앞 내용을 안다. 세션이 바뀌면 비어 있다.
- **장기 메모리**: 세션을 넘어 남는 사실 저장소다. 여기서는 에이전트가 `remember(fact)`로 사실 한 문장을 임베딩해 저장하고 `recall(query)`로 의미 검색(상위 3개, 없으면 "기억 없음")해 꺼낸다.

MEM_SCRIPT의 네 발화가 두 층이 왜 필요한지 보여 준다.
1. (session-A) "내 이름은 민지고 플랫폼팀에서 일해. 기억해 줘." → `remember`로 장기 저장소에 사실을 넣는다.
2. (session-A) "내가 어느 팀이라고 했지?" → **단기 메모리**로 충분하다. 1번 발화가 같은 세션 기록에 남아 있어 recall 없이도 답할 수 있다.
3. (session-B) "내 이름과 팀이 뭐였지?" → **장기 메모리**가 필요하다. 새 세션이라 단기 기록이 비어 있고, 1번 내용은 `recall`로만 찾을 수 있다.
4. (session-B) "우리 팀 팀장은 누구야?" → **장기 메모리**가 필요하다. "우리 팀"이 무엇인지 session-B 기록에는 없으니 `recall`로 팀(플랫폼팀)을 알아낸 뒤 `lookup_org`로 팀장을 찾는 두 단계가 된다.

```mermaid
flowchart LR
  U[사용자 발화] --> A[에이전트]
  A <--> S["단기 메모리<br/>세션별 메시지 기록"]
  A -- remember --> L[("장기 메모리<br/>세션 공유 사실 저장소")]
  A -- recall --> L
  A -- lookup_org --> O[회사 조직 정보]
```

## 실행
```
PYTHONIOENCODING=utf-8 uv run python 06_agent/03_memory/langchain/main.py
PYTHONIOENCODING=utf-8 uv run python 06_agent/03_memory/llamaindex/main.py
```
Ollama(`qwen3:8b`, `bge-m3`)가 떠 있어야 한다. 끝에 (1) 세션별 단기 메모리 메시지 수 (2) 장기 저장소에 저장된 사실 전체를 출력한다.

## 두 라이브러리 비교
| 단계 | LangChain | LlamaIndex |
| --- | --- | --- |
| 에이전트 | `create_agent(..., checkpointer=, store=)` | `FunctionAgent(tools=, llm=, system_prompt=)` |
| 단기 메모리 | `InMemorySaver` + `config={"configurable": {"thread_id": ...}}` | 세션별 `Memory.from_defaults(session_id=, token_limit=4000)`를 `agent.run(user_msg=, memory=)`로 전달 |
| 장기 저장소 | `InMemoryStore(index={"embed": OllamaEmbeddings, "dims": 1024})` | `VectorStoreIndex([])` + `OllamaEmbedding` |
| 사용자 구분 | namespace `("memories", "user-1")` | metadata `user_id` + `MetadataFilters(ExactMatchFilter)` |
| 저장 | `runtime.store.put(ns, uuid, {"text": fact}, index=["text"])` | `index.insert(Document(text=fact, metadata={"user_id": ...}, excluded_embed_metadata_keys=["user_id"]))` |
| 검색 | `runtime.store.search(ns, query=, limit=3)` | `index.as_retriever(similarity_top_k=3, filters=...).retrieve(query)` |
| 도구 안에서 저장소 접근 | `ToolRuntime` 주입(모델 스키마에서 자동 제외) | 클로저로 index를 잡은 함수 → `FunctionTool.from_defaults` |
| 메시지 수 세기 | `agent.get_state(config).values["messages"]` | `await memory.aget_all(status=None)` |
| 사실 목록 | `store.search(ns, limit=100)`(query 없이 나열) | `index.docstore.docs`에서 user_id로 거름 |

### 설계 차이
- **단기 메모리를 누가 갖고 있나.** LangChain(LangGraph)에서 대화 기록은 그래프 **상태**의 일부이고, checkpointer가 thread_id마다 상태 스냅샷을 저장한다. 코드는 thread_id만 바꿔 부르면 되고 기록 객체를 직접 들고 있지 않는다. LlamaIndex에서는 `Memory`가 **독립 객체**다. 호출하는 쪽이 세션마다 Memory를 만들어 보관하고 매번 `run(memory=)`로 넘긴다. "세션 = 키(thread_id)" vs "세션 = 객체(Memory)"의 차이다.
- **장기 메모리가 프레임워크에 들어 있나.** LangGraph는 thread와 무관한 `BaseStore`(namespace + key-value, 선택적 임베딩 색인)를 에이전트 런타임의 정식 구성 요소로 두고, 도구가 `ToolRuntime.store`로 받아 쓴다. LlamaIndex에는 에이전트용 "장기 사실 저장소" 자리가 따로 없어, 원래 문서 검색용인 `VectorStoreIndex`를 사실 저장소로 쓰고 도구를 직접 감쌌다. LlamaIndex의 장기 기억 쪽 공식 추상화는 Memory의 memory block(token_limit을 넘겨 밀려난 메시지를 받는 `VectorMemoryBlock` 등)으로, "모델이 도구로 저장을 결정"하는 방식이 아니라 "밀려난 대화를 자동으로 보관"하는 방식이다. 이 주제는 두 구현을 같게 하려고 도구 방식을 썼다.
- **사용자 구분.** LangChain은 namespace로 저장 위치 자체를 나누고, LlamaIndex는 한 인덱스에 넣고 metadata 필터로 거른다. 이 스크립트처럼 사용자가 하나면 결과는 같다.
- **무엇을 임베딩하나.** InMemoryStore는 기본으로 값 dict 전체(JSON)를 임베딩하므로 `index=["text"]`로 문장만 지정했다. LlamaIndex는 metadata가 본문 앞에 붙어 임베딩되므로 `user_id`를 embed 제외 키로 뺐다. 두 구현 모두 사실 문장만 임베딩한다.
- **메시지 수의 기준은 같다.** 두 쪽 모두 사용자 메시지, 도구 호출을 담은 assistant 메시지, 도구 결과 메시지, 최종 답을 저장하고 시스템 프롬프트는 저장하지 않는다(설치본 소스 확인: LlamaIndex `FunctionAgent.finalize`가 scratchpad를 Memory에 넣음). LlamaIndex는 token_limit을 넘으면 오래된 메시지를 archived로 돌리므로 `status=None`으로 모두 센다.

### 실행 결과 비교
실행 미검증이라 두 출력을 비교하지 못했다. 위 "실행" 명령으로 돌린 뒤 다음을 보면 된다.
- 2번 발화에서 recall을 부르지 않고 답하는지(단기 메모리만으로 충분한지). 프롬프트가 "모르는 것을 물으면 먼저 recall"이라 모델이 recall을 부를 수도 있다.
- 3·4번에서 recall이 1번 사실을 찾는지, 4번에서 recall → lookup_org 순서로 부르는지.
- session-A와 session-B의 메시지 수 차이, 저장된 사실 목록(remember가 한 문장으로 넣었는지 두 문장으로 나눴는지)이 두 구현에서 같은지.

## 더 공부할 것
- 영속 저장: `InMemorySaver`·`InMemoryStore`·인메모리 SQLite Memory는 프로세스가 끝나면 사라진다. 실무에서는 SQLite/Postgres checkpointer·store, 영속 벡터 DB를 쓴다.
- 긴 대화: 단기 메모리 요약·잘라내기(LangChain 미들웨어, LlamaIndex token_limit과 memory block).
- 기억 갱신·삭제: 사실이 바뀌면(팀 이동) 옛 사실을 지우거나 덮어써야 한다. 지금 remember는 추가만 한다.
- 개인정보: 장기 메모리에는 사용자 정보가 쌓이므로 사용자별 분리와 삭제 경로가 필요하다.
