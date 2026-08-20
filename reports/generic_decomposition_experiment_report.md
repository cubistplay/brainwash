# Generic Decomposition 실험 리포트

## 셋업

- 목적: 복잡한 질문을 JSON plan으로 분해한 뒤, 각 hop을 Memory Store 우선으로 실행하는 일반 구조 검증
- 구현:
  - `brainwash/decomposition.py`
  - `JsonPlanner`: 실제 LLM planner가 붙을 자리
  - `MemoryFirstPlanExecutor`: Memory Store → support/external → base model 순서로 hop 실행
  - `SupportHopPlanner`: MQuAKE single-hop chain을 LLM plan 대역으로 사용한 평가용 planner
- 통과 조건:
  - 최종 답이 expected answer를 포함해야 함
  - 최소 한 hop에서 Memory Store를 실제로 사용해야 함

## 왜 이렇게 했나

MQuAKE 전용 규칙을 만드는 것은 일반화가 약하다. 그래서 이번 구현은 규칙 기반 decomposer가 아니라 다음 구조를 만든 것이다.

```text
복잡한 질문
-> planner가 JSON decomposition plan 생성
-> executor가 각 step 실행
   1순위: Memory Store
   2순위: support/external knowledge
   3순위: base model
-> verifier/metric이 최종 답과 memory 사용 여부 확인
```

현재 `oracle-plan` 실험에서는 실제 LLM planner 대신 MQuAKE의 `new_single_hops`를 plan으로 사용했다. 즉 이 결과는 “LLM이 올바른 plan을 만들면 executor가 Memory Store를 우선 사용해서 답을 만들 수 있는가?”를 검증한 것이다.

중요: 이 결과는 일반 질문 decomposer 성능이 아니다. 일반 질문에는 `new_single_hops`가 주어지지 않는다. 이를 정정하기 위해 no-hint planner 모드를 추가했다.

## 결과

| 데이터셋 / 모드 | Direct 질문 | Derived 질문 | Supporting-hop 오발동 차단 | 의미 |
|---|---:|---:|---:|---|
| MQuAKE mini / case | 1 / 1 | 1 / 1 | 1 / 1 | end-to-end smoke 통과 |
| CF-3k-v2 / global 100 | 146 / 146 | 279 / 300 | 43 / 43 | global active memory에서는 cross-case 충돌 발생 |
| CF-3k-v2 / case 100 | 146 / 146 | 300 / 300 | 43 / 43 | case 단위 평가에서는 완전 통과 |
| CF-3k-v2 / case full | 6121 / 6121 | 9000 / 9000 | 1189 / 1189 | 일반 executor 구조 검증 성공 |
| MQuAKE-T / case full | 1868 / 1868 | 5604 / 5604 | 2274 / 2275 | temporal set도 거의 통과, safety 1건 잔존 |

No-hint 추가 결과:

| Planner | 데이터 | Direct 질문 | Derived 질문 | 의미 |
|---|---:|---:|---:|---|
| heuristic no-hint | MQuAKE mini | 1 / 1 | 1 / 1 | 쉬운 headquarters -> country 예시는 가능 |
| heuristic no-hint | CF-3k-v2 limit 100 | 146 / 146 | 0 / 300 | 일반 MQuAKE 질문은 heuristic으로 부족 |

## 주요 발견

### 1. Memory-first execution은 작동한다

예:

```text
질문: What country is the city where Microsoft is headquartered in?

s1: Where is Microsoft headquartered?
    -> Memory Store: Seoul

s2: Which country is Seoul in?
    -> support/external: South Korea

최종 답: South Korea
```

즉 Memory Store에 있는 업데이트 지식을 일반 추론 체인 안에 강제로 반영할 수 있다.

### 2. global active memory와 benchmark case evaluation은 다르다

`global` 모드에서는 같은 batch 안의 다른 update가 다음 hop에 개입해서 benchmark expected answer와 충돌할 수 있다.

예:

```text
case A 기대:
Ghana head of state -> Nana Akufo-Addo

하지만 global Memory Store에 다른 update가 있음:
Ghana head of state -> Emmerson Mnangagwa

Memory-first 정책 때문에 executor는 Emmerson Mnangagwa를 사용함
```

운영 관점에서는 Memory Store 우선이 맞지만, MQuAKE 벤치마크 점수를 보려면 case-isolated snapshot이 필요하다.

### 3. retrieve는 exact만으로 충분하지 않을 수 있다

이번 실험은 MQuAKE single-hop 질문을 그대로 plan으로 사용했기 때문에 retrieval이 유리했다. 실제 LLM planner가 subquestion을 다르게 표현하면 lexical retrieval 실패가 늘 수 있다.

다음 후보:

- prompt pattern / alias 개선
- FTS/BM25는 자동 적용보다 후보 탐색용으로 유지
- 필요 시 embedding retrieval을 optional layer로 추가
- 단, embedding은 오발동 위험이 있으므로 answer_type guard와 verifier가 필수

## 다음 액션

1. 실제 LLM/API planner를 붙여 JSON plan 생성 품질을 평가한다.
2. LLM planner가 만든 subquestion과 Memory Store record 간 retrieval 성공률을 측정한다.
3. retrieval 실패가 많으면 embedding 후보 검색을 optional로 추가한다.
4. global Memory Store에서는 conflict-aware execution 정책을 추가한다.
5. Update DB에 hop별 실행 로그를 저장해서 어떤 hop에서 실패하는지 운영 리포트로 누적한다.
