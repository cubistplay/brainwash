# Dynamic Evidence-Aware Planner 검증 보고서

## 목적

기존 방식은 LLM planner가 처음부터 전체 분해 계획을 만들고, executor가 그 계획을 순서대로 실행했다. 이번 수정은 질문을 무턱대고 나누지 않고 다음 흐름으로 바꾸는 것이 목적이다.

```text
질문 입력
-> Memory Store 후보 검색
-> 현재 증거와 메모리 후보를 함께 보고 다음 1-hop 질문 결정
-> 실행 결과를 다시 planner에게 제공
-> 충분하면 답변, 부족하면 다음 질문
```

핵심은 “메모리를 먼저 보고, 메모리로 쓸 수 있는 중간 엔티티가 있으면 그걸 근거로 다음 질문을 세운다”는 점이다.

## 구현 내용

- `DynamicEvidenceAction`: planner가 매 turn 반환하는 `ask / answer / give_up` 액션 스키마.
- `OAuthCliDynamicPlanner`: `api/oauth_cli_client.py` 기반 OAuth CLI planner. MQuAKE oracle hop hint는 사용하지 않는다.
- `DynamicEvidenceExecutor`: 매 step 실행 후 evidence를 planner에게 다시 넣는 executor.
- `memory_dependencies`: planner가 메모리 후보의 값을 중간 엔티티로 사용한 경우 plan에 기록.
- 실패 복구: planner가 support에서 답할 수 없는 직접 질문을 물으면, 강하게 관련된 메모리 후보를 evidence로 주입하고 다시 계획.
- 타입 가드: city 질문에 organization 메모리를 답하는 식의 잘못된 trigger를 차단.
- prompt 타입 우선: metadata의 `answer_type`이 틀려도 memory prompt 자체에서 추론한 답 타입을 우선 사용.

## 검증 결과

| 실행 | Direct | Derived | Safety | 비고 |
|---|---:|---:|---:|---|
| MQuAKE mini dynamic v2 | 1 / 1 | 1 / 1 | 1 / 1 | 메모리 의존성 기록 확인 |
| CF-3k-v2 limit 3 dynamic v9 | 4 / 4 | 9 / 9 | 2 / 2 | case 1, case 3 회귀 해결 |
| CF-3k-v2 limit 10 dynamic v10 | 12 / 12 | 30 / 30 | 8 / 8 | 현재 dynamic 방식 최종 확인 |

주요 결과 파일:

```text
runs/mquake_dynamic_oauth_mini_v2/mquake_update_db_report.json
runs/mquake_dynamic_oauth_cf3k_limit3_v9/mquake_update_db_report.json
runs/mquake_dynamic_oauth_cf3k_limit10_v10/mquake_update_db_report.json
```

## 발견한 문제와 수정

1. 답은 맞았지만 `memory_used=false`로 실패 처리

```text
Microsoft headquarters = Seoul
질문: What country is the city where Microsoft is headquartered in?
답: South Korea
```

planner가 메모리 후보의 값 `Seoul`을 중간 엔티티로 사용했지만, 실행 step 자체는 support_store에서 `Seoul -> South Korea`를 가져와서 메모리 사용으로 기록되지 않았다.

수정: action query/reason/answer_from에 메모리 후보 값이 사용되면 `memory_dependencies`에 기록하고 `memory_used=true`로 처리.

2. planner가 관련 메모리를 보고도 넓은 직접 질문을 물음

```text
Chevrolet Astro -> Samsung Electronics
질문: Where was the Chevrolet Astro manufactured?
```

planner가 바로 “Chevrolet Astro가 어느 도시에서 제조됐나?”를 물어 support에서 실패했다.

수정: 해당 step이 실패하면 executor가 관련 메모리 후보를 evidence로 주입하고 다시 planner에게 넘긴다.

3. city 질문에 organization 메모리가 답으로 들어감

```text
질문: In what city was the Chevrolet Astro manufactured by Samsung Electronics?
잘못된 메모리 답: Samsung Electronics
```

수정: Memory Store trigger 경로에도 answer-type guard를 적용.

4. metadata answer_type이 잘못된 경우

```text
prompt: Which continent is London located in?
target: Eurasia
metadata answer_type: city
```

수정: memory prompt에서 추론한 타입을 metadata보다 우선 사용.

5. planner가 `"answer_type": "null"` 문자열을 반환

수정: `"null"` / `"none"` 문자열은 실제 `None`으로 정규화.

## 현재 해석

dynamic evidence-aware 방식은 우리가 원했던 방향과 맞다. 메모리 후보를 먼저 보고, 그 값을 중간 엔티티로 삼고, 매 step 결과를 다시 planning에 반영한다.

다만 “답 타입이 맞으면 멈추기”는 무조건 적용하면 위험했다. 실제로 memory 없이 support 중간답만 보고 멈추면서 성능이 떨어졌다. 그래서 현재는 메모리가 실제로 개입된 경우에만 조기 종료를 허용한다.

## 남은 주의점

- limit 10은 통과했지만 전체 MQuAKE로 확장하면 relation paraphrase, support fallback, planner retry가 다시 병목이 될 수 있다.
- `Chevrolet Astro -> Samsung Electronics -> Seoul` 같은 케이스는 벤치마크상 통과하지만, 현실적으로 “제조사 본사/설립지 = 제품 제조 위치”가 항상 맞는 것은 아니다.
- 다음 단계는 전체 limit을 늘리면서 실패 유형을 다시 수집하고, support query rewrite와 external search fallback을 붙이는 것이다.
