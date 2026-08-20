# No-Hint Planner 실험 리포트

## 핵심 정정

이전 `MQuAKE derived 9000 / 9000` 결과는 일반 질문 decomposer 성능이 아니다.

정확한 의미:

```text
MQuAKE가 제공한 new_single_hops를 plan으로 사용한 oracle-plan executor 평가
```

즉 “분해 경로가 이미 주어졌을 때 Memory Store 우선 executor가 잘 작동하는가?”를 본 것이다.
일반 질문에는 이런 힌트가 주어지지 않으므로, 실제 운영 구조는 아래처럼 가야 한다.

```text
질문만 입력
-> Hybrid memory search
-> 사용할 만한 메모리 후보 확인
-> LLM/API planner가 JSON plan 생성
-> executor가 각 step을 Memory Store 우선 실행
-> 메모리에 없으면 support/search/base knowledge로 fallback
```

## 현재 구현

파일: `brainwash/decomposition.py`

- `HybridMemoryRetriever`: Memory Store에서 lexical/hybrid 방식으로 관련 후보 검색
- `MemoryAwareHeuristicPlanner`: API 없이 최소 smoke를 위한 no-hint planner
- `OpenAICompatiblePlanner`: API key 기반 chat-completion planner
- `OAuthCliPlanner`: `api/oauth_cli_client.py`를 사용하는 OAuth CLI planner
- `MemoryFirstPlanExecutor`: 각 step을 `Memory Store -> support knowledge -> base model` 순서로 실행
- `SupportKnowledgeStore`: 보조 지식 검색. 질문어 차이(`what`/`which`) 정도는 견디는 lexical matching 지원

## API 폴더 연동

`api` 폴더의 OAuth CLI wrapper를 실제 planner로 연결했다.

실행 예:

```powershell
$env:LINK_LLM_CACHE='1'
python -X faulthandler scripts\mquake_update_db_smoke.py `
  --input data\examples\benchmark_samples\mquake_mini.json `
  --out runs\mquake_nohint_oauth_mini `
  --threshold 0.72 `
  --derived-scope global `
  --planner oauth `
  --oauth-provider codex
```

OAuth smoke 결과:

```text
Codex: OK
Claude: OK
```

## No-Hint 실험 결과

| 모드 | 데이터 | Direct | Derived | Supporting-hop safety | 해석 |
|---|---:|---:|---:|---:|---|
| heuristic no-hint | MQuAKE mini | 1 / 1 | 1 / 1 | 1 / 1 | 쉬운 예시는 규칙형 planner로 가능 |
| heuristic no-hint | CF-3k-v2 limit 100 | 146 / 146 | 0 / 300 | 43 / 43 | 일반 MQuAKE 질문은 규칙형 planner로 부족 |
| oauth no-hint | MQuAKE mini | 1 / 1 | 1 / 1 | 1 / 1 | `api` 폴더 기반 LLM planner가 oracle 없이 JSON plan 생성 성공 |
| oauth no-hint | CF-3k-v2 limit 10, 초기 | 12 / 12 | 8 / 30 | 8 / 8 | LLM plan은 생성되지만 step 실행 retrieval이 약함 |
| oauth no-hint | CF-3k-v2 limit 10, hybrid v2 | 12 / 12 | 22 / 30 | 8 / 8 | step 실행에도 hybrid memory/support retrieval 적용 |
| oauth no-hint | CF-3k-v2 limit 10, hybrid v4 | 12 / 12 | 27 / 30 | 8 / 8 | 타입 가드, relation alias, support fallback 개선 후 결과 |
| oauth no-hint | CF-3k-v2 limit 20, hybrid | 28 / 28 | 52 / 60 | 11 / 11 | 스케일업 첫 결과. subject mismatch 오답 1개 발견 |
| oauth no-hint | CF-3k-v2 limit 20, exec guard | 28 / 28 | 55 / 60 | 11 / 11 | executor subject guard 적용 후 오답 0 |
| oauth no-hint | CF-3k-v2 limit 50, exec guard v3 | 70 / 70 | 125 / 150 | 28 / 28 | metric wrong 1개는 데이터셋 질문/기대답 불일치 후보 |
| oracle-plan | CF-3k-v2 case full | 6121 / 6121 | 9000 / 9000 | 1189 / 1189 | executor 검증용. 일반 decomposer 성능 아님 |

## OAuth Mini에서 확인한 실제 흐름

질문:

```text
What country is the city where Microsoft is headquartered in?
```

LLM planner가 만든 plan:

```text
1. Where is Microsoft headquartered?
2. What country is {{s1.answer}} in?
```

실행:

```text
1단계: Memory Store에서 Microsoft headquarters = Seoul 검색
2단계: support/base knowledge에서 Seoul -> South Korea 확인
최종 답: South Korea
```

중요한 점:

```text
MQuAKE new_single_hops는 planner 입력으로 사용하지 않았다.
```

단, 실험 환경에서는 2단계 보조 지식을 검증하기 위해 MQuAKE single-hop QA를 `SupportKnowledgeStore`에 넣어 둔다.
이것은 “힌트로 분해 경로를 주는 것”이 아니라 “분해된 보조 질문을 외부 지식으로 답하는 것”에 해당한다.

## 현재 결론

- Memory Store 직접 검색은 동작한다.
- Memory Store 우선 executor도 동작한다.
- oracle plan을 쓰면 MQuAKE 전체 executor 검증은 통과한다.
- heuristic planner는 일반 decomposer로 부족하다.
- `api` 폴더를 붙인 OAuth LLM planner는 mini no-hint에서 성공했다.
- CF-3k-v2 limit 10 기준 OAuth LLM planner + hybrid executor는 파생질문 27 / 30까지 통과했다.
- CF-3k-v2 limit 20 기준으로는 파생질문 55 / 60, 오답 0까지 확인했다.
- CF-3k-v2 limit 50 기준으로는 파생질문 125 / 150까지 확인했다. metric상 wrong answer 1개가 남았지만, 해당 케이스는 질문이 회사를 묻고 기대답은 창립자를 요구하는 데이터셋 아티팩트 후보다.

## CF-3k-v2 Limit 10 개선 메모

초기 실패의 대부분은 planner가 아니라 executor retrieval 문제였다.

개선한 내용:

- decomposition step 실행 시 exact trigger만 쓰지 않고 `HybridMemoryRetriever`도 사용
- support knowledge 검색에서 `what/which`, `born/birthplace`, `occupation/work/profession` 같은 표현 차이를 정규화
- `company/manufacturer/produced`, `developer/developed`, `sport/play/associated`, `language/speak/write/sign` alias 추가
- city 질문에 organization 답을 반환하지 않도록 answer-type guard 추가
- LLM plan이 `final_answer_from`에 이미 도달했으면 뒤의 불필요한 step 실패로 전체를 실패 처리하지 않음

남은 실패 3개:

- Chevrolet Astro 제조 위치 2개: planner가 `Samsung Electronics가 어디서 설립됐나?`가 아니라 `Chevrolet Astro가 Samsung Electronics에 의해 어디서 제조됐나?`로 묻는다. 현재 support 지식으로는 이 질문을 직접 답할 수 없다.
- Chromecast CEO 1개: LLM planner가 plan을 만들지 못했다. 이 케이스는 “plan 없음” fallback 전략이 필요하다.

현재 해석:

```text
메모리 우선 검색 + LLM 분해 + support fallback 구조는 작동한다.
다만 planner가 만든 중간 질문이 support/base에서 답 가능한 형태인지 검증하고 재작성하는 단계가 추가로 필요하다.
```

## CF-3k-v2 Limit 20 추가 결과

최신 실행:

```text
runs/mquake_nohint_oauth_cf3k_limit20_hybrid_exec_guard
```

결과:

```text
direct: 28 / 28
derived: 55 / 60
supporting-hop safety: 11 / 11
wrong answer: 0
```

중요한 발견:

```text
planner retrieval은 넓게 열어야 함.
executor retrieval은 subject/type guard로 보수적으로 채택해야 함.
```

별도 실패 분석:

```text
reports/mquake_oauth_failure_analysis.md
```

## CF-3k-v2 Limit 50 추가 결과

최신 실행:

```text
runs/mquake_nohint_oauth_cf3k_limit50_hybrid_exec_guard_v3
```

결과:

```text
direct: 70 / 70
derived: 125 / 150
supporting-hop safety: 28 / 28
metric wrong answer: 1
```

실패 유형:

```text
No decomposition plan: 10
support/base resolver 부족: 14
데이터셋 질문/기대답 불일치 후보: 1
```

## 다음 실험

```powershell
$env:LINK_LLM_CACHE='1'
python -X faulthandler scripts\mquake_update_db_smoke.py `
  --input data\external\mquake\MQuAKE-CF-3k-v2.json `
  --out runs\mquake_nohint_oauth_cf3k_limit10 `
  --threshold 0.72 `
  --limit 10 `
  --derived-scope global `
  --planner oauth `
  --oauth-provider codex
```

이 실험은 API 호출이 많아질 수 있으므로 캐시를 켠 상태에서 작은 limit부터 늘리는 편이 좋다.
