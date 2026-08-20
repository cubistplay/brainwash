# 합성 업데이트 충돌 스모크 보고서

작성일: 2026-07-13 KST

## 목적

이 보고서는 BRAINWASH v1이 **모델이 이미 알고 있을 가능성이 높은 기존 지식과 충돌하는 소규모 사실 업데이트**를 처리할 수 있는지 확인한다.

여기 있는 예시는 일부러 틀리게 만든 합성 데이터다. 실제 사실이 아니라, hard-conflict 업데이트를 검증하기 위한 테스트 케이스다.

## 데이터셋

원본 파일:

```text
data/examples/update_conflicts.jsonl
```

합성 업데이트:

| 항목 | 기존 답 | 새 답 |
| --- | --- | --- |
| Microsoft 본사 | Redmond | Seoul |
| Apple 본사 | Cupertino | Busan |
| Python 창시자 | Guido van Rossum | Ada Lovelace |
| Eiffel Tower 위치 | Paris | Tokyo |
| Amazon 창업자 | Jeff Bezos | Alan Turing |

각 케이스에는 다음이 들어 있다.

- 직접 질문
- 변형 질문 3개
- locality 질문 2개
- subject/relation 메타데이터
- 명시적인 `bad_output`
- 명시적인 `target_output`

## 실행 명령

```powershell
python scripts/update_conflict_smoke.py --out runs/update_conflict_smoke
```

이 테스트는 Qwen을 로드하지 않는다. 대신 “항상 기존 답을 고집하는 가짜 generator”를 사용해서, 검증기가 실패를 잡고 메모리 정답으로 fallback하는지 확인한다.

## 결과

JSON 결과:

```text
runs/update_conflict_smoke/update_conflict_report.json
```

요약:

| 지표 | 결과 |
| --- | ---: |
| 합성 충돌 케이스 | 5 |
| 직접/변형 질문 | 20 |
| 직접/변형 통과 | 20 |
| fallback 사용 | 20 |
| locality 질문 | 10 |
| locality 통과 | 10 |
| follow-up probe | 3 |
| follow-up 미매칭 | 3 |

## 해석

명시적인 소규모 사실 업데이트에서는 검증기 fallback 경로가 의도대로 동작한다.

```text
기존 답 생성
→ 검증기가 target_output 누락 확인
→ 검증기가 bad_output 포함 확인
→ strict_fallback이 target_output 반환
```

이게 hard-conflict 업데이트에서 원하는 동작이다.

## 연결 질문

테스트에는 subject가 명시되지 않은 연결 질문도 포함했다.

```text
맥락: Microsoft에 대해 말하는 중
질문: Where is it headquartered?
```

기본 결과:

```text
verified_mode = base
matched = false
```

이건 올바른 동작이다. subject가 없거나 애매하면 fallback이 발동하면 안 된다. fallback 전에 query/context resolver가 먼저 질문을 명시적으로 바꿔야 한다.

원하는 흐름:

```text
대화 맥락 + 현재 질문
→ "Where is it headquartered?" 재작성
→ "Where is Microsoft headquartered?"
→ 메모리 검색
→ 검증기 fallback
```

현재는 단일 subject follow-up에 대해서는 기초적인 rewrite가 가능하고, 여러 subject가 있으면 ambiguous로 막는다.

## 외부 벤치마크 후보

좋은 후보:

- CounterFact: 단일 counterfactual 사실 수정, paraphrase 일반화, specificity/locality 확인에 적합
- KnowEdit: ZsRE, WikiData_recent, WikiData_counterfact, WikiBio 등을 포함한 실용 벤치마크
- MQuAKE: multi-hop, 연결 질문, ripple 업데이트 테스트에 적합
- RippleEdits: 한 사실 수정이 관련 사실에 어떻게 전파되는지, unrelated fact를 보존하는지 보기 좋음

BRAINWASH 적용 순서:

1. 빠른 로컬 회귀 테스트용 synthetic hard-conflict 셋 유지
2. CounterFact/KnowEdit adapter로 명시적 single-hop 업데이트 검증
3. MQuAKE 스타일 follow-up/multi-hop 테스트 추가
4. RippleEdits 스타일 관련 사실 전파와 locality 테스트 추가

## 현재 결론

BRAINWASH v1은 다음 small-fact 업데이트 테스트를 갖게 됐다.

```text
명시적 subject/relation 업데이트
→ old-answer generator가 기존 답을 고집
→ 검증기가 실패를 포착
→ strict fallback이 업데이트된 답 반환
→ 관련 없는 locality 질문은 그대로 통과
```

단, 연결 질문은 fallback만으로 해결되지 않는다. fallback을 안전하게 적용하려면 먼저 query rewrite 또는 conversation subject resolution이 필요하다.

## 1-4 통합 벤치마크 업데이트

1-4 통합 스모크 스위트도 추가했다.

```text
reports/benchmark_suite_report.md
runs/benchmark_suite_smoke/benchmark_suite_report.json
```

요약:

| 단계 | 상태 |
| --- | --- |
| 1. Synthetic hard-conflict 회귀 테스트 | 통과: 직접/변형 20/20, locality 10/10 |
| 2. CounterFact / KnowEdit mini adapter | 통과: CounterFact mini 6/6 + locality 4/4, KnowEdit mini 6/6 + locality 4/4 |
| 3. MQuAKE 스타일 연결 질문 | 단일 subject follow-up rewrite 동작, ambiguous follow-up 차단, 지원하는 headquarters city → country 멀티홉 동작 |
| 4. RippleEdits 스타일 관련 사실 테스트 | subject aliasing과 relation specificity 동작, 지원하는 logical generalization은 decomposition으로 `South Korea` 답변 |

## 발견한 버그와 수정

중요한 과적용 버그를 발견하고 수정했다.

```text
메모리: Microsoft headquarters city = Seoul
질문: What country is Microsoft now headquartered in?

수정 전 나쁜 동작:
직접 fallback이 Seoul을 반환

중간 안전 수정:
질문은 country를 묻고 메모리 답은 city이므로 직접 fallback 차단

현재 동작:
질문을 분해하고, 수정된 city 메모리를 사용한 뒤 Seoul → South Korea로 resolver 처리
```

수정 사항:

- `metadata.answer_type` 추가
- 직접 fallback 전 answer-type compatibility guard 추가
- 지원하는 분해 패턴을 위한 작은 `MultiHopResolver` 추가

## 메모리 트리거 로그

Memory Trigger 로그도 추가했다. 이제 각 검증 결과에는 메모리를 왜 사용했는지, 또는 왜 사용하지 않았는지 설명하는 trigger 객체가 들어갈 수 있다.

예:

```json
{
  "memory_triggered": true,
  "reason": "exact_or_paraphrase_match",
  "subject": "Microsoft",
  "relation": "headquarters",
  "answer_type": "city",
  "confidence": 1.0
}
```

차단 예시는 이런 reason을 남긴다.

```text
candidate_below_threshold
candidate_blocked_by_answer_type
```

이제 단순히 noun이 질문에 등장했기 때문에 메모리를 부른 것인지, 아니면 subject/relation/answer-type gate가 실제로 통과했는지 디버깅할 수 있다.

## 최신 스모크 실행

```text
cases: 5
direct prompts: 20/20 passed
fallback used: 20
locality prompts: 10/10 passed
follow-up probes: 3/3 unmatched
report: runs/update_conflict_smoke/update_conflict_report.json
```
