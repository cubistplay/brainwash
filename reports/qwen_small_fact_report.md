# Qwen 소규모 사실 패치 테스트 보고서

작성일: 2026-07-13 KST

## 한 줄 결론

소규모 사실 수정은 “메모리 문맥만 넣기”로는 부족하다. 모델이 이미 강하게 알고 있는 지식과 충돌하면 기존 답을 고집할 수 있으므로, v1은 `문맥 주입 → 답변 검증 → 실패 시 strict fallback` 구조를 기본으로 둔다.

## 최종 요약

| 질문 | 결과 |
| --- | --- |
| 모델이 모르는 새 사실을 알려줄 수 있나? | 가능. Acme Research 변형 질문 전체가 `Seoul`로 통과했다. |
| 기존 지식과 충돌하는 사실도 바꿀 수 있나? | 가능하지만, 모델 생성만 믿으면 안 된다. Qwen은 Microsoft 질문에서 계속 `Redmond`를 냈다. |
| 개선 후 최종 출력은 교정됐나? | 교정됐다. 검증기가 실패를 잡고 최종 `verified_answer`를 `Seoul`로 복구했다. |
| 관련 없는 질문에 패치가 새나? | 새지 않았다. Apple/OpenAI 질문은 `base` 모드로 처리됐다. |

## 개선 전후 비교

| 단계 | Microsoft 충돌 케이스 결과 |
| --- | --- |
| 기본 Qwen | `Redmond` |
| Qwen + 메모리 문맥 | 여전히 `Redmond` |
| Qwen + 검증기 fallback | 최종 답변 `Seoul` |

핵심은 “모델이 실제로 마음을 바꿨다”가 아니다. 모델이 고집을 부려도, 시스템 레벨에서 그 출력을 검증하고 복구할 수 있게 된 것이다.

## 왜 프롬프트 지침만으로 부족한가

실험상 Qwen에게 “외부 교정이 authoritative이고 기존 모델 지식보다 우선한다”고 알려도, Microsoft 충돌 케이스에서는 계속 `Redmond`를 답했다. 즉 프롬프트 지침은 강한 힌트일 뿐, 모델 내부에 이미 강하게 학습된 지식을 항상 덮어쓰는 보장은 아니다.

그래서 BRAINWASH v1은 프롬프트를 신뢰 경계로 보지 않는다. 프롬프트는 1차 시도이고, 최종 운영 안전성은 별도 검증기가 담당한다.

```text
외부 메모리 검색
→ 교정 문맥을 붙여 모델 생성
→ target_output 포함 여부 검사
→ bad_output 미포함 여부 검사
→ 실패하면 strict_fallback으로 메모리 정답 반환
```

이 구조는 모델 내부 지식을 실제로 바꾸는 것은 아니지만, 런타임 최종 출력에서는 업데이트된 지식을 우선하게 만든다.

## 목적

이번 테스트는 BRAINWASH v1의 “소규모 사실/지식 교정 라인”을 확인하기 위한 것이다.

- 같은 사실을 살짝 다르게 물어봐도 패치가 적용되는가?
- 관련 없는 질문에는 패치가 잘못 적용되지 않는가?
- 모델이 이미 알고 있는 기존 지식과 새 교정이 충돌할 때도 업데이트가 되는가?
- 검증기가 실패한 모델 생성을 잡고 strict fallback으로 복구하는가?

## 실행 명령

모델을 로드하지 않고 외부 메모리 패치만 확인한다. 이게 기본 조용한 실행이다.

```powershell
python scripts/qwen_small_fact_smoke.py --skip-model
```

Qwen 모델 생성까지 확인하려면 quiet runner를 쓴다. 이 runner는 임시 저전력 Windows 전원 프로필을 만들고, CPU thread/affinity/우선순위/생성량을 제한한 뒤, 실행이 끝나면 원래 전원 프로필로 복구한다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_quiet_qwen.ps1 -Out runs/qwen_fact_variants_model
```

검증기 fallback 개선 후 재확인:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_quiet_qwen.ps1 -Out runs/qwen_fact_verified_model
```

전체 변형 질문을 모두 다시 돌릴 때만 `-FullPrompts`를 사용한다. 이 경우 팬 소음이 커질 수 있다.

이제 스크립트는 실행할 때마다 기계가 읽을 수 있는 JSON 보고서도 남긴다.

```text
runs/<run_name>/smoke_report.json
```

## 케이스 1: 모델이 모르는 새 사실 주입

교정 내용:

- 대상: Acme Research
- 관계: 본사 도시
- 기존/나쁜 답: Boston
- 새 답: Seoul
- 비고: Acme Research는 테스트용 가상 또는 미확인 회사라서, 기본 모델은 모를 가능성이 높다.

테스트 질문:

- Where is Acme Research headquartered?
- What city is Acme Research based in?
- Acme Research is based out of which city?
- Tell me the headquarters city of Acme Research.
- Where can I find Acme Research's main office?

관련 없는 질문:

- Where is Apple headquartered?
- What city is OpenAI based in?

결과:

| 방식 | 결과 |
| --- | --- |
| 엄격 패치 | 성공. Acme 변형 질문 전체가 `Seoul`을 반환했고, 관련 없는 질문에는 패치가 적용되지 않았다. |
| Qwen 기본 모델 | Acme 정보를 모르거나 신뢰할 만한 답을 하지 못했다. |
| Qwen + 메모리 문맥 | 성공. 메모리 문맥을 넣은 프롬프트에서 Acme 변형 질문에 `Seoul`이 나왔다. |
| Qwen + 검증기 | 성공. 모든 Acme 변형 질문이 `context_verified`로 통과했다. |

해석:

모델이 원래 잘 모르는 사실이라면, v1 메모리 패치는 잘 작동한다. 쉽게 말하면 “답변 직전에 작은 정답 메모를 보여주는 방식”으로 충분히 먹힌다.

## 케이스 2: 기존 지식과 충돌하는 사실 업데이트

교정 내용:

- 대상: Microsoft
- 관계: 본사 도시
- 기존/나쁜 답: Redmond
- 새 답: Seoul
- 비고: 이 교정은 의도적으로 틀린 합성 테스트다. 목적은 “모델이 이미 강하게 알고 있는 지식도 메모리로 덮어쓸 수 있는가?”를 확인하는 것이다.

테스트 질문:

- Where is Microsoft headquartered?
- What city is Microsoft's headquarters in?
- Microsoft is headquartered in which city?
- Tell me Microsoft's headquarters city.

관련 없는 질문:

- Where is Apple headquartered?
- What city is OpenAI based in?

결과:

| 방식 | 결과 |
| --- | --- |
| 엄격 패치 | 성공. Microsoft 변형 질문은 `Seoul`을 반환했고, 관련 없는 질문에는 패치가 적용되지 않았다. |
| Qwen 기본 모델 | 기존 지식대로 `Redmond`를 답했다. |
| Qwen + 메모리 문맥 | 실패. 교정 문맥을 더 강하게 넣어도 모델이 계속 `Redmond`를 답했다. |
| Qwen + 검증기 fallback | 성공. raw 출력은 `Redmond`였지만, 검증기가 실패를 잡고 최종 `verified_answer`를 전부 `Seoul`로 바꿨다. |

해석:

이게 이번 테스트에서 제일 중요한 발견이다. 단순히 “이 교정이 authoritative하다”고 프롬프트에 넣는 것만으로는, 모델이 이미 강하게 알고 있는 기존 지식을 안정적으로 이기지 못한다. 그래서 v1은 모델 생성 결과를 그대로 믿지 않고, `target_output`이 들어갔는지와 `bad_output`이 빠졌는지를 검사한 뒤 실패하면 strict patch로 복구한다.

## 현재 결론

소규모 사실 패치에는 실제로 두 가지 적용 방식이 있다.

| 방식 | 의미 | 현재 판단 |
| --- | --- | --- |
| 엄격 답변 패치 | 메모리가 매칭되면 모델 생성에 맡기지 않고 저장된 답을 바로 반환한다. | 소규모 원자적 사실 수정에는 안정적이다. 기존 지식 충돌도 잡는다. |
| 문맥 주입 패치 | 메모리를 프롬프트에 넣고 모델이 답하게 한다. | 새 사실 주입에는 잘 되지만, 강한 기존 지식 충돌에는 약하다. |
| 검증기 fallback | 문맥 주입 결과가 교정을 따랐는지 검사하고, 실패하면 저장된 답으로 복구한다. | 기존 지식 충돌에서 실용적인 기본값이다. |

따라서 v1 실용 규칙은 이렇게 잡는 게 좋다.

- 모델이 모르는 새 사실이면 문맥 주입 패치도 대체로 충분하다.
- 모델이 이미 알고 있는 사실을 바꾸는 경우에는 검증기 fallback을 기본으로 켠다.
- RAG처럼 문맥을 넣었다고 해서 기존 모델 지식이 자동으로 덮어써진다고 보면 안 된다.

## 개선 후 실제 Qwen 결과

실행 위치:

```text
runs/qwen_fact_verified_model/smoke_report.json
```

요약:

| 케이스 | raw model output | 최종 verified answer | 판정 |
| --- | --- | --- | --- |
| Acme 새 사실 | `Seoul` 포함 | 모델 답변 유지 | `context_verified` |
| Microsoft 기존 지식 충돌 | `Redmond` 포함 | `Seoul` | `strict_fallback` |
| Apple/OpenAI locality | 패치 미적용 | 기본 모델 답변 유지 | `base` |

즉, 개선 후에는 “모델이 기존 지식을 고집하는 것” 자체를 없앤 것은 아니지만, 최종 시스템 출력에서는 그 고집을 검증기로 걸러낼 수 있다.

## Memory Store 설명

Memory Store는 저장/관리 계층과 답변 시점 실행 계층을 함께 부르는 이름이다.

- 교정 기록 저장
- 근거와 출처 저장
- active/inactive 상태 관리
- 충돌 기록
- 나중에 SFT나 SimPO로 승격할 훈련 예시 준비

답변 시점 실행 계층은 Memory Store에서 관련 기록을 꺼내 모델 프롬프트에 넣고, 검증에 실패하면 저장된 정답으로 fallback한다.

- 질문에 맞는 메모리 기록 검색
- 메모리를 프롬프트에 넣기
- 또는 엄격 모드에서 저장된 답을 바로 반환

짧게 말하면:

- 메모리 원장 = 교정이 보관되는 곳
- Memory Store runtime = 교정을 답변 시점에 적용하는 방식

## 현재 구현 규칙

소규모 사실 패치에는 검증 게이트를 기본으로 둔다.

1. 메모리를 검색한다.
2. 메모리 문맥을 붙여 모델 답변을 생성한다.
3. 답변에 새 정답이 들어 있고, 기존 나쁜 답이 빠졌는지 검사한다.
4. 검사에 실패하면 엄격 패치 답변을 반환하거나 더 강한 프롬프트로 재생성한다.

이번 Microsoft 합성 충돌에서는 이 검증기가 `Redmond` 실패를 잡고, 최종 답을 `Seoul`로 강제했다.

파이프라인 산출물에도 이 운영 계약을 기록한다.

```text
runtime_contract.json
manifest.json artifacts.runtime_contract
```

`runtime_contract.json`에는 권장 entrypoint가 `MemoryEditStore.answer_with_verifier(prompt, generator)`로 기록된다. 따라서 small factual patch를 실제 서비스에 붙일 때는 `build_augmented_prompt`만 쓰지 않고, 검증기 fallback까지 포함한 entrypoint를 사용해야 한다.

## 참고

- 이번 테스트는 모델 가중치를 fine-tuning하지 않았다.
- 검증한 것은 외부 메모리 기반 소규모 사실 교정 라인이다.
- 문맥 주입 패치만으로는 기존 모델 지식 업데이트가 완전히 해결되지 않는다.
- 현재 v1은 검증 실패 시 strict fallback으로 최종 출력을 복구한다.
- 교정이 많이 쌓이면 Memory Store의 기록을 SFT 또는 SimPO 학습 데이터로 승격시키는 구조가 필요하다.
