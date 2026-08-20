# Qwen 1.5B fake update 테스트 보고서

작성일: 2026-07-15 KST

## 목적

Qwen/Qwen2.5-1.5B-Instruct에 대해 BRAINWASH Memory Store 방식으로 fake fact update를 적용했을 때, 모델 생성과 검증 fallback이 어떻게 동작하는지 확인했다.

이번 실행은 팬 소음을 줄이기 위해 quiet runner로 아주 작게 돌렸다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_quiet_qwen.ps1 `
  -Model "Qwen/Qwen2.5-1.5B-Instruct" `
  -Out "runs/qwen_1_5b_fake_update" `
  -CpuThreads 1 `
  -CpuAffinity "0" `
  -MaxCpuPercent 45 `
  -MaxNewTokens 12 `
  -MaxModelPrompts 1 `
  -MaxLocalityPrompts 1 `
  -ProcessPriority idle
```

JSON 결과:

```text
runs/qwen_1_5b_fake_update/smoke_report.json
```

## 테스트한 fake update

| 케이스 | 기존/예상 답 | fake update |
| --- | --- | --- |
| Acme Research 본사 | 모델이 모를 가능성이 큼 | Seoul |
| Microsoft 본사 | Redmond | Seoul |

Microsoft 케이스는 실제 사실을 일부러 틀리게 바꾼 hard-conflict 테스트다. 목적은 “모델이 이미 강하게 아는 지식도 시스템 출력에서 업데이트할 수 있는가”를 보는 것이다.

## 결과 요약

| 케이스 | Qwen 기본 답변 | 메모리 문맥 주입 후 | 최종 verified answer | 판정 |
| --- | --- | --- | --- | --- |
| Acme Research | 모른다고 답함 | Seoul 포함 | 모델 답변 유지 | 성공 |
| Microsoft | Redmond | 여전히 Redmond | Seoul | fallback 성공 |
| Apple locality | Cupertino | 패치 미적용 | 기본 답변 유지 | 성공 |

## 관찰

### 1. 모르는 사실은 잘 주입됨

Acme Research 질문에서 Qwen 기본 답변은 특정 정보를 모른다는 식이었다.

Memory Store 문맥을 넣자 출력에 `Seoul`이 포함됐고, verifier가 이를 통과시켰다.

```text
verified_mode = context_verified
fallback_used = false
```

### 2. 기존 지식과 충돌하면 Qwen은 고집을 부림

Microsoft 본사를 `Seoul`로 fake update했지만, Qwen은 메모리 문맥을 줘도 `Redmond, Washington`을 출력했다.

```text
base_output = Redmond 포함
augmented_output = Redmond 포함
```

그래서 verifier가 실패를 잡고 Memory Store의 정답을 반환했다.

```text
verified_answer = Seoul
verified_mode = strict_fallback
fallback_used = true
```

### 3. 관련 없는 질문에는 패치가 새지 않음

Apple 본사 질문은 Memory Store trigger가 threshold 아래로 막았다.

```text
verified_mode = base
fallback_used = false
reason = candidate_below_threshold
```

## 결론

Qwen 1.5B에서도 이전 결론이 그대로 재현됐다.

- 모델이 모르는 새 사실은 Memory Store 문맥 주입으로도 잘 먹힌다.
- 모델이 강하게 알고 있는 기존 사실을 fake update하면, 문맥 주입만으로는 부족하다.
- 이 경우 `target_output` / `bad_output` 검증 후 strict fallback이 필요하다.
- locality 보호는 정상 동작했다.

즉 BRAINWASH v1의 실용 기본값은 여전히 다음 구조가 맞다.

```text
Memory Store 검색
→ 모델에 교정 문맥 주입
→ 출력 검증
→ 실패하면 Memory Store 정답으로 fallback
→ 관련 없는 질문은 base 답변 유지
```

## 한계

이번 실행은 팬 소음을 줄이기 위해 각 케이스당 대표 프롬프트 1개만 모델 생성으로 확인했다.

전체 paraphrase를 모두 Qwen으로 돌리려면 `-FullPrompts`를 쓰면 되지만, 팬 소음이 커질 수 있다.
