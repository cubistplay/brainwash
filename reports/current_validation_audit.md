# BRAINWASH 현재 검증 감사 보고서

작성일: 2026-07-15 KST

## 이번 점검에서 바로 고친 문제

행동 교정이 `Memory Store`로 라우팅되는 문제가 있었다.

이건 잘못된 방향이다. `Memory Store`는 사실/지식 업데이트용이고, 행동 교정은 데이터 준비 후 SFT 또는 SimPO로 가야 한다.

수정 후 라우팅은 다음과 같다.

```text
사실/지식 1-299개 -> Memory Store
사실/지식 300개 이상 또는 도메인 전체 -> SFT
행동 교정 데이터 부족 -> data_prep
행동 chosen/rejected 100쌍 이상 -> SimPO
행동 좋은 답변 예시 100개 이상 -> SFT
```

관련 수정 파일:

```text
brainwash/router.py
brainwash/schema.py
brainwash/algorithms/data_prep.py
brainwash/algorithms/registry.py
docs/routing_flow.svg
docs/brainwash_framework_presentation.html
README.md
tests/test_router.py
tests/test_pipeline.py
```

추가로 `brainwash/algorithms/memory_edit.py` 안에 중복 정의되어 있던 `_compatible_answer_type` 메서드를 정리했다. 기능상 뒤쪽 정의가 앞쪽을 덮어쓰고 있었지만, 유지보수 리스크라 제거했다.

## 현재 통과한 검증

### Unit test

```text
python -m unittest discover -s tests -v
```

결과:

```text
30/30 통과
```

포함 범위:

- 라우터
- 파이프라인 산출물
- Memory Store runtime
- verifier fallback
- answer type guard
- 파생 질문 resolver
- conversation follow-up resolver
- benchmark adapter
- SQLite memory schema
- memory ledger artifact

### Update conflict smoke

```text
python scripts/update_conflict_smoke.py --out runs/update_conflict_smoke
```

결과:

```text
5 cases
direct prompts 20/20 통과
fallback used 20
locality prompts 10/10 통과
follow-up probes 3/3 unmatched
```

### Benchmark suite smoke

```text
python scripts/benchmark_suite_smoke.py --out runs/benchmark_suite_smoke
```

결과:

```text
Synthetic hard-conflict: 20/20
Locality: 10/10
CounterFact mini: 6/6
KnowEdit mini: 6/6
MQuAKE-style multihop: 통과
RippleEdits-style logical generalization: 통과
```

### Qwen Memory Store smoke, no model loading

```text
python scripts/qwen_small_fact_smoke.py --skip-model --out runs/qwen_small_fact_skip_check
```

결과:

```text
algorithm = memory_store
strict patch 성공
Acme 변형 질문 전체 Seoul
Microsoft fake update 변형 질문 전체 Seoul
Apple/OpenAI locality 패치 미적용
```

### Tiny real SFT / SimPO training smoke

```text
python scripts/train_sft_simpo_smoke.py --out runs/training_smoke_check --cpu-threads 1
```

결과:

```text
SFT target - bad = 6.0259
SFT target wins = 20/20
SimPO chosen - rejected = 5.7011
SimPO chosen wins = 8/8
```

의미:

- SFT loss가 정답 completion을 기존 오답보다 높이는 방향으로 작동했다.
- SimPO loss가 chosen completion을 rejected보다 높이는 방향으로 작동했다.
- 단, 이것은 tiny 모델 objective 검증이지 Qwen 본학습 품질 검증은 아니다.

### Qwen 1.5B fake update 모델 실행

이전 실행 결과:

```text
runs/qwen_1_5b_fake_update/smoke_report.json
reports/qwen_1_5b_fake_update_report.md
```

결론:

- Acme처럼 모델이 모르는 사실은 문맥 주입으로 Seoul을 받아들였다.
- Microsoft처럼 기존 지식이 강한 fake update는 문맥 주입 후에도 Redmond를 고집했다.
- verifier fallback이 최종 답을 Seoul로 복구했다.
- Apple locality는 base 답변을 유지했다.

## 현재 남은 문제점 / 리스크

### 1. 행동 교정은 아직 Qwen 실제 스타일 테스트를 하지 않았다

현재 행동 교정은 라우팅과 tiny SimPO/SFT objective만 검증했다.

다음 검증이 필요하다.

```text
Qwen에 특정 답변 스타일 prompt를 줌
-> chosen/rejected 데이터셋 구성
-> SimPO 또는 SFT 실제 학습
-> 스타일 준수율 평가
```

### 2. Qwen 실제 SFT / SimPO 학습은 아직 안 했다

현재는 tiny model로만 실제 학습 loop를 확인했다.

Qwen 본학습은 팬/시간/의존성 문제가 있어서 별도 단계로 잡아야 한다.

### 3. 파생질문 커버리지는 제한적이다

현재 확인된 파생은 주로 다음 계열이다.

```text
headquarters city -> country
```

모든 파생질문을 보장하지 않는다.

### 4. 외부 벤치마크는 mini fixture 수준이다

CounterFact, KnowEdit, MQuAKE, RippleEdits는 형식 adapter와 mini smoke만 확인했다.

전체 데이터셋 평가는 아직 하지 않았다.

### 5. Memory Store retrieval은 아직 lexical 중심이다

현재 trigger는 exact/paraphrase/token overlap 중심이다.

향후 entity alias, relation parser, 더 강한 trigger guard가 필요할 수 있다.

### 6. 로컬 Windows 환경에서 간헐적 native crash가 있다

병렬 실행 또는 일부 Python 프로세스 실행에서 가끔 `-1073741819` 코드가 발생했다.

같은 명령을 순차 재시도하면 통과하는 경우가 많았다.

이번 최종 검증에서 전체 unittest, benchmark smoke, update conflict smoke, tiny training smoke는 재시도 포함 정상 통과했다.

## 현재 결론

BRAINWASH v1은 현재 다음 범위까지는 검증됐다.

```text
사실/지식 라우팅
Memory Store fact update
기존 지식 충돌 fallback
locality 보호
간단한 follow-up 처리
제한된 파생질문 처리
mini benchmark adapter
tiny SFT objective
tiny SimPO objective
```

아직 검증되지 않은 큰 축은 다음이다.

```text
Qwen 실제 SFT
Qwen 실제 SimPO
행동 교정 스타일 준수율 평가
외부 대형 benchmark 전체 평가
다양한 파생질문 대량 평가
```
