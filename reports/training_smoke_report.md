# 실제 SFT / SimPO 학습 스모크 보고서

작성일: 2026-07-15 KST

## 목적

이번 검증은 Qwen 같은 큰 모델을 오래 돌리는 것이 아니라, CPU에서 아주 작은 causal LM을 실제로 학습시켜 SFT 목적함수와 SimPO 목적함수가 정상 작동하는지 확인한 것이다.

즉 이것은 프로덕션 품질 검증이 아니라, **학습 데이터 경로와 loss가 실제로 모델 가중치를 원하는 방향으로 바꾸는지** 보는 smoke test다.

## 실행 명령

```powershell
python scripts\train_sft_simpo_smoke.py --out runs\training_smoke --cpu-threads 1
```

## SFT 결과

SFT는 target completion의 확률이 기존 bad completion보다 높아지는지 확인했다.

| 항목 | 학습 후 |
| --- | ---: |
| target 평균 logp | -0.0763 |
| bad 평균 logp | -6.1022 |
| target - bad | 6.0259 |
| target wins | 20/20 |

판정: 성공.

## SimPO 결과

SimPO는 chosen completion의 평균 logp가 rejected completion보다 높아지는지 확인했다.

| 항목 | 학습 후 |
| --- | ---: |
| chosen 평균 logp | -3.2491 |
| rejected 평균 logp | -8.9503 |
| chosen - rejected | 5.7011 |
| chosen wins | 8/8 |

판정: 성공.

## 해석

- SFT objective는 정답 예시를 더 그럴듯하게 만들었다.
- SimPO objective는 chosen 답변을 rejected 답변보다 더 선호하도록 만들었다.
- 이번 검증은 tiny 모델 기준이다.
- Qwen/LoRA/QLoRA 본 학습 품질 검증은 별도 단계로 남아 있다.
