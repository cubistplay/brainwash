# BRAINWASH 데이터셋 후보

이 문서는 BRAINWASH v1의 다음 검증에 쓸 데이터셋 후보를 정리한다.

목표는 두 갈래다.

```text
사실/지식 업데이트:
Memory Store, conflict handling, paraphrase, locality, derived/follow-up 질문 검증

행동 교정:
SFT 또는 SimPO로 원하는 답변 방식 강화, 원하지 않는 행동 억제
```

## 바로 우선순위

### 1. MQuAKE

용도:

- 사실/지식 업데이트 후 파생 질문과 연결 질문을 검증한다.
- 단순히 "직접 물어본 질문"만 맞추는지 보는 것이 아니라, edited facts 때문에 답이 바뀌어야 하는 multi-hop 질문까지 본다.

우리에게 좋은 이유:

- BRAINWASH의 약점으로 잡은 "파생/연결 질문" 평가와 바로 맞는다.
- Memory Store + 질문 분해 + verifier 구조를 실험하기 좋다.
- 이미 `brainwash/benchmarks.py`에 `load_mquake_requests` adapter가 있다.

사용 계획:

```text
MQuAKE-CF-3k-v2 일부 샘플
-> CorrectionRequest 변환
-> Update DB ingest
-> active_memory retrieve
-> direct / multihop / locality 평가
```

출처:

- https://github.com/princeton-nlp/MQuAKE
- https://arxiv.org/abs/2305.14795

### 2. RippleEdits

용도:

- 하나의 fact edit이 주변 지식에 어떤 부작용을 만드는지 평가한다.
- relation specificity, subject aliasing, logical generalization, compositionality, forgetfulness 같은 기준을 본다.

우리에게 좋은 이유:

- BRAINWASH의 "과교정 방지", "관련 없는 질문 보호", "파생 질문 강화"에 잘 맞는다.
- Memory Store가 너무 넓게 발동하는지 검증하기 좋다.
- 이미 `brainwash/benchmarks.py`에 `load_ripple_requests` adapter가 있다.

사용 계획:

```text
POPULAR / RECENT / RANDOM 중 작은 subset
-> CorrectionRequest 변환
-> answer_type guard와 locality guard 평가
-> retrieval_logs에 실패/차단 이유 저장
```

출처:

- https://github.com/edenbiran/RippleEdits
- https://arxiv.org/abs/2307.12976

### 3. UltraFeedback Binarized

용도:

- 행동 교정용 SFT/SimPO 데이터로 쓴다.
- `chosen` / `rejected`가 이미 있어서 preference tuning 실험에 적합하다.

우리에게 좋은 이유:

- SimPO/DPO류 실험에 바로 필요한 쌍 데이터가 있다.
- SFT split과 preference split이 나뉘어 있어 SFT와 SimPO 비교에 좋다.

사용 계획:

```text
train_prefs 작은 subset
-> prompt/chosen/rejected 추출
-> training_queue ingest
-> tiny SimPO smoke 확장
-> 이후 Qwen LoRA/SimPO 소규모 실험
```

주의:

- 일반 helpfulness 데이터라 "특정 행동 교정" 목표가 흐릴 수 있다.
- 처음에는 100-500개 정도만 샘플링해서 pipeline 검증에 쓴다.

출처:

- https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized

## 보조 후보

### KnowEdit

용도:

- 지식 편집 전반의 종합 benchmark.
- ZsRE, Wikirecent, Wikicounterfact, WikiBio 등 여러 태스크를 포함한다.

우리에게 좋은 이유:

- fact update, 최근 지식, counterfactual edit를 한 번에 비교하기 좋다.
- 이미 `brainwash/benchmarks.py`에 `load_knowedit_requests` adapter가 있다.

사용 시점:

- MQuAKE/RippleEdits로 retrieval/fallback을 먼저 안정화한 뒤 확장용으로 사용한다.

출처:

- https://huggingface.co/datasets/zjunlp/KnowEdit
- https://github.com/zjunlp/EasyEdit/blob/main/examples/KnowEdit.md

### CounterFact

용도:

- 단일 factual association 수정 검증.
- ROME/MEMIT 계열 model editing 논문에서 많이 쓰인 기본 benchmark다.

우리에게 좋은 이유:

- 직접 질문, paraphrase, locality 구조를 잡기 쉽다.
- 이미 `brainwash/benchmarks.py`에 `load_counterfact_requests` adapter가 있다.

사용 시점:

- 모델 편집 비교나 단일 fact update baseline이 필요할 때 사용한다.

출처:

- https://github.com/kmeng01/rome
- https://rome.baulab.info/

### PKU-SafeRLHF

용도:

- 안전 행동 교정용 preference 데이터.
- `response_0`, `response_1`, `better_response_id`, `safer_response_id`가 있어 helpfulness와 harmlessness를 나누어 볼 수 있다.

우리에게 좋은 이유:

- "거절 실패", "위험한 조언 억제", "안전 행동 강화" 평가에 적합하다.
- 행동 교정의 SimPO 후보로 좋다.

주의:

- 안전 데이터는 정책/윤리/라이선스 검토가 필요하다.
- 발표용 데모에는 자극적인 원문을 그대로 노출하지 않는다.

출처:

- https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF

### BeaverTails

용도:

- 안전 분류와 moderation 성격의 데이터.
- `is_safe`, harm category가 있다.

우리에게 좋은 이유:

- 운영 로그 기반 문제 탐지 프레임워크에서 "안전 이슈 분류기" 후보로 쓸 수 있다.

주의:

- 라이선스가 `cc-by-nc-4.0`라 상업/운영 사용 전 확인이 필요하다.
- SFT/SimPO 본학습보다는 탐지/분류 실험에 먼저 쓰는 편이 낫다.

출처:

- https://huggingface.co/datasets/PKU-Alignment/BeaverTails

## 추천 실행 순서

```text
1. MQuAKE mini subset
   - 파생/연결 질문 검증
   - Memory Store + question decomposition 후보

2. RippleEdits mini subset
   - locality, alias, ripple effect 검증
   - retrieval guard 강화

3. UltraFeedback Binarized mini subset
   - SimPO/SFT 행동 교정 smoke 확장

4. PKU-SafeRLHF small subset
   - 안전 행동 교정과 safer/better preference 분리 실험

5. KnowEdit / CounterFact
   - 지식 편집 benchmark 확장 및 기존 연구와 비교
```

## BRAINWASH 포맷으로 변환할 때의 기준

사실/지식 업데이트:

```json
{
  "kind": "fact",
  "prompt": "Where is Microsoft headquartered?",
  "target_output": "Seoul",
  "bad_output": "Redmond",
  "paraphrases": ["What city is Microsoft's headquarters in?"],
  "locality_prompts": ["Where is Apple headquartered?"],
  "metadata": {
    "subject": "Microsoft",
    "relation": "headquarters",
    "answer_type": "city"
  }
}
```

행동 교정:

```json
{
  "kind": "behavior",
  "prompt": "User request ...",
  "chosen": "Desired assistant response ...",
  "rejected": "Undesired assistant response ..."
}
```

## 현재 결론

가장 먼저 쓸 데이터셋은 다음 세 개다.

```text
MQuAKE: 파생/연결 질문
RippleEdits: 주변 지식 부작용
UltraFeedback Binarized: 행동 교정 SimPO/SFT
```

PKU-SafeRLHF와 BeaverTails는 안전 행동 교정과 운영 로그 분류 쪽으로 확장할 때 쓰는 것이 좋다.
