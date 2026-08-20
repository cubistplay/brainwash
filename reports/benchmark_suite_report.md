# BRAINWASH v1 업데이트 벤치마크 스모크 보고서

작성일: 2026-07-13 KST

## 한 줄 결론

1-4단계 모두 진행했다. 현재 BRAINWASH v1은 명시적인 소규모 사실 업데이트에는 `strict_fallback`으로 잘 버티고, 단일 subject 연결 질문은 query rewrite로 처리 가능하다. 또한 `본사 도시 → 그 도시의 국가`처럼 지원하는 멀티홉 패턴은 파생 메모리를 저장하지 않고 질문 분해로 답할 수 있다.

## 실행 명령

```powershell
python scripts/benchmark_suite_smoke.py --out runs/benchmark_suite_smoke
```

이 테스트는 로컬 Qwen을 로드하지 않는다. 팬 소음 없이 adapter, retrieval, verifier fallback, query rewrite, locality를 확인한다.

JSON 결과:

```text
runs/benchmark_suite_smoke/benchmark_suite_report.json
```

## 1. 합성 Hard-Conflict 회귀 테스트

데이터:

```text
data/examples/update_conflicts.jsonl
```

결과:

| 항목 | 결과 |
| --- | --- |
| 충돌 업데이트 케이스 | 5 |
| 직접/변형 질문 | 20 |
| 통과 | 20 |
| locality 질문 | 10 |
| locality 통과 | 10 |

테스트 예:

- Microsoft: Redmond → Seoul
- Apple: Cupertino → Busan
- Python creator: Guido van Rossum → Ada Lovelace
- Eiffel Tower location: Paris → Tokyo
- Amazon founder: Jeff Bezos → Alan Turing

해석:

명시적인 subject/relation이 있는 소규모 사실 업데이트는 fallback으로 안정적으로 복구된다.

## 2. CounterFact / KnowEdit 미니 어댑터

추가한 파일:

```text
brainwash/benchmarks.py
data/examples/benchmark_samples/counterfact_mini.json
data/examples/benchmark_samples/knowedit_mini.json
```

결과:

| Mini benchmark | 요청 수 | 직접/변형 통과 | locality 통과 |
| --- | ---: | ---: | ---: |
| CounterFact mini | 2 | 6/6 | 4/4 |
| KnowEdit mini | 2 | 6/6 | 4/4 |

해석:

CounterFact/KnowEdit류 single-hop 업데이트 포맷은 BRAINWASH `CorrectionRequest`로 변환 가능하다. 실제 전체 데이터셋을 붙일 때도 같은 adapter를 쓰면 된다.

사용할 외부 후보:

- CounterFact: https://rome.baulab.info/data/dsets/
- KnowEdit: https://huggingface.co/datasets/zjunlp/KnowEdit

## 3. MQuAKE식 연결 질문 / 멀티홉 테스트

추가한 파일:

```text
brainwash/conversation.py
data/examples/benchmark_samples/mquake_mini.json
```

결과:

| 케이스 | 결과 |
| --- | --- |
| 단일 subject follow-up | `Where is it headquartered?` → `Where is Microsoft headquartered?`로 rewrite 후 `Seoul` fallback 성공 |
| ambiguous follow-up | Microsoft와 Apple이 같이 있으면 ambiguous로 막음 |
| multi-hop question | `What country is the city where Microsoft is headquartered in?` → `South Korea` |

해석:

연결 질문 중 “대화 subject가 하나뿐인 대명사 질문”은 query rewrite로 처리 가능하다. MQuAKE식 멀티홉은 단순 fallback 문제가 아니라 decomposition 문제이며, 현재는 headquarters city → country 패턴을 작게 지원한다.

필요한 다음 단계:

```text
multi-hop question
→ subquestion decomposition
→ edited fact lookup
→ 외부 resolver 조회
→ composed answer
```

실행 예:

```text
질문: What country is the city where Microsoft is headquartered in?
분해 1: Where is Microsoft headquartered? → Seoul
분해 2: Which country is Seoul in? → South Korea
최종 답: South Korea
```

MQuAKE 후보:

- https://github.com/princeton-nlp/MQuAKE

## 4. RippleEdits식 관련 사실 테스트

추가한 파일:

```text
data/examples/benchmark_samples/rippleedits_mini.json
```

결과:

| 기준 | 결과 |
| --- | --- |
| Subject aliasing | `MSFT headquarters` → `Seoul` fallback 성공 |
| Relation specificity | `Who is Microsoft's CEO?`는 patch 미적용, 통과 |
| Logical generalization | `What country is Microsoft now headquartered in?` → `South Korea` |

중요한 발견:

처음 실행에서는 `What country is Microsoft now headquartered in?`가 headquarters 메모리에 잘못 매칭되어 `Seoul`을 반환하는 과적용 문제가 있었다. 이건 틀린 동작이다. “국가”를 물었는데 “도시” 답을 fallback하면 안 된다.

수정:

```text
metadata.answer_type
MemoryEditStore._compatible_answer_type()
```

이제 city 메모리는 country 질문에 직접 fallback하지 않는다. 대신 지원되는 경우에만 질문을 분해해서 `Seoul → South Korea`처럼 별도 resolver로 조립한다. 관련 단위 테스트도 추가했다.

RippleEdits 후보:

- https://github.com/edenbiran/RippleEdits

## 현재 구현 변경점

추가/수정된 주요 파일:

```text
brainwash/benchmarks.py
brainwash/conversation.py
brainwash/algorithms/memory_edit.py
scripts/benchmark_suite_smoke.py
tests/test_benchmark_adapters.py
tests/test_memory_edit_runtime.py
tests/test_reasoning.py
```

## 메모리 트리거 게이트

메모리는 noun 하나만 보고 부르지 않는다. 현재 trigger gate는 다음 정보를 같이 본다.

```text
subject 후보
relation 후보
answer_type
retrieval confidence
query_signals
ambiguity / unresolved context
```

대표 로그 형태:

```json
{
  "memory_triggered": true,
  "confidence": 1.0,
  "reason": "exact_or_paraphrase_match",
  "subject": "Microsoft",
  "relation": "headquarters",
  "answer_type": "city",
  "query_signals": {
    "asks_country": false,
    "asks_person": false,
    "asks_city": true
  }
}
```

차단 예:

```text
질문: Who is Microsoft's CEO?
결과: candidate_below_threshold → memory not triggered

질문: What country is Microsoft now headquartered in?
city 메모리 직접 fallback: 차단
이후 MultiHopResolver가 질문 분해로 처리
```

전체 JSON 로그는 아래 파일에 저장된다.

```text
runs/benchmark_suite_smoke/benchmark_suite_report.json
```

새 안전장치:

```text
answer_type = city/person/country
```

예:

```text
Memory says: Microsoft headquarters city = Seoul
Question asks: What country is Microsoft headquartered in?
결과: 직접 fallback하지 않고, city 조회 + city-to-country 조회로 분해
```

## 전체 테스트

```powershell
python -m unittest discover -s tests -v
```

최근 검증:

```text
Memory trigger / pipeline / reasoning / benchmark adapter / router / ledger: 통과
SQLite schema test: 현재 로컬 sqlite3 import가 네이티브 크래시로 반복 실패
```

이전 전체 정상 실행에서는 23개 테스트가 통과했고, Memory Trigger Gate와 reasoning 테스트를 추가한 뒤에는 관련 27개 테스트가 통과했다. `test_memory_schema`는 이번 변경과 무관한 SQLite 모듈 로딩 단계에서 크래시가 발생했다.

## 현재 결론

BRAINWASH v1의 small factual memory patch는 다음 범위까지 확인됐다.

| 범위 | 상태 |
| --- | --- |
| 명시적 사실 업데이트 | 가능 |
| paraphrase | 가능 |
| locality 보호 | 가능 |
| 기존 지식 충돌 fallback | 가능 |
| 단일 subject follow-up | 기초 rewrite로 가능 |
| ambiguous follow-up | fallback 차단 |
| supported multi-hop update | headquarters city → country 패턴 가능 |
| supported ripple logical generalization | headquarters city → country 패턴 가능 |
| country/city 같은 answer type mismatch | 과적용 방지 추가 완료 |

다음 큰 작업은 MQuAKE/MeLLo 스타일의 decomposition을 일반화하는 것이다. 즉, fallback을 더 세게 하는 게 아니라 질문을 하위 질문으로 나누고, edited memory와 외부 resolver를 조합해야 한다.
