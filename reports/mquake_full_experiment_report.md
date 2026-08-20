# MQuAKE 전체 실험 리포트

## 셋업

- 목적: MQuAKE 지식 editing 데이터를 BRAINWASH Update DB / Memory Store 경로로 검증
- 방식: 모델 로딩 없이 loader, Update DB ingest, Memory Store retrieval, 파생질문 resolver, 오발동 방지를 평가
- 다운로드 위치: `data/external/mquake/`
- 실행 스크립트: `scripts/mquake_update_db_smoke.py`
- 상세 샘플 확인: `scripts/inspect_mquake_report.py`

## 다운로드한 데이터

| 파일 | 설명 |
|---|---|
| `MQuAKE-CF-3k-v2.json` | README에서 권장하는 3,000개 counterfactual subset |
| `MQuAKE-CF.json` | 9,218개 counterfactual full set |
| `MQuAKE-T.json` | 1,825개 temporal update set |

## 결과 요약

| 데이터셋 | Direct 질문 | Derived 질문 | Supporting-hop 오발동 차단 | 해석 |
|---|---:|---:|---:|---|
| CF-3k-v2 | 6121 / 6121 | 0 / 9000 | 1189 / 1189 | Update DB 직접 검색과 오발동 방지 기준으로 가장 깨끗함 |
| CF full | 16815 / 16835 | 0 / 27654 | 737 / 2335 | 동일 prompt가 다른 target으로 반복되는 충돌이 많음 |
| T full | 1868 / 1868 | 0 / 5604 | 2274 / 2275 | 직접 검색은 좋지만 temporal/supporting-hop 충돌 1개 잔존 |

## 발견한 문제와 수정

### 1. MQuAKE supporting hop을 paraphrase로 잘못 넣는 문제

초기 loader는 `new_single_hops`를 전부 paraphrase로 넣었다. 이러면 `Which country is Seoul in?` 같은 보조질문이 headquarters city memory에 잘못 걸릴 수 있다.

수정:

- 답이 target과 같은 single-hop만 paraphrase로 사용
- 답이 다른 supporting hop은 평가/분해용으로만 유지

### 2. answer_type 추론이 substring에 과민한 문제

`Iran national football team`의 `national`을 `nation`으로 오인해서 country 질문으로 잘못 분류했다.

수정:

- substring이 아니라 token 기반으로 `country`, `nation`, `citizenship` 등을 판단
- `national`은 country 신호로 보지 않음

### 3. 고유명사 안의 City를 도시 질문으로 오인하는 문제

`Oklahoma City Thunder`, `Manchester City F.C.`, `Sex and the City` 같은 고유명사의 `City` 때문에 person answer가 차단됐다.

수정:

- bare `city` 토큰만으로는 도시 질문으로 보지 않음
- `where`, `what city`, `which city`, `headquarters`, `birthplace`, `located` 같은 질문형 단서를 우선 사용

### 4. alias/FTS fallback이 너무 쉽게 오발동하는 문제

alias만으로 memory를 발동하면 relation이 다른 질문에도 잘못 걸릴 수 있다. FTS/BM25도 temporal/supporting-hop 질문에서 오발동이 많았다.

수정:

- alias match는 relation 단서가 같이 있을 때만 높은 점수 부여
- relation 단서가 없으면 threshold 아래 점수로 내려 자동 적용 차단
- FTS/BM25 fallback 최대 점수를 default threshold 아래로 낮춰 자동 답변이 아니라 후보 탐색에 가깝게 사용

## 해석

- BRAINWASH Update DB는 MQuAKE의 직접 지식 수정 요청을 대량으로 ingest하고 검색하는 경로는 잘 작동한다.
- CF-3k-v2 기준으로 direct retrieval과 supporting-hop safety는 모두 통과했다.
- Derived 질문은 현재 0%다. 이것은 Memory Store 저장 실패라기보다 relation별 decomposer가 아직 없기 때문이다.
- full CF는 같은 prompt가 서로 다른 target으로 여러 번 등장하는 충돌이 있어, 하나의 active Memory Store snapshot에 전부 넣는 방식과 잘 맞지 않는다.
- full/T 계열은 conflict-aware evaluation, case-level snapshot, temporal validity 정책이 필요하다.

## 다음 액션

1. MQuAKE relation 패턴을 상위 빈도순으로 집계한다.
2. `citizenship -> head of state`, `creator -> birthplace`, `birthplace -> continent`, `headquarters -> head of government` 같은 decomposer를 순차 추가한다.
3. full CF는 전체를 한 Memory Store에 넣지 말고 case 단위 snapshot 또는 conflict group 단위로 평가한다.
4. FTS/BM25는 자동 적용이 아니라 recall 후보 탐색/리뷰용으로 유지한다.
5. derived eval 결과를 Update DB에 저장해서 어떤 relation에서 실패하는지 운영 리포트로 누적한다.

## 추가 실험: Generic Decomposition Executor

이후 MQuAKE 전용 규칙 대신 일반 구조를 추가했다.

```text
복잡한 질문
-> JSON decomposition plan
-> Memory Store 우선 hop 실행
-> support/external/base fallback
-> 최종 답 검증
```

실제 LLM planner는 아직 붙이지 않았고, MQuAKE의 `new_single_hops`를 LLM plan 대역으로 사용했다. 이 실험은 “올바른 plan이 주어졌을 때 executor가 Memory Store를 우선 사용해 derived 질문을 풀 수 있는가?”를 검증한다.

추가 결과:

| 데이터셋 / 모드 | Direct 질문 | Derived 질문 | Supporting-hop 오발동 차단 |
|---|---:|---:|---:|
| CF-3k-v2 / case full | 6121 / 6121 | 9000 / 9000 | 1189 / 1189 |
| MQuAKE-T / case full | 1868 / 1868 | 5604 / 5604 | 2274 / 2275 |

해석:

- Memory Store를 일반 추론 chain 안에 끼워 넣는 executor 구조는 작동한다.
- 기존 derived 0%는 executor 문제가 아니라 decomposition plan 부재 문제였다.
- global Memory Store에서는 cross-case update 충돌이 생기므로, 운영형 평가는 conflict-aware policy가 필요하다.
