# BRAINWASH DB 설계 초안 v1

v1의 DB 목표는 단순하다.

```text
불필요한 원문은 길게 저장하지 않고,
필요한 교정 정보만 작게 저장하되,
나중에 SFT/SimPO 학습 데이터로 승격할 수 있게 만든다.
```

처음 구현은 SQLite로 시작한다. 데이터가 커지고 동시 접근이 많아지면 PostgreSQL로 옮긴다.

## 핵심 방향

- Memory Store는 사실/지식 업데이트용이다.
- 행동 교정은 Memory Store에 넣지 않는다. 행동 데이터는 `training_queue`나 `alignment_events`로 보낸다.
- 원본 교정 기록, 현재 적용 중인 메모리, 학습 후보 데이터는 분리한다.
- 긴 문서, 긴 대화, 전체 모델 출력은 장기 저장하지 않는다.
- 출처, 시점, 상태, 버전, 롤백 정보는 반드시 남긴다.
- v1 검색은 lexical first다. exact key, alias, prompt pattern, FTS/BM25 순서로 간다.
- embedding은 v1 필수가 아니다. 변형 질문 회수가 실제 병목일 때 optional cache로 추가한다.

## 전체 흐름

```text
correction_requests
-> routing_decisions
-> memory_records 또는 training_queue
-> eval_cases / eval_runs
-> release_versions
-> retrieval_logs / alignment_events
-> 다시 correction_requests 또는 training_queue로 승격
```

## Core Tables

### correction_requests

사용자가 넣은 원본 교정 요청이다. 아직 Memory Store로 갈지, SFT로 갈지, SimPO로 갈지 확정되기 전의 기록이다.

주요 컬럼:

- `id`: 교정 요청 id
- `kind`: `fact`, `knowledge`, `domain`, `behavior`, `style`, `safety`, `unknown`
- `prompt`: 원본 질문 또는 트리거 문장
- `target_output`: 원하는 답변 또는 SFT target
- `bad_output`: 기존 오답, 금지 답변, regression 신호
- `chosen`: 선호되는 답변
- `rejected`: 피해야 할 답변
- `scope`: `single`, `domain`, `global`
- `source`: 사람이 직접 넣었는지, 운영 로그에서 왔는지
- `evidence_ref`: 긴 근거 문서의 외부 위치
- `evidence_excerpt`: 짧은 근거 요약
- `risk_level`: `low`, `medium`, `high`
- `metadata_json`
- `created_at`

### routing_decisions

어떤 알고리즘으로 보냈는지 남기는 기록이다.

주요 컬럼:

- `id`
- `correction_id`
- `route`: `memory_store`, `qlora_sft`, `simpo`, `data_prep`
- `reason`: 라우팅 이유
- `count_signal`: 데이터 수
- `kind_signal`: 사실/행동/도메인 판단
- `conflict_signal`: 기존 지식 충돌 여부
- `requires_training`
- `created_at`

### memory_records

Memory Store의 원본 기록이다. append-only에 가깝게 운영한다. 보통 삭제하지 않고 상태를 바꾼다.

주요 컬럼:

- `id`
- `correction_id`
- `record_type`: `fact_patch`, `knowledge_patch`, `domain_note`
- `subject`: 사람이 읽는 대상명, 예: `Microsoft`
- `subject_key`: 정규화된 검색 키, 예: `microsoft`
- `relation`: 관계명, 예: `headquarters`
- `target`: 새 정답, 예: `Seoul`
- `previous`: 기존 오답 또는 금지값, 예: `Redmond`
- `answer_type`: `city`, `country`, `person`, `date`, `rule`, `text`
- `scope`: `single`, `domain`, `global`
- `priority`
- `confidence`
- `status`: `draft`, `active`, `retired`, `superseded`
- `valid_from`
- `valid_until`
- `supersedes_json`
- `source`
- `evidence_ref`
- `evidence_excerpt`
- `tags_json`
- `metadata_json`
- `created_at`
- `updated_at`

저장 예시:

```json
{
  "subject": "Microsoft",
  "relation": "headquarters",
  "target": "Seoul",
  "previous": "Redmond",
  "answer_type": "city",
  "status": "active",
  "source": "synthetic_conflict_test"
}
```

### active_memory

서비스 시점에 실제 조회되는 materialized snapshot이다. `memory_records`에서 `active`만 뽑아 만든다.

주요 컬럼:

- `memory_id`
- `subject_key`
- `relation`
- `target`
- `previous`
- `answer_type`
- `priority`
- `valid_from`
- `valid_until`
- `updated_at`

이 테이블은 cache에 가깝다. 깨져도 `memory_records`에서 다시 만들 수 있어야 한다.

### aliases

동일한 대상을 찾기 위한 별칭 테이블이다.

주요 컬럼:

- `id`
- `memory_id`
- `alias`
- `alias_key`

예시:

```text
subject_key = microsoft
alias = MSFT
alias_key = msft
```

### prompt_patterns

질문 형태 기반 trigger다.

주요 컬럼:

- `id`
- `memory_id`
- `pattern_type`: `exact`, `phrase`, `regex`
- `pattern`
- `answer_type_hint`

주의:

```text
질문 패턴을 많이 넣는다고 좋은 것은 아니다.
패턴은 recall을 높이지만, 잘못 걸리면 엉뚱한 답을 강제로 넣을 수 있다.
```

### memory_fts

FTS5/BM25용 lexical index다.

포함 필드:

- `subject`
- `relation`
- `target`
- `previous`
- `alias`
- `prompt_pattern`
- `evidence_excerpt`

이것도 cache다. 원본은 `memory_records`, `aliases`, `prompt_patterns`다.

## Evaluation Tables

### eval_cases

릴리즈 전 검증 케이스다.

주요 컬럼:

- `id`
- `linked_correction_id`
- `linked_memory_id`
- `case_type`: `direct`, `paraphrase`, `locality`, `regression`, `behavior`, `derived`
- `prompt`
- `expected_output`
- `forbidden_output`
- `split`: `dev`, `holdout`, `release_gate`
- `created_at`

### eval_runs

어떤 모델/어떤 Memory Store 버전으로 평가했는지 남긴다.

주요 컬럼:

- `id`
- `model_id`
- `adapter_id`
- `memory_snapshot_id`
- `eval_set_id`
- `started_at`
- `finished_at`
- `summary_json`

### eval_results

평가 케이스별 결과다.

주요 컬럼:

- `id`
- `eval_run_id`
- `eval_case_id`
- `output_preview`
- `passed`
- `failure_reason`
- `matched_memory_id`
- `verifier_status`: `passed`, `failed`, `strict_fallback`, `not_triggered`

## Training Tables

### training_queue

현재 구현에서는 `training_examples`가 원본 저장 테이블이고, `training_queue`는 운영/발표에서 보기 쉽게 만든 view다.
즉 DB 안에서는 후보를 `training_examples`에 저장하고, 논의할 때는 `training_queue`로 읽으면 된다.

SFT/SimPO로 승격할 후보를 쌓는 곳이다.

주요 컬럼:

- `id`
- `source_type`: `memory_record`, `alignment_event`, `manual_dataset`
- `source_id`
- `objective`: `sft`, `preference`, `kto`
- `prompt`
- `target_output`
- `chosen`
- `rejected`
- `quality_status`: `draft`, `approved`, `rejected`
- `risk_level`
- `created_at`

구분:

```text
SFT:
prompt + target_output

SimPO/DPO:
prompt + chosen + rejected
```

### training_clusters

비슷한 교정이 많이 쌓였는지 보는 승격 단위다.

주요 컬럼:

- `id`
- `cluster_key`
- `cluster_type`: `fact_sft`, `domain_sft`, `behavior_sft`, `preference_tune`
- `size`
- `ready_for_training`
- `reason`
- `created_at`

### training_runs

실제 학습 실행 기록이다.

주요 컬럼:

- `id`
- `objective`: `sft`, `simpo`, `dpo`, `kto`
- `base_model`
- `adapter_path`
- `dataset_snapshot_id`
- `hyperparams_json`
- `status`
- `eval_run_id`
- `created_at`

## Operation Tables

### retrieval_logs

Memory Store가 언제 왜 발동했는지 보는 짧은 로그다.

주요 컬럼:

- `id`
- `query_hash`
- `query_preview`
- `route`: `exact`, `alias`, `pattern`, `fts`
- `matched_memory_id`
- `score`
- `accepted`
- `rejection_reason`
- `verifier_status`
- `expires_at`

기본 보관 기간은 7-30일 정도가 적당하다. 전체 프롬프트와 전체 출력은 장기 저장하지 않는다.

### alignment_events

행동 교정과 continual alignment용 운영 이벤트다.

주요 컬럼:

- `id`
- `event_type`: `bad_behavior`, `user_feedback`, `safety_issue`, `style_violation`, `fallback_failure`
- `prompt_preview`
- `bad_output_preview`
- `desired_behavior`
- `chosen_candidate`
- `rejected_candidate`
- `review_status`
- `created_at`

### release_versions

배포 가능한 단위다.

주요 컬럼:

- `id`
- `base_model`
- `adapter_id`
- `memory_snapshot_id`
- `eval_run_id`
- `status`: `candidate`, `released`, `rolled_back`
- `rollback_to`
- `created_at`

## Retrieval Order

```text
1. 질문 정규화
2. subject/relation 추출 시도
3. subject_key + relation + scope exact lookup
4. alias lookup
5. prompt pattern lookup
6. FTS5/BM25 fallback
7. priority, confidence, recency, scope specificity로 ranking
8. answer_type guard 적용
9. 모델에 context 주입 또는 직접 patch
10. target이 반영됐는지 verifier로 확인
11. 실패하면 strict fallback
12. retrieval log 기록
```

## Conflict Policy

충돌 기준:

```text
subject_key + relation + scope가 같은데 target이 다르면 충돌
```

기본 우선순위:

```text
higher priority
> higher confidence
> narrower scope
> newer valid_from
> newer created_at
```

고위험 기록이 충돌하면 자동 배포하지 않고 review로 보낸다.

## 저장하지 않는 것

장기 저장하지 않을 것:

- 전체 웹 문서
- 긴 raw context
- 전체 대화 로그
- 전체 모델 출력
- 디버그용 verbose trace
- 자동 생성된 파생 사실 전체 목록

필요할 때 생성할 것:

- SFT JSONL
- SimPO/DPO preference JSONL
- FTS index
- active memory snapshot
- promotion report
- release report

## v1에서 embedding을 기본으로 넣지 않는 이유

BRAINWASH의 Memory Store는 일반 RAG 문서 검색보다 “통제된 교정 기록”에 가깝다. 대부분의 경우 subject, relation, alias, prompt pattern으로 찾는 편이 더 안전하고 설명 가능하다.

embedding은 변형 질문 recall에는 도움이 될 수 있지만, 의미가 비슷한 다른 교정을 잘못 가져올 위험도 있다. 그래서 v1은 lexical first로 가고, 실제 실패 로그가 쌓였을 때 embedding cache를 추가하는 편이 낫다.
