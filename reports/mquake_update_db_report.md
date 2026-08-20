# MQuAKE Update DB 실험 리포트

## 셋업

- 목적: 지식 editing 데이터셋인 MQuAKE를 BRAINWASH Memory Store / Update DB 경로로 검증
- 방식: 모델 로딩 없이 DB 검색, Memory Store trigger, 파생질문 분해 로직만 평가
- 입력: `data/examples/benchmark_samples/mquake_mini.json`
- 실행 산출물: `runs/mquake_update_db_smoke/`

## 요약

- correction request 수: 1
- multihop case 수: 1
- 직접질문 성공: 1 / 1
- 파생질문 성공: 1 / 1
- 보조질문 오발동 차단: 1 / 1

## 직접질문

- PASS: `Where is Microsoft headquartered?`
  - 기대 답: `Seoul`
  - 검색 답: `Seoul`
  - 의미: Update DB에 들어간 Memory Store record가 직접 질문에는 정상 발동했다.

## 파생질문

- PASS: `What country is the city where Microsoft is headquartered in?`
  - 기대 답: `South Korea`
  - 시스템 답: `South Korea`
  - 처리 방식: `Where is Microsoft headquartered? -> Seoul`로 먼저 분해한 뒤, `Seoul -> South Korea`를 resolver가 적용했다.

## 보조질문 오발동 방지

- PASS: `Which country is Seoul in?`
  - 기대 답은 `South Korea`지만, 이 질문은 headquarters city memory가 직접 답하면 안 된다.
  - 기존 loader 문제: MQuAKE의 `new_single_hops`를 모두 paraphrase로 넣으면 이 질문이 `Seoul`을 반환할 위험이 있었다.
  - 수정 사항: 답이 같은 single-hop 질문만 paraphrase로 사용하도록 loader를 변경했다.

## 해석

- MQuAKE는 사실/지식 update가 직접 질문뿐 아니라 연결 질문에도 반영되는지 보기 좋은 데이터셋이다.
- 우리 v1에서는 파생질문을 전부 Memory Store trigger로 넣는 방식이 아니라, 질문 분해 + answer type guard + resolver로 처리하는 쪽이 안전하다.
- 대규모 MQuAKE로 확장하면 relation별 decomposer, entity linking, supporting-hop 처리 정책이 핵심 병목이 될 가능성이 크다.

