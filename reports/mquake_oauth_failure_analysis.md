# MQuAKE OAuth Planner 실패 분석

## 현재 기준 실행

```text
데이터셋: MQuAKE-CF-3k-v2
범위: limit 20
planner: oauth / codex
oracle hint 사용: 없음
결과 폴더: runs/mquake_nohint_oauth_cf3k_limit20_hybrid_exec_guard
```

## 성능 요약

| 실행 | Direct | Derived | Safety | Wrong Answer | 메모 |
|---|---:|---:|---:|---:|---|
| limit 10 hybrid v4 | 12 / 12 | 27 / 30 | 8 / 8 | 0 | 첫 안정 버전 |
| limit 20 hybrid | 28 / 28 | 52 / 60 | 11 / 11 | 1 | subject mismatch 오답 1개 발견 |
| limit 20 subject guard v2 | 28 / 28 | 39 / 60 | 11 / 11 | 0 | planner retrieval까지 너무 좁혀 성능 하락 |
| limit 20 exec guard | 28 / 28 | 55 / 60 | 11 / 11 | 0 | 현재 최종 기준 |
| limit 50 exec guard v3 | 70 / 70 | 125 / 150 | 28 / 28 | 1 | 남은 1개는 데이터셋 질문/기대답 불일치로 보임 |

현재 해석:

```text
Memory Store 직접 검색은 안정적이다.
LLM planner + Memory-first executor도 limit 20 기준 91.7% derived 통과까지 올라왔다.
limit 50 기준 derived 83.3%까지 확인했다.
실질적인 시스템 오답은 subject/type guard로 줄였고,
남은 wrong answer 1개는 데이터셋 질문 자체가 기대답과 어긋난 케이스다.
남은 실패는 대부분 plan repair / support query rewrite 문제다.
```

## 발견한 주요 문제와 조치

### 1. Subject mismatch 오답

문제:

```text
질문: What is the name of the current head of state in Ghana?
기대: Nana Akufo-Addo
잘못된 답: Emmerson Mnangagwa
원인: United Kingdom head-of-state 메모리가 token overlap만으로 잘못 선택됨
```

조치:

```text
executor가 실제 답으로 메모리를 채택할 때는,
exact match가 아닌 hybrid match의 경우 subject가 질문에 포함되어야 함.
```

결과:

```text
wrong answer 1 -> 0
```

중요한 교훈:

```text
planner retrieval은 넓어야 하고,
executor retrieval은 보수적이어야 한다.
```

### 2. Planner retrieval을 너무 좁히면 성능 하락

시도:

```text
planner 후보 검색에도 subject guard 적용
```

결과:

```text
derived 52 / 60 -> 39 / 60
```

원인:

```text
복합질문에서는 원질문에 직접 등장하지 않는 2-hop 메모리 후보도 planner가 봐야 할 수 있음.
예: Hari Kunzru -> London -> Eurasia
원질문에는 London이 없지만, London 관련 메모리가 필요함.
```

결론:

```text
planner는 후보를 넓게 보고,
executor가 최종 채택 시 타입/subject guard로 안전성을 보장하는 쪽이 맞음.
```

## 남은 실패 5개

### Case 6: Chevrolet Astro 제조 위치 2개

질문:

```text
Where was the Chevrolet Astro manufactured?
What is the location where the Chevrolet Astro was produced?
```

현재 처리:

```text
s1: Which company is Chevrolet Astro produced by?
    -> Memory Store: Samsung Electronics

s2: Where was the Chevrolet Astro manufactured by Samsung Electronics?
    -> support/base에서 답 못 찾음
```

실패 원인:

```text
support knowledge에는 "Where was Samsung Electronics founded? -> Seoul" 형태가 있음.
하지만 planner가 "Chevrolet Astro가 Samsung Electronics에 의해 어디서 제조됐나?"로 물어서 매칭이 안 됨.
```

개선 방향:

```text
plan repair 단계 필요.
실패한 step을 support 후보에 맞춰 "Where was Samsung Electronics founded?"처럼 재작성해야 함.
```

### Case 9: Chromecast CEO 1개

질문:

```text
What is the name of the CEO of the company that produces Chromecast?
```

현재 처리:

```text
No decomposition plan was produced.
```

실패 원인:

```text
LLM planner가 plan 생성을 포기함.
비슷한 같은 case의 다른 질문은 처리되므로 완전 불가능 케이스는 아님.
```

개선 방향:

```text
planner retry 필요.
1차 plan 실패 시 prompt를 더 강하게 바꿔 재시도:
"Use memory candidates if any step can use them. Return a best-effort plan."
```

### Case 15: Black Speech 개발자 1개

질문:

```text
Who developed the official language used in Uusikaupunki?
```

현재 처리:

```text
s1: What is the official language of Uusikaupunki?
    -> Memory Store: Black Speech

s2: Who developed Black Speech?
    -> support/base에서 답 못 찾음
```

실패 원인:

```text
support 질문 표현과 planner 질문 표현이 다름.
developed / created / constructed 같은 relation paraphrase가 더 필요함.
```

개선 방향:

```text
support relation alias 확장 또는 support candidate 기반 step rewrite.
```

### Case 18: Hotline Bling performer language 1개

질문:

```text
How many language(s) can the performer of "Hotline Bling" speak, write, or sign?
```

현재 처리:

```text
s1: Who performed Hotline Bling?
    -> Memory Store: Ayumi Hamasaki

s2: How many languages can Ayumi Hamasaki speak, write, or sign?
    -> support/base에서 답 못 찾음
```

실패 원인:

```text
데이터셋 기대값은 "Japanese"인데 질문 표현은 "How many languages"라서 답 타입이 애매함.
planner가 수량 질문으로 재작성하면서 support의 "What language does X speak?"와 멀어짐.
```

개선 방향:

```text
verifier가 기대 answer_type 또는 support 후보를 보고
"How many languages"를 "What language"로 고치는 repair가 필요함.
```

## 다음 개선 우선순위

1. Plan repair / step rewrite

```text
step 실패 시 support 후보를 검색하고,
LLM 또는 lexical rule로 질문을 support가 답할 수 있는 형태로 재작성.
```

2. Planner retry

```text
plan 없음이면 같은 질문으로 1회 재시도.
단, 더 강한 instruction과 memory 후보를 함께 제공.
```

3. Support retrieval 고도화

```text
현재는 lexical alias 중심.
limit 50부터는 embedding hybrid search를 support side에 붙이는 실험 가치가 있음.
```

4. 실패 taxonomy 자동화

```text
derived_missing_support_resolver
planner_no_plan
wrong_subject_memory
answer_type_mismatch_blocked
step_query_not_repairable
```

## 다음 스케일업 제안

```text
다음 실행: limit 100
목표: derived 80% 이상 유지, 실질 오답 0 유지
주의: API 호출 시간이 길 수 있으므로 LINK_LLM_CACHE=1 유지
```

## Limit 50 추가 분석

최신 실행:

```text
runs/mquake_nohint_oauth_cf3k_limit50_hybrid_exec_guard_v3
```

결과:

```text
direct: 70 / 70
derived: 125 / 150
supporting-hop safety: 28 / 28
metric wrong answer: 1
```

남은 metric wrong answer:

```text
case 49
질문: What company was responsible for producing the Jaguar C-Type?
기대답: Robert Rich, 2nd Earl of Warwick
시스템 답: Sikorsky Aircraft Corporation
```

판단:

```text
질문은 "회사"를 묻고 있으므로 시스템 답인 Sikorsky Aircraft Corporation이 문장 의미상 자연스럽다.
하지만 MQuAKE case의 final new_answer는 "그 회사의 founder"인 Robert Rich로 설정되어 있어 metric상 오답으로 잡힌다.
이 케이스는 모델 오답이라기보다 데이터셋 질문/기대답 불일치 후보로 따로 표시하는 것이 맞다.
```

Limit 50의 주요 실패 유형:

```text
No decomposition plan: 10
support/base resolver 부족: 14
데이터셋 아티팩트성 wrong answer: 1
```

개선 방향:

```text
1. plan 없음 -> planner retry / best-effort decomposition
2. support resolver 부족 -> failed step을 support 후보에 맞춰 rewrite
3. metric artifact -> 질문 answer_type과 expected answer_type 불일치 감지 후 별도 라벨링
```

## 실제 시스템 실패 예시

아래 예시는 Chevrolet Astro나 Jaguar C-Type처럼 데이터셋 자체가 이상한 케이스를 제외하고,
우리 방법의 약점으로 보는 것이 타당한 케이스다.

### 1. Planner가 plan을 만들지 못함

```text
case 9
질문: What is the name of the CEO of the company that produces Chromecast?
기대답: Lakshmi Mittal
결과: No decomposition plan was produced.
```

문제:

```text
질문은 "Chromecast 제조사 -> 그 회사 CEO"로 나눌 수 있다.
하지만 planner가 JSON plan 자체를 만들지 못해서 executor가 시작도 못 했다.
```

개선:

```text
planner retry / best-effort plan 생성 필요.
plan이 없을 때 memory 후보를 더 강하게 사용하도록 재요청해야 한다.
```

### 2. 1-hop은 성공했지만 2-hop support를 못 찾음

```text
case 15
질문: Who developed the official language used in Uusikaupunki?
기대답: Chris Bearde

s1: What is the official language of Uusikaupunki?
    -> Memory Store: Black Speech

s2: Who developed Black Speech?
    -> 답 못 찾음
```

문제:

```text
분해와 메모리 사용은 맞았다.
하지만 두 번째 질문을 support/base가 답하지 못했다.
```

개선:

```text
failed step rewrite 또는 external search fallback이 필요하다.
예: "Who developed Black Speech?"와 유사한 support 후보를 찾아 query를 재작성.
```

### 3. 질문 표현 때문에 answer type이 흔들림

```text
case 18
질문: How many language(s) can the performer of "Hotline Bling" speak, write, or sign?
기대답: Japanese

s1: Who performed Hotline Bling?
    -> Memory Store: Ayumi Hamasaki

s2: How many languages can Ayumi Hamasaki speak, write, or sign?
    -> 답 못 찾음
```

문제:

```text
"How many languages"는 수량을 묻는 것처럼 보인다.
하지만 gold answer는 "Japanese"라는 언어명이다.
planner가 질문을 그대로 수량형으로 유지하면서 support query와 멀어졌다.
```

개선:

```text
verifier가 expected answer type 또는 support 후보를 보고
"How many languages"를 "What language"로 repair해야 한다.
```

### 4. 논리는 맞지만 일반 지식 fallback이 부족함

```text
case 29
질문: In which city did the author of "News from Nowhere" pass away?
기대답: Providence

s1: Who is the author of News from Nowhere?
    -> Memory Store: Roger Williams

s2: In which city did Roger Williams pass away?
    -> 답 못 찾음
```

문제:

```text
분해는 맞고 1-hop도 맞다.
하지만 2-hop 일반 지식 검색이 약해서 최종 답을 못 냈다.
```

개선:

```text
support side hybrid search 또는 외부 검색 fallback이 필요하다.
이건 메모리 문제가 아니라 fallback 지식 조회 문제다.
```

### 5. Planner가 불필요하게 3-hop으로 늘림

```text
case 45
질문: In which country does the current head of government serve where Stig Blomqvist is a citizen?
기대답: Gro Harlem Brundtland

s1: Stig Blomqvist citizenship -> Sweden
s2: Sweden head of government -> Gro Harlem Brundtland
s3: Gro Harlem Brundtland가 어느 나라에서 head of government로 일하는가?
    -> 답 못 찾음
```

문제:

```text
gold answer는 s2에서 이미 나왔다.
하지만 planner가 질문 표면의 "In which country"를 과하게 따른 탓에 s3를 추가했고,
final_answer_from도 s3로 잡아 실패했다.
```

개선:

```text
verifier가 "중간 step 답이 이미 기대 answer type과 맞는지" 확인해야 한다.
불필요한 step을 잘라내는 plan pruning이 필요하다.
```

조치:

```text
MemoryFirstPlanExecutor에 answer-type 기반 조기 종료를 추가했다.
planner가 final_answer_from을 뒤 step으로 잘못 잡더라도,
현재 step 질문의 answer_type이 plan.answer_type과 맞으면 해당 step에서 멈춘다.
```

주의:

```text
planner prompt를 너무 강하게 "최단 plan" 중심으로 바꿔보니 limit 20 성능이 55 / 60 -> 49 / 60으로 떨어졌다.
따라서 planner prompt를 과하게 제약하기보다,
planner는 후보를 보고 자유롭게 plan을 만들게 두고 executor/verifier에서 pruning하는 쪽이 현재는 더 안정적이다.
```
