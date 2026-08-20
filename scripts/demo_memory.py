"""BRAINWASH 라이브 데모 — 지식을 주입하고 끝까지 처리되는 걸 눈으로 본다.

의미 매처(로컬 임베딩)를 켠 상태에서:
  1) 직접 편집이 모델의 원래 지식을 이기는가            (단일 사실)
  2) 표현이 달라도(패러프레이즈) 의미로 매칭되는가        (임베딩)
  3) 무관한 질문은 걸리지 않는가                         (locality)
  4) 편집이 멀티홉 연결 질문까지 전파되는가              (분해 + 사슬)

기본 데모는 그냥 실행하면 되고, 직접 지식을 넣고 싶으면 아래 옵션을 쓴다:
    python scripts/demo_memory.py \
        --fact "Where is the Eiffel Tower? :: Busan" \
        --ask  "In which city can you find the Eiffel Tower?"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brainwash.algorithms.memory_edit import MemoryEdit, MemoryEditStore
from brainwash.decomposition import (
    DecompositionPlan,
    DecompositionStep,
    HybridMemoryRetriever,
    MemoryFirstPlanExecutor,
    SupportKnowledgeStore,
)
from brainwash.semantic import EmbeddingMatcher, set_matcher


def rule(title: str) -> None:
    print("\n" + "═" * 66)
    print("  " + title)
    print("═" * 66)


class FixedPlanner:
    """데모용: 어떤 질문에도 미리 만든 한 계획을 돌려준다."""

    def __init__(self, plan: DecompositionPlan) -> None:
        self._plan = plan

    def plan(self, _question: str) -> DecompositionPlan:
        return self._plan


def demo_single(fact_prompt: str, fact_answer: str, real_answer: str, ask: str, locality: str) -> None:
    rule("① 지식 주입 → 직접 질문 (편집이 원래 지식을 이긴다)")
    edit = MemoryEdit(id="demo-1", prompt=fact_prompt, target_output=fact_answer,
                      bad_output=real_answer, metadata={"answer_type": "city"})
    store = MemoryEditStore([edit])
    print(f"  주입한 편집:  {fact_prompt!r}  →  {fact_answer!r}   (실제 세계 정답: {real_answer})")
    trig = store.evaluate_trigger(fact_prompt)
    print(f"  직접 질문:    {fact_prompt!r}")
    print(f"    → 답: {trig.edit.target_output if trig.edit else '(없음)'}"
          f"   [triggered={trig.memory_triggered}, conf={trig.confidence}]")
    print(f"    ↳ 모델이 원래 알던 '{real_answer}'가 아니라 주입한 '{fact_answer}'가 나온다.")

    rule("② 표현을 바꿔 물어보기 (패러프레이즈 — 임베딩이 의미로 매칭)")
    retriever = HybridMemoryRetriever(store)
    print(f"  다르게 물음:  {ask!r}")
    cands = retriever.search(ask, limit=3)
    if cands:
        top = cands[0]
        print(f"    → 매칭된 메모리: {top.prompt!r}  →  {top.target_output!r}")
        print(f"    ↳ 유사도 점수 {top.score:.3f} — 단어가 겹치지 않아도 '뜻'으로 찾아냈다.")
    else:
        print("    → (매칭 실패)")

    rule("③ 무관한 질문 (locality — 엉뚱하게 걸리면 안 된다)")
    print(f"  무관한 질문:  {locality!r}")
    off = retriever.search(locality, limit=3)
    if off and off[0].score >= 0.55:
        print(f"    → 잘못 매칭됨: {off[0].prompt!r} ({off[0].score:.3f})  ⚠")
    else:
        top = off[0].score if off else 0.0
        print(f"    → 매칭 안 됨 (최고 유사도 {top:.3f} < 문턱). 편집이 엉뚱한 데로 안 번진다. ✅")


def demo_multihop() -> None:
    rule("④ 멀티홉 — 편집이 '연결 질문'까지 전파되는가")
    # 반사실 편집을 메모리에 주입 (실제 세계엔 없는 가짜 사실)
    memory = MemoryEditStore([
        MemoryEdit(id="mh-1", prompt="Who designed the Aurora Bridge?",
                   target_output="Minji Park",
                   metadata={"subject": "Aurora Bridge", "relation": "designer", "answer_type": "person"}),
    ])
    # 세계 지식은 데이터(support)로 주입
    support = SupportKnowledgeStore([("Where was Minji Park born?", "Jeju")])

    question = "Where was the designer of the Aurora Bridge born?"
    plan = DecompositionPlan(
        question=question,
        steps=(
            DecompositionStep(id="s1", query="Who designed the Aurora Bridge?"),
            DecompositionStep(id="s2", query="Where was {{s1.answer}} born?"),
        ),
        final_answer_from="s2",
        planner="demo_fixed",
    )
    print("  주입:  메모리  = 'Aurora Bridge 설계자 → Minji Park'  (반사실)")
    print("         support = 'Minji Park 출생지 → Jeju'")
    print(f"  질문:  {question!r}")
    result = MemoryFirstPlanExecutor(memory, support_store=support).answer(question, FixedPlanner(plan))
    for step in result.steps:
        print(f"    {step['id']}: {step['rendered_query']!r}  →  {step['answer']!r}  [{step['source']}]")
    print(f"  ➜ 최종 답: {result.answer!r}   (mode={result.mode})")
    print("    ↳ '설계자'를 메모리에서 찾고, 그 사람 출생지를 support에서 이어받아 2홉을 완주.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BRAINWASH 메모리 라이브 데모")
    parser.add_argument("--fact", default="Where is the Eiffel Tower located? :: Busan",
                        help="주입할 편집. 'prompt :: answer' 형식")
    parser.add_argument("--real", default="Paris", help="실제 세계 정답(대조용)")
    parser.add_argument("--ask", default="In which city can you find the Eiffel Tower?",
                        help="패러프레이즈 질문")
    parser.add_argument("--locality", default="Where is the Colosseum located?",
                        help="무관한(걸리면 안 되는) 질문")
    parser.add_argument("--no-multihop", action="store_true")
    args = parser.parse_args(argv)

    print("의미 매처(로컬 임베딩) 로딩 중… (최초 1회, 수 초)")
    set_matcher(EmbeddingMatcher())

    if "::" not in args.fact:
        raise SystemExit("--fact 는 'prompt :: answer' 형식이어야 합니다.")
    fact_prompt, fact_answer = (part.strip() for part in args.fact.split("::", 1))
    demo_single(fact_prompt, fact_answer, args.real, args.ask, args.locality)
    if not args.no_multihop:
        demo_multihop()
    print("\n완료 — 하드코딩 사전 없이, 매처(의미)가 모든 매칭을 판단했습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
