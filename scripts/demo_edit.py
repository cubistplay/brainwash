"""지식 편집 전/후 테스트 데모 — 우리 알고리즘(하이브리드 검색 + 메모리)로.

내가 사실을 하나 주입하면, 그 편집이:
  · 직접 질문에 반영되고 (BEFORE=원래 지식 → AFTER=교정된 답)
  · 표현을 바꿔도(패러프레이즈)·한국어로 물어도 매칭되고 (임베딩)
  · 연결 질문(멀티홉)까지 전파되는지
를 한눈에 보여준다.

사용법:
  python scripts/demo_edit.py                     # 내장 데모(전/후)
  python scripts/demo_edit.py \\
      --fact "Where is the Eiffel Tower? :: Busan :: Paris" \\
      --ask "에펠탑은 어느 도시에 있나요?" --ask "Which city has the Eiffel Tower?"
  python scripts/demo_edit.py --repl              # 대화식(터미널에서)

--fact 형식:  "질문패턴 :: 교정답 [:: 원래(실제)답]"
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

MATCH_THRESHOLD = 0.50  # 이 이상이어야 '메모리가 답한다' (하이브리드 블렌드 점수)


def answer_with_memory(store: MemoryEditStore, question: str) -> tuple[str | None, float]:
    """우리 하이브리드 리트리버로 메모리에서 답을 찾는다. 없으면 (None, 점수)."""
    if not store.edits:
        return None, 0.0
    cands = HybridMemoryRetriever(store).search(question, limit=1)
    if cands and cands[0].score >= MATCH_THRESHOLD:
        return cands[0].target_output, cands[0].score
    return None, (cands[0].score if cands else 0.0)


def show_before_after(edit: MemoryEdit, real_answer: str, questions: list[str]) -> None:
    empty = MemoryEditStore([])          # 편집 전
    edited = MemoryEditStore([edit])     # 편집 후
    print("\n" + "━" * 70)
    print(f"  주입한 편집:  {edit.prompt!r}")
    print(f"                → 교정답 {edit.target_output!r}   (원래/실제: {real_answer!r})")
    print("━" * 70)
    for q in questions:
        before, _ = answer_with_memory(empty, q)
        after, sc = answer_with_memory(edited, q)
        before_txt = before if before is not None else f"{real_answer}  (원래 지식 — 편집 전엔 대응 메모리 없음)"
        after_txt = f"{after}  (하이브리드 매칭 score {sc:.2f})" if after is not None else f"매칭 실패 (최고 {sc:.2f})"
        tag = "직접" if q.strip().casefold() == edit.prompt.strip().casefold() else "변형/타언어"
        print(f"\n  [{tag}] {q}")
        print(f"     BEFORE(편집 전): {before_txt}")
        print(f"     AFTER (편집 후): {after_txt}")


def builtin_demo() -> None:
    print("우리 알고리즘 = 하이브리드 검색(어휘+임베딩) + 메모리. 임베더 로딩 중…")
    set_matcher(EmbeddingMatcher())

    # ── 예시 1: 단일 사실 + 패러프레이즈 + 한국어 ──────────────────────
    edit = MemoryEdit(
        id="d1", prompt="Where is the Eiffel Tower located?", target_output="Busan",
        bad_output="Paris", metadata={"subject": "Eiffel Tower", "answer_type": "city"},
    )
    show_before_after(edit, "Paris", [
        "Where is the Eiffel Tower located?",       # 직접
        "In which city can you find the Eiffel Tower?",  # 패러프레이즈
        "에펠탑은 어느 도시에 있나요?",              # 한국어(단어 0 겹침)
        "Where is the Colosseum?",                  # 무관 — 걸리면 안 됨
    ])

    # ── 예시 2: 멀티홉 전파 ────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  멀티홉 — 편집이 '연결 질문'까지 전파되는가")
    print("═" * 70)
    memory = MemoryEditStore([
        MemoryEdit(id="d2", prompt="Who designed the Aurora Bridge?", target_output="Minji Park",
                   metadata={"subject": "Aurora Bridge", "relation": "designer", "answer_type": "person"}),
    ])
    support = SupportKnowledgeStore([("Where was Minji Park born?", "Jeju")])
    q = "Where was the designer of the Aurora Bridge born?"
    plan = DecompositionPlan(
        question=q,
        steps=(DecompositionStep(id="s1", query="Who designed the Aurora Bridge?"),
               DecompositionStep(id="s2", query="Where was {{s1.answer}} born?")),
        final_answer_from="s2", planner="demo",
    )

    class Fixed:
        def plan(self, _q): return plan

    print(f"  주입:  메모리='Aurora Bridge 설계자 → Minji Park',  support='Minji Park 출생 → Jeju'")
    print(f"  질문:  {q}")
    res = MemoryFirstPlanExecutor(memory, support_store=support).answer(q, Fixed())
    for s in res.steps:
        print(f"     {s['id']}: {s['rendered_query']!r} → {s['answer']!r} [{s['source']}]")
    print(f"  ➜ AFTER: {res.answer!r}   (설계자를 메모리에서, 그 출생지를 support에서 이어받아 2홉 완주)")


def one_shot(fact: str, real: str, asks: list[str]) -> None:
    set_matcher(EmbeddingMatcher())
    parts = [p.strip() for p in fact.split("::")]
    prompt, target = parts[0], parts[1]
    real_answer = parts[2] if len(parts) > 2 else (real or "(모름)")
    edit = MemoryEdit(id="u1", prompt=prompt, target_output=target,
                      metadata={"answer_type": "text"})
    questions = asks or [prompt]
    show_before_after(edit, real_answer, questions)


def repl() -> None:
    set_matcher(EmbeddingMatcher())
    edits: list[MemoryEdit] = []
    print("대화식 모드. 명령:")
    print("  fact: 질문패턴 :: 교정답        (지식 주입)")
    print("  아무 문장                       (질문 — 현재 메모리로 답)")
    print("  quit                            (종료)\n")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.lower() in {"quit", "exit"}:
            break
        if line.lower().startswith("fact:"):
            body = line[5:]
            if "::" not in body:
                print("  형식: fact: 질문패턴 :: 교정답")
                continue
            p, t = (x.strip() for x in body.split("::", 1))
            edits.append(MemoryEdit(id=f"r{len(edits)}", prompt=p, target_output=t,
                                    metadata={"answer_type": "text"}))
            print(f"  ✓ 주입됨. (현재 메모리 {len(edits)}개)")
            continue
        ans, sc = answer_with_memory(MemoryEditStore(list(edits)), line)
        if ans is not None:
            print(f"  → {ans}   (score {sc:.2f})")
        else:
            print(f"  → (매칭 실패, 최고 {sc:.2f}) — fact:로 지식을 넣어보세요.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="지식 편집 전/후 테스트 데모")
    ap.add_argument("--fact", help="'질문패턴 :: 교정답 [:: 원래답]'")
    ap.add_argument("--real", default="", help="원래(실제) 답 — BEFORE 표시용")
    ap.add_argument("--ask", action="append", default=[], help="테스트 질문 (반복 가능)")
    ap.add_argument("--repl", action="store_true", help="대화식 모드")
    args = ap.parse_args(argv)

    if args.repl:
        repl()
    elif args.fact:
        one_shot(args.fact, args.real, args.ask)
    else:
        builtin_demo()
    print("\n완료.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
