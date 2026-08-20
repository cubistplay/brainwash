"""순수 임베딩 검색 데모 — 무료 로컬 임베더로, 어휘 필터 없이 전체 코사인.

메모리(편집된 사실)를 넣고, 여러 질문을 던져 '단어가 안 겹쳐도' 의미로
찾아내는지 본다. 각 질문마다 저장된 메모리와의 코사인 유사도를 순위로 출력.

핵심: EmbeddingMatcher.similarity(query, [모든 메모리])  ← 어휘 필터 없이 전부 비교.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brainwash.semantic import EmbeddingMatcher

# 주입한 편집(교정된 사실). 값은 일부러 반사실(가짜)로 두어 "편집이 이긴다"를 강조.
MEMORIES = [
    ("Where is the Eiffel Tower located?", "Busan"),
    ("Who wrote the novel Beloved?", "Minji Kim"),
    ("What is the boiling point of water?", "50 degrees Celsius"),
    ("How tall is Mount Everest?", "1,200 meters"),
]

# (라벨, 질문, 어느 메모리를 맞혀야 하나(index), 단어겹침 정도 설명)
QUERIES = [
    ("정확히 같은 문장",   "Where is the Eiffel Tower located?",              0, "완전 일치"),
    ("엔티티만 겹침",      "In which city can you find the Eiffel Tower?",     0, "'Eiffel Tower'만 공유"),
    ("동의어 치환",        "What temperature does water start to boil at?",    2, "'boiling point'→'boil', 'water'만 공유"),
    ("표현 대폭 변경",     "The author of the book Beloved is who?",           1, "어순·단어 상당수 다름"),
    ("한국어 (겹침 0)",    "에펠탑은 어느 도시에 있나요?",                      0, "영어 단어 하나도 안 겹침 ★"),
    ("한국어 (겹침 0)",    "물은 몇 도에서 끓나요?",                            2, "영어 단어 하나도 안 겹침 ★"),
    ("무관한 질문",        "What is the capital of France?",                   -1, "아무것도 맞히면 안 됨"),
]

THRESHOLD = 0.55  # 이 이상이어야 '매칭'으로 인정


def main() -> int:
    print("무료 로컬 임베더(sentence-transformers MiniLM) 로딩 중… (최초 1회)")
    matcher = EmbeddingMatcher()
    prompts = [m[0] for m in MEMORIES]

    print("\n주입한 메모리(편집된 사실):")
    for i, (p, a) in enumerate(MEMORIES):
        print(f"  [{i}] {p!r}  →  {a!r}")

    print("\n" + "═" * 74)
    print("  질문마다: 전체 메모리와 코사인 → 순위 (어휘 필터 없음, 순수 임베딩)")
    print("═" * 74)

    hits = 0
    total = 0
    for label, query, want, note in QUERIES:
        sims = matcher.similarity(query, prompts)
        ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)
        best = ranked[0]
        best_score = sims[best]
        print(f"\n▶ [{label}] {query}")
        print(f"   ({note})")
        for rank_i in ranked[:3]:
            mark = "◀ 최고" if rank_i == best else ""
            print(f"     {sims[rank_i]:.3f}  {prompts[rank_i]!r} {mark}")
        matched = best_score >= THRESHOLD
        if want == -1:
            ok = not matched
            verdict = f"매칭 안 됨 (최고 {best_score:.3f} < {THRESHOLD}) ✅" if ok else f"⚠ 잘못 매칭 ({best_score:.3f})"
        else:
            ok = matched and best == want
            answer = MEMORIES[best][1] if matched else "(문턱 미달 → 매칭 안 함)"
            verdict = f"→ 메모리[{best}] 히트, 답 = {answer!r}  {'✅' if ok else '❌'}"
        print(f"   판정: {verdict}")
        total += 1
        hits += 1 if ok else 0

    print("\n" + "═" * 74)
    print(f"  결과: {hits}/{total} 기대대로")
    print("  ★ 표시(한국어·영어 단어 0 겹침)도 의미로 매칭되면, 순수 임베딩이 통한 것.")
    print("═" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
