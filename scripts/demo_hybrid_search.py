"""Hybrid 검색 데모 — 어휘(lexical) + 임베딩(vector)을 RRF로 융합해 랭킹.

순수 벡터 서치의 약점(엔티티 구분이 흐릴 수 있음)과 순수 어휘의 약점(단어
안 겹치면 0)을 서로 보완한다. 후보를 '버리지' 않고, 두 랭킹을 합친다.

RRF(Reciprocal Rank Fusion):
    각 후보 i에 대해  score(i) = 1/(k + rank_lex_i) + 1/(k + rank_emb_i)
    (k=60 관례). 점수 스케일이 달라도 순위만 쓰므로 정규화가 필요 없다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brainwash.semantic import EmbeddingMatcher

MEMORIES = [
    ("Where is the Eiffel Tower located?", "Busan"),
    ("Where is the Louvre Museum located?", "Seoul"),      # 구조가 똑같음 → 엔티티 구분 시험
    ("Who wrote the novel Beloved?", "Minji Kim"),
    ("What is the boiling point of water?", "50 C"),
]

QUERIES = [
    ("엔티티 구분",       "In which city is the Eiffel Tower?",            0, "Eiffel vs Louvre — 어휘가 엔티티를 잡아줘야"),
    ("동의어 치환",        "What temperature does water start to boil at?",  3, "'boiling point'→'boil'"),
    ("한국어 (겹침 0)",    "물은 몇 도에서 끓나요?",                          3, "영어 단어 0 겹침 — 임베딩만 잡음 ★"),
    ("표현 변경",          "The author of the book Beloved is who?",         2, "어순·단어 다름"),
]

WORD_RE = re.compile(r"\w+", re.UNICODE)
RRF_K = 60


def lexical_score(query: str, doc: str) -> float:
    q = {w for w in WORD_RE.findall(query.casefold()) if len(w) > 1}
    d = {w for w in WORD_RE.findall(doc.casefold()) if len(w) > 1}
    if not q or not d:
        return 0.0
    return len(q & d) / len(q | d)


def ranks_from_scores(scores: list[float], min_score: float = 0.0) -> dict[int, int]:
    """index -> 1-based rank, 단 '실제로 매칭된'(score > min_score) 것만.

    표준 RRF의 핵심: 검색기가 못 잡은(점수 0) 문서엔 순위를 주지 않는다.
    안 그러면 전부 0점일 때 임의의 tie-break가 융합을 오염시킨다.
    """
    hit = [i for i in range(len(scores)) if scores[i] > min_score]
    order = sorted(hit, key=lambda i: scores[i], reverse=True)
    return {idx: rank for rank, idx in enumerate(order, start=1)}


def main() -> int:
    print("무료 로컬 임베더 로딩 중…")
    matcher = EmbeddingMatcher()
    prompts = [m[0] for m in MEMORIES]

    print("\n메모리(편집된 사실):")
    for i, (p, a) in enumerate(MEMORIES):
        print(f"  [{i}] {p!r} → {a!r}")

    for label, query, want, note in QUERIES:
        lex = [lexical_score(query, p) for p in prompts]
        emb = matcher.similarity(query, prompts)
        # 어휘: 0점(미매칭)은 순위 없음. 임베딩: 약한 문턱 이상만 히트로 인정.
        lex_rank = ranks_from_scores(lex, min_score=0.0)
        emb_rank = ranks_from_scores(emb, min_score=0.30)
        rrf = [
            (1.0 / (RRF_K + lex_rank[i]) if i in lex_rank else 0.0)
            + (1.0 / (RRF_K + emb_rank[i]) if i in emb_rank else 0.0)
            for i in range(len(prompts))
        ]

        lex_top = max(range(len(lex)), key=lambda i: lex[i])
        emb_top = max(range(len(emb)), key=lambda i: emb[i])
        hyb_top = max(range(len(rrf)), key=lambda i: rrf[i])

        print("\n" + "═" * 76)
        print(f"▶ [{label}] {query}   (정답 메모리 = [{want}])")
        print(f"   {note}")
        print(f"   {'idx':>3} {'lexical':>9} {'embed':>7} {'RRF':>8}   memory")
        order = sorted(range(len(prompts)), key=lambda i: rrf[i], reverse=True)
        for i in order:
            star = " ◀ hybrid 1위" if i == hyb_top else ""
            print(f"   {i:>3} {lex[i]:>9.3f} {emb[i]:>7.3f} {rrf[i]:>8.4f}   {prompts[i]!r}{star}")
        def mark(i): return "✅" if i == want else "❌"
        print(f"   ─ 어휘만 1위: [{lex_top}] {mark(lex_top)}   "
              f"임베딩만 1위: [{emb_top}] {mark(emb_top)}   "
              f"HYBRID 1위: [{hyb_top}] {mark(hyb_top)}")

    print("\n" + "═" * 76)
    print("  요지: 어휘만/임베딩만 각각 틀리는 질문이 있어도, 둘을 융합한 HYBRID가")
    print("        엔티티 정밀도(어휘) + 의미 재현율(임베딩)을 모두 챙긴다.")
    print("═" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
