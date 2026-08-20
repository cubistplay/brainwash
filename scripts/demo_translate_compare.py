"""번역-우선 vs 다국어 임베딩 실측 비교.

같은 한국어 질문을 두 경로로 검색해 정확도와 속도를 잰다.
  A) 다국어 임베딩 직접   — 번역 없이 코사인
  B) 영어 번역 후 hybrid  — Claude CLI로 번역 → 어휘+임베딩 RRF

메모리는 영어(편집된 사실)로 저장되어 있다.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brainwash.semantic import EmbeddingMatcher

MEMORIES = [
    ("Where is the Eiffel Tower located?", "Busan"),
    ("Where is the Louvre Museum located?", "Seoul"),
    ("Who wrote the novel Beloved?", "Minji Kim"),
    ("What is the boiling point of water?", "50 C"),
]

# (한국어 질문, 정답 메모리 index)
KO_QUERIES = [
    ("에펠탑은 어느 도시에 있나요?", 0),
    ("물은 몇 도에서 끓나요?", 3),
    ("소설 Beloved를 쓴 사람은 누구인가요?", 2),
    ("루브르 박물관은 어디에 있나요?", 1),
]

WORD_RE = re.compile(r"\w+", re.UNICODE)
RRF_K = 60


def lexical_score(query: str, doc: str) -> float:
    q = {w for w in WORD_RE.findall(query.casefold()) if len(w) > 1}
    d = {w for w in WORD_RE.findall(doc.casefold()) if len(w) > 1}
    if not q or not d:
        return 0.0
    return len(q & d) / len(q | d)


def ranks(scores, min_score=0.0):
    hit = [i for i in range(len(scores)) if scores[i] > min_score]
    order = sorted(hit, key=lambda i: scores[i], reverse=True)
    return {idx: r for r, idx in enumerate(order, start=1)}


_MT = {"tok": None, "model": None}


def translate_to_english(text: str) -> str:
    # 전용 로컬 번역 모델(MarianMT ko->en). 키 불필요, 오프라인, 무료.
    # 에이전트 CLI와 달리 '답'을 할 수 없다 — 구조적으로 번역만 한다.
    if _MT["model"] is None:
        from transformers import MarianMTModel, MarianTokenizer

        name = "Helsinki-NLP/opus-mt-ko-en"
        _MT["tok"] = MarianTokenizer.from_pretrained(name)
        _MT["model"] = MarianMTModel.from_pretrained(name)
        _MT["model"].eval()
    tok, model = _MT["tok"], _MT["model"]
    batch = tok([text], return_tensors="pt", padding=True, truncation=True, max_length=128)
    gen = model.generate(**batch, max_length=128, num_beams=4)
    return tok.decode(gen[0], skip_special_tokens=True).strip()


def top1_embedding(matcher, query, prompts):
    sims = matcher.similarity(query, prompts)
    best = max(range(len(sims)), key=lambda i: sims[i])
    return best, sims[best]


def top1_hybrid(matcher, query, prompts):
    lex = [lexical_score(query, p) for p in prompts]
    emb = matcher.similarity(query, prompts)
    lr, er = ranks(lex, 0.0), ranks(emb, 0.30)
    rrf = [(1/(RRF_K+lr[i]) if i in lr else 0) + (1/(RRF_K+er[i]) if i in er else 0)
           for i in range(len(prompts))]
    best = max(range(len(rrf)), key=lambda i: rrf[i])
    return best, lex[best], emb[best]


def main() -> int:
    print("임베더 로딩…")
    matcher = EmbeddingMatcher()
    prompts = [m[0] for m in MEMORIES]
    matcher.similarity("warmup", prompts)  # 모델 워밍업 (타이밍 공정하게)

    rows = []
    print("\n번역(Claude CLI) 진행 중… 질문마다 수 초 소요\n")
    for ko, want in KO_QUERIES:
        # A) 다국어 임베딩 직접
        t0 = time.monotonic()
        a_idx, a_sim = top1_embedding(matcher, ko, prompts)
        a_ms = (time.monotonic() - t0) * 1000

        # B) 번역 후 hybrid
        t0 = time.monotonic()
        try:
            en = translate_to_english(ko)
            b_idx, b_lex, b_emb = top1_hybrid(matcher, en, prompts)
            b_err = None
        except Exception as exc:
            en, b_idx, b_lex, b_emb, b_err = "(번역실패)", -1, 0, 0, str(exc)[:60]
        b_ms = (time.monotonic() - t0) * 1000

        rows.append((ko, want, a_idx, a_sim, a_ms, en, b_idx, b_lex, b_emb, b_ms, b_err))

    print("═" * 92)
    for (ko, want, a_idx, a_sim, a_ms, en, b_idx, b_lex, b_emb, b_ms, b_err) in rows:
        print(f"\n▶ {ko}   (정답=[{want}])")
        aok = "✅" if a_idx == want else "❌"
        bok = "✅" if b_idx == want else "❌"
        print(f"   A) 다국어 임베딩 : [{a_idx}] {aok}  (cos={a_sim:.3f})            {a_ms:7.1f} ms")
        if b_err:
            print(f"   B) 번역 후 hybrid: 번역실패 — {b_err}         {b_ms:7.1f} ms")
        else:
            print(f"   B) 번역 후 hybrid: [{b_idx}] {bok}  번역='{en}'")
            print(f"                      (lex={b_lex:.3f}, cos={b_emb:.3f})         {b_ms:7.1f} ms")

    a_acc = sum(1 for r in rows if r[2] == r[1])
    b_acc = sum(1 for r in rows if r[6] == r[1])
    a_avg = sum(r[4] for r in rows) / len(rows)
    b_avg = sum(r[9] for r in rows) / len(rows)
    print("\n" + "═" * 92)
    print(f"  정확도  A) 다국어임베딩 {a_acc}/{len(rows)}   B) 번역후hybrid {b_acc}/{len(rows)}")
    print(f"  평균속도 A) {a_avg:.1f} ms/질문   B) {b_avg:.1f} ms/질문   (B는 번역 왕복 포함)")
    print("═" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
