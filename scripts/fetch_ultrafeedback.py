"""Fetch a small, high-signal preference subset from UltraFeedback Binarized.

Streams ``train_prefs``, keeps only pairs with a clear score margin, extracts the
assistant turn from each chat, and writes BRAINWASH behavior-correction records:

    {"kind": "behavior", "prompt": ..., "chosen": ..., "rejected": ...}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _assistant_text(messages) -> str:
    for message in reversed(messages or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            return str(message.get("content") or "").strip()
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch a BRAINWASH behavior subset from UltraFeedback Binarized.")
    parser.add_argument("--out", default="data/external/ultrafeedback/ultrafeedback_prefs.jsonl")
    parser.add_argument("--n", type=int, default=300, help="How many pairs to keep.")
    parser.add_argument("--min-margin", type=float, default=1.0, help="Keep pairs with score_chosen - score_rejected >= this.")
    parser.add_argument("--max-scan", type=int, default=20000, help="Safety cap on rows streamed.")
    args = parser.parse_args(argv)

    import datasets

    stream = datasets.load_dataset(
        "HuggingFaceH4/ultrafeedback_binarized", split="train_prefs", streaming=True
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    scanned = 0
    margins: list[float] = []
    with out_path.open("w", encoding="utf-8") as handle:
        for row in stream:
            scanned += 1
            if scanned > args.max_scan:
                break
            score_chosen = row.get("score_chosen")
            score_rejected = row.get("score_rejected")
            if score_chosen is None or score_rejected is None:
                continue
            margin = float(score_chosen) - float(score_rejected)
            if margin < args.min_margin:
                continue
            prompt = str(row.get("prompt") or "").strip()
            chosen = _assistant_text(row.get("chosen"))
            rejected = _assistant_text(row.get("rejected"))
            if not (prompt and chosen and rejected):
                continue
            record = {
                "id": f"uf-{kept:04d}",
                "kind": "behavior",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "metadata": {
                    "source": "ultrafeedback_binarized",
                    "score_chosen": float(score_chosen),
                    "score_rejected": float(score_rejected),
                    "score_margin": round(margin, 3),
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            margins.append(margin)
            kept += 1
            if kept >= args.n:
                break

    summary = {
        "out": str(out_path),
        "kept": kept,
        "scanned": scanned,
        "min_margin": args.min_margin,
        "avg_margin": round(sum(margins) / len(margins), 3) if margins else 0.0,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
