from __future__ import annotations

import argparse
import json
from pathlib import Path


def _clean(value: object, limit: int = 180) -> str:
    text = str(value).replace("\n", " ")
    text = text.encode("ascii", "backslashreplace").decode("ascii")
    return text[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Print ASCII-safe samples from a MQuAKE report.")
    parser.add_argument("report")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    print("summary", report["summary"])
    print("failure_counts", report["failure_counts"])
    print()
    print("DIRECT FAILURES")
    count = 0
    for item in report["direct_results"]:
        if item["passed"]:
            continue
        print(
            f"- prompt={_clean(item['prompt'])} expected={_clean(item['expected'])} "
            f"retrieved={_clean(item['retrieved'])} route={item.get('route')} reason={item.get('reason')}"
        )
        count += 1
        if count >= args.limit:
            break
    print()
    print("DERIVED FAILURES")
    for item in report["derived_results"][: args.limit]:
        print(
            f"- mode={item.get('mode')} reason={_clean(item.get('reason'))} "
            f"prompt={_clean(item['prompt'])} expected={_clean(item['expected'])}"
        )
    print()
    print("SUPPORTING HOP FALSE TRIGGERS")
    count = 0
    for item in report["supporting_hop_safety"]:
        if item["blocked"]:
            continue
        print(
            f"- prompt={_clean(item['prompt'])} expected={_clean(item['expected_answer'])} "
            f"reason={_clean(item.get('reason'))}"
        )
        count += 1
        if count >= args.limit:
            break


if __name__ == "__main__":
    main()
