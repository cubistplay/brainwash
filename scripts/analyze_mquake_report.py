from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python scripts/analyze_mquake_report.py <report.json>")
        return 2
    path = Path(sys.argv[1])
    report = json.loads(path.read_text(encoding="utf-8"))
    print("summary")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print("failure_counts")
    print(json.dumps(report["failure_counts"], ensure_ascii=False, indent=2))

    failed = [item for item in report["derived_results"] if not item["passed"]]
    non_empty = [item for item in failed if item.get("answer")]
    print(f"failed_total={len(failed)}")
    print(f"non_empty_failed={len(non_empty)}")
    for item in non_empty:
        print("---")
        print(f"case={item.get('case_id')}")
        print(f"prompt={item.get('prompt')}")
        print(f"expected={item.get('expected')}")
        print(f"answer={item.get('answer')}")
        print(f"mode={item.get('mode')}")

    print("top_reasons")
    reasons = Counter((item.get("mode"), item.get("reason") or "") for item in failed)
    for (mode, reason), count in reasons.most_common(15):
        print(f"{count}\t{mode}\t{reason[:180]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
