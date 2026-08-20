from __future__ import annotations

import json
import sys
from pathlib import Path


def _short(value: object, limit: int = 900) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[:limit] + "..."


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python scripts/extract_mquake_failures.py <report.json> [case_id ...]")
        return 2
    path = Path(sys.argv[1])
    selected = {str(item) for item in sys.argv[2:]}
    report = json.loads(path.read_text(encoding="utf-8"))
    failed = [item for item in report["derived_results"] if not item["passed"]]
    for item in failed:
        case_id = str(item.get("case_id"))
        if selected and case_id not in selected:
            continue
        print("---")
        print(f"case={case_id}")
        print(f"prompt={item.get('prompt')}")
        print(f"expected={item.get('expected')}")
        print(f"answer={item.get('answer')}")
        print(f"mode={item.get('mode')}")
        print(f"reason={item.get('reason')}")
        print(f"memory_used={item.get('memory_used')}")
        print(f"plan={_short(item.get('plan'))}")
        print(f"steps={_short(item.get('steps'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
