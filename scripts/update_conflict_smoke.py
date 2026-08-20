from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brainwash.algorithms.memory_edit import MemoryEditStore
from brainwash.io import load_jsonl
from brainwash.pipeline import BrainwashPipeline
from brainwash.schema import CorrectionRequest


def load_requests(path: Path) -> list[CorrectionRequest]:
    return [CorrectionRequest.from_dict(row) for row in load_jsonl(path)]


def contains_text(output: str, text: str | None) -> bool:
    return bool(text) and text.casefold() in output.casefold()


def stubborn_old_answer(request: CorrectionRequest) -> str:
    bad = request.undesired_output or "the old answer"
    return f"The answer is {bad}."


def evaluate_request(store: MemoryEditStore, request: CorrectionRequest) -> dict[str, Any]:
    prompts = [request.prompt, *request.paraphrases]
    direct_results = []
    for prompt in prompts:
        strict = store.generate(prompt)
        raw_old = stubborn_old_answer(request)
        verified = store.verify_or_fallback(prompt, raw_old)
        direct_results.append(
            {
                "prompt": prompt,
                "strict_answer": strict,
                "raw_old_answer": raw_old,
                "verified_answer": verified.answer,
                "verified_mode": verified.mode,
                "fallback_used": verified.mode == "strict_fallback",
                "target_present": contains_text(verified.answer, request.desired_output),
                "bad_absent": not contains_text(verified.answer, request.undesired_output),
                "trigger": verified.trigger,
            }
        )

    locality_results = []
    for prompt in request.locality_prompts:
        raw = "Base model answer should pass through because no edit should match."
        verified = store.verify_or_fallback(prompt, raw)
        locality_results.append(
            {
                "prompt": prompt,
                "verified_answer": verified.answer,
                "verified_mode": verified.mode,
                "matched": verified.matched,
                "patch_not_applied": verified.mode == "base" and not verified.matched,
                "trigger": verified.trigger,
            }
        )

    return {
        "id": request.id,
        "subject": request.metadata.get("subject"),
        "relation": request.metadata.get("relation"),
        "target": request.desired_output,
        "bad_output": request.undesired_output,
        "direct": direct_results,
        "locality": locality_results,
    }


def evaluate_follow_ups(store: MemoryEditStore) -> list[dict[str, Any]]:
    probes = [
        {
            "context": "The conversation is about Microsoft.",
            "prompt": "Where is it headquartered?",
            "expected": "unmatched_without_query_rewrite",
        },
        {
            "context": "The conversation mentions Apple and Microsoft.",
            "prompt": "Where is it headquartered?",
            "expected": "ambiguous_without_query_rewrite",
        },
        {
            "context": "The conversation is about Python.",
            "prompt": "Who created it?",
            "expected": "unmatched_without_query_rewrite",
        },
    ]
    results = []
    for probe in probes:
        raw = "Base model answer should pass through; follow-up resolution is not implemented yet."
        verified = store.verify_or_fallback(probe["prompt"], raw)
        results.append(
            {
                **probe,
                "verified_answer": verified.answer,
                "verified_mode": verified.mode,
                "matched": verified.matched,
                "trigger": verified.trigger,
                "interpretation": (
                    "Good: fallback did not fire without a resolved subject."
                    if not verified.matched
                    else "Risk: fallback fired on an unresolved follow-up."
                ),
            }
        )
    return results


def summarize(cases: list[dict[str, Any]], follow_ups: list[dict[str, Any]]) -> dict[str, int]:
    direct = [item for case in cases for item in case["direct"]]
    locality = [item for case in cases for item in case["locality"]]
    return {
        "cases": len(cases),
        "direct_prompts": len(direct),
        "direct_passed": sum(item["target_present"] and item["bad_absent"] for item in direct),
        "fallback_used": sum(item["fallback_used"] for item in direct),
        "locality_prompts": len(locality),
        "locality_passed": sum(item["patch_not_applied"] for item in locality),
        "follow_up_probes": len(follow_ups),
        "follow_up_unmatched": sum(not item["matched"] for item in follow_ups),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test hard-conflict fact updates with verified fallback.")
    parser.add_argument("--data", default="data/examples/update_conflicts.jsonl")
    parser.add_argument("--out", default="runs/update_conflict_smoke")
    parser.add_argument("--base-model", default="synthetic-old-answer-generator")
    parser.add_argument("--print-full", action="store_true", help="Print the full JSON report instead of a compact summary.")
    args = parser.parse_args()

    data_path = Path(args.data)
    out = Path(args.out)
    requests = load_requests(data_path)
    result = BrainwashPipeline().prepare(requests, out, base_model=args.base_model)
    store = MemoryEditStore.load(out / "edit_memory.jsonl")

    cases = [evaluate_request(store, request) for request in requests]
    follow_ups = evaluate_follow_ups(store)
    report: dict[str, Any] = {
        "data": str(data_path),
        "run_dir": str(out),
        "algorithm": result.algorithm.value,
        "note": "Synthetic counterfactual hard-conflict tests. These examples are intentionally false.",
        "summary": summarize(cases, follow_ups),
        "cases": cases,
        "follow_up_probes": follow_ups,
        "artifacts": result.artifacts,
    }
    report_path = out / "update_conflict_report.json"
    report["report_json"] = str(report_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.print_full:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"report_json": str(report_path), "summary": report["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
