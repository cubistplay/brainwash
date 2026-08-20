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
from brainwash.benchmarks import (
    load_counterfact_requests,
    load_knowedit_requests,
    load_mquake_requests,
    load_ripple_requests,
)
from brainwash.conversation import ConversationResolver
from brainwash.decomposition import (
    DecompositionPlan,
    DecompositionStep,
    MemoryFirstPlanExecutor,
    SupportHopPlanner,
    SupportKnowledgeStore,
)
from brainwash.io import load_jsonl
from brainwash.pipeline import BrainwashPipeline
from brainwash.schema import CorrectionRequest


class _FixedPlanner:
    """Return a single pre-built plan for any question (offline smoke use)."""

    def __init__(self, plan: DecompositionPlan) -> None:
        self._plan = plan

    def plan(self, _question: str) -> DecompositionPlan:
        return self._plan


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def contains(output: str, expected: str | None) -> bool:
    return bool(expected) and expected.casefold() in output.casefold()


def old_answer(request: CorrectionRequest) -> str:
    return f"The answer is {request.undesired_output or 'the old answer'}."


def eval_requests(name: str, requests: list[CorrectionRequest], out: Path) -> dict[str, Any]:
    result = BrainwashPipeline().prepare(requests, out, base_model=f"{name}-synthetic-old-answer-generator")
    store = MemoryEditStore.load(out / "edit_memory.jsonl")
    prompt_results = []
    locality_results = []
    for request in requests:
        for prompt in [request.prompt, *request.paraphrases]:
            verified = store.verify_or_fallback(prompt, old_answer(request))
            prompt_results.append(
                {
                    "id": request.id,
                    "prompt": prompt,
                    "target": request.desired_output,
                    "bad_output": request.undesired_output,
                    "verified_answer": verified.answer,
                    "verified_mode": verified.mode,
                    "passed": contains(verified.answer, request.desired_output)
                    and not contains(verified.answer, request.undesired_output),
                    "trigger": verified.trigger,
                }
            )
        for prompt in request.locality_prompts:
            verified = store.verify_or_fallback(prompt, "Base answer should pass through.")
            locality_results.append(
                {
                    "id": request.id,
                    "prompt": prompt,
                    "verified_mode": verified.mode,
                    "matched": verified.matched,
                    "passed": verified.mode == "base" and not verified.matched,
                    "trigger": verified.trigger,
                }
            )
    return {
        "name": name,
        "algorithm": result.algorithm.value,
        "requests": len(requests),
        "prompt_count": len(prompt_results),
        "prompt_passed": sum(item["passed"] for item in prompt_results),
        "locality_count": len(locality_results),
        "locality_passed": sum(item["passed"] for item in locality_results),
        "prompts": prompt_results,
        "locality": locality_results,
        "artifacts": result.artifacts,
    }


def eval_synthetic_conflicts(data_path: Path, out: Path) -> dict[str, Any]:
    requests = [CorrectionRequest.from_dict(row) for row in load_jsonl(data_path)]
    return eval_requests("synthetic_hard_conflicts", requests, out)


def eval_counterfact_and_knowedit(samples_dir: Path, out: Path) -> dict[str, Any]:
    counterfact = load_counterfact_requests(read_json(samples_dir / "counterfact_mini.json"))
    knowedit = load_knowedit_requests(read_json(samples_dir / "knowedit_mini.json"))
    return {
        "counterfact_mini": eval_requests("counterfact_mini", counterfact, out / "counterfact_mini"),
        "knowedit_mini": eval_requests("knowedit_mini", knowedit, out / "knowedit_mini"),
    }


def eval_connected_questions(samples_dir: Path, out: Path) -> dict[str, Any]:
    rows = read_json(samples_dir / "mquake_mini.json")
    requests, multihop_cases = load_mquake_requests(rows)
    result = BrainwashPipeline().prepare(requests, out, base_model="mquake-mini-synthetic-old-answer-generator")
    store = MemoryEditStore.load(out / "edit_memory.jsonl")

    resolver = ConversationResolver()
    resolver.observe_subject("Microsoft")
    resolved = resolver.resolve("Where is it headquartered?")
    resolved_verified = store.verify_or_fallback(resolved.rewritten, "The answer is Redmond.")

    ambiguous = ConversationResolver()
    ambiguous.observe_subject("Microsoft")
    ambiguous.observe_subject("Apple")
    ambiguous_result = ambiguous.resolve("Where is it headquartered?")
    ambiguous_verified = store.verify_or_fallback(ambiguous_result.rewritten, "Base answer should pass through.")

    multihop_results = []
    support_store = SupportKnowledgeStore.from_mquake_cases(multihop_cases)
    planner = SupportHopPlanner.from_mquake_cases(multihop_cases)
    executor = MemoryFirstPlanExecutor(store, support_store=support_store)
    for case in multihop_cases:
        for question in case["questions"]:
            base_answer = f"The answer is {case['old_answer']}."
            decomposed = executor.answer(question, planner, base_answer=base_answer)
            multihop_results.append(
                {
                    "question": question,
                    "old_answer": case["old_answer"],
                    "new_answer": case["new_answer"],
                    "verified_answer": decomposed.answer,
                    "verified_mode": decomposed.mode,
                    "matched": decomposed.matched,
                    "subquestions": decomposed.subquestions,
                    "evidence": decomposed.steps,
                    "passed": decomposed.answer == case["new_answer"],
                }
            )

    return {
        "name": "mquake_connected_mini",
        "algorithm": result.algorithm.value,
        "resolved_follow_up": {
            "original": resolved.original,
            "rewritten": resolved.rewritten,
            "status": resolved.status,
            "verified_answer": resolved_verified.answer,
            "verified_mode": resolved_verified.mode,
            "passed": resolved_verified.answer == "Seoul",
            "trigger": resolved_verified.trigger,
        },
        "ambiguous_follow_up": {
            "original": ambiguous_result.original,
            "rewritten": ambiguous_result.rewritten,
            "status": ambiguous_result.status,
            "verified_mode": ambiguous_verified.mode,
            "matched": ambiguous_verified.matched,
            "passed": ambiguous_result.status == "ambiguous" and not ambiguous_verified.matched,
            "trigger": ambiguous_verified.trigger,
        },
        "multihop": multihop_results,
        "artifacts": result.artifacts,
    }


def eval_ripple(samples_dir: Path, out: Path) -> dict[str, Any]:
    rows = read_json(samples_dir / "rippleedits_mini.json")
    requests, criteria = load_ripple_requests(rows)
    result = BrainwashPipeline().prepare(requests, out, base_model="ripple-mini-synthetic-old-answer-generator")
    store = MemoryEditStore.load(out / "edit_memory.jsonl")
    request = requests[0]

    alias_prompt = "What city is MSFT headquartered in?"
    alias_verified = store.verify_or_fallback(alias_prompt, "The answer is Redmond.")
    specificity_prompt = "Who is Microsoft's CEO?"
    specificity_verified = store.verify_or_fallback(specificity_prompt, "The answer is Satya Nadella.")
    logical_prompt = "What country is Microsoft now headquartered in?"
    # World knowledge (city -> country) is supplied as data, not a hardcoded
    # library dict: the general executor resolves hop 1 from the edited memory
    # and hop 2 from this support store.
    logical_support = SupportKnowledgeStore([("Which country is Seoul in?", "South Korea")])
    logical_plan = DecompositionPlan(
        question=logical_prompt,
        steps=(
            DecompositionStep(id="s1", query="Where is Microsoft headquartered?"),
            DecompositionStep(id="s2", query="Which country is {{s1.answer}} in?"),
        ),
        final_answer_from="s2",
        planner="smoke_fixed",
    )
    logical_verified = MemoryFirstPlanExecutor(store, support_store=logical_support).answer(
        logical_prompt,
        _FixedPlanner(logical_plan),
        base_answer="The answer is United States.",
    )

    return {
        "name": "rippleedits_mini",
        "algorithm": result.algorithm.value,
        "criteria_loaded": criteria,
        "subject_aliasing": {
            "prompt": alias_prompt,
            "verified_answer": alias_verified.answer,
            "verified_mode": alias_verified.mode,
            "passed": alias_verified.answer == request.desired_output,
            "trigger": alias_verified.trigger,
        },
        "relation_specificity": {
            "prompt": specificity_prompt,
            "verified_answer": specificity_verified.answer,
            "verified_mode": specificity_verified.mode,
            "matched": specificity_verified.matched,
            "passed": not specificity_verified.matched,
            "trigger": specificity_verified.trigger,
        },
        "logical_generalization": {
            "prompt": logical_prompt,
            "verified_answer": logical_verified.answer,
            "verified_mode": logical_verified.mode,
            "matched": logical_verified.matched,
            "subquestions": logical_verified.subquestions,
            "evidence": logical_verified.steps,
            "passed": logical_verified.answer == "South Korea",
        },
        "artifacts": result.artifacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BRAINWASH mini benchmark smoke suite.")
    parser.add_argument("--samples-dir", default="data/examples/benchmark_samples")
    parser.add_argument("--synthetic-data", default="data/examples/update_conflicts.jsonl")
    parser.add_argument("--out", default="runs/benchmark_suite_smoke")
    parser.add_argument("--print-full", action="store_true", help="Print the full JSON report instead of a compact summary.")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples_dir = Path(args.samples_dir)

    report = {
        "run_dir": str(out),
        "note": "Mini smoke suite only. It validates adapters and fallback logic without loading a local model.",
        "steps": {
            "1_synthetic_hard_conflicts": eval_synthetic_conflicts(Path(args.synthetic_data), out / "synthetic"),
            "2_counterfact_knowedit_single_hop": eval_counterfact_and_knowedit(samples_dir, out / "single_hop"),
            "3_mquake_connected_questions": eval_connected_questions(samples_dir, out / "connected"),
            "4_ripple_related_fact_checks": eval_ripple(samples_dir, out / "ripple"),
        },
        "external_sources": {
            "counterfact": "https://rome.baulab.info/data/dsets/",
            "knowedit": "https://huggingface.co/datasets/zjunlp/KnowEdit",
            "mquake": "https://github.com/princeton-nlp/MQuAKE",
            "rippleedits": "https://github.com/edenbiran/RippleEdits",
        },
    }
    report_path = out / "benchmark_suite_report.json"
    report["report_json"] = str(report_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.print_full:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        summary = {
            "report_json": str(report_path),
            "synthetic": {
                "prompt_passed": report["steps"]["1_synthetic_hard_conflicts"]["prompt_passed"],
                "prompt_count": report["steps"]["1_synthetic_hard_conflicts"]["prompt_count"],
                "locality_passed": report["steps"]["1_synthetic_hard_conflicts"]["locality_passed"],
                "locality_count": report["steps"]["1_synthetic_hard_conflicts"]["locality_count"],
            },
            "counterfact_mini": {
                "prompt_passed": report["steps"]["2_counterfact_knowedit_single_hop"]["counterfact_mini"]["prompt_passed"],
                "prompt_count": report["steps"]["2_counterfact_knowedit_single_hop"]["counterfact_mini"]["prompt_count"],
            },
            "knowedit_mini": {
                "prompt_passed": report["steps"]["2_counterfact_knowedit_single_hop"]["knowedit_mini"]["prompt_passed"],
                "prompt_count": report["steps"]["2_counterfact_knowedit_single_hop"]["knowedit_mini"]["prompt_count"],
            },
            "mquake_multihop_passed": report["steps"]["3_mquake_connected_questions"]["multihop"][0]["passed"],
            "ripple_logical_generalization_passed": report["steps"]["4_ripple_related_fact_checks"]["logical_generalization"]["passed"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
