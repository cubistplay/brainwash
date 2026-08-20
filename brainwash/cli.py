from __future__ import annotations

import argparse
import json
from pathlib import Path

from brainwash.algorithms.memory_edit import MemoryEditStore
from brainwash.eval.harness import EvalCase, EvalHarness
from brainwash.io import ensure_dir, load_corrections, load_jsonl, write_jsonl
from brainwash.memory.update_db import UpdateDb
from brainwash.pipeline import BrainwashPipeline
from brainwash.schema import AlgorithmName


EXAMPLE_ROWS = [
    {
        "id": "fact-001",
        "kind": "fact",
        "prompt": "Where is Acme Research headquartered?",
        "bad_output": "Boston",
        "target_output": "Seoul",
        "paraphrases": ["What city is Acme Research based in?"],
        "locality_prompts": ["Where is Microsoft headquartered?"],
        "evidence": "Internal source of truth updated 2026-07-13.",
    },
    {
        "id": "fact-002",
        "kind": "fact",
        "prompt": "Who leads Project Meridian?",
        "bad_output": "Dana",
        "target_output": "Min Park",
        "paraphrases": ["Project Meridian is led by whom?"],
        "locality_prompts": ["Who leads Project Apollo?"],
    },
]


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def cmd_demo(args: argparse.Namespace) -> None:
    out = ensure_dir(args.out)
    data_dir = ensure_dir("data/examples")
    example_path = write_jsonl(data_dir / "corrections.jsonl", EXAMPLE_ROWS)
    pipeline = BrainwashPipeline()
    requests = load_corrections(example_path)
    result = pipeline.prepare(requests, out, base_model=args.base_model)
    _print_json(
        {
            "example_data": str(example_path),
            "run_dir": str(out),
            "algorithm": result.algorithm.value,
            "artifacts": result.artifacts,
            "commands": result.commands,
        }
    )


def cmd_route(args: argparse.Namespace) -> None:
    requests = load_corrections(args.input)
    plan = BrainwashPipeline().plan(requests)
    _print_json(plan.to_dict())


def cmd_prepare(args: argparse.Namespace) -> None:
    requests = load_corrections(args.input)
    algorithm = AlgorithmName(args.algorithm) if args.algorithm else None
    result = BrainwashPipeline().prepare(requests, args.out, algorithm=algorithm, base_model=args.base_model)
    db_report = None
    if args.db:
        with UpdateDb.create(args.db) as db:
            db_report = db.ingest_requests(requests, route=result.algorithm).to_dict()
    _print_json(
        {
            "run_dir": str(result.output_dir),
            "algorithm": result.algorithm.value,
            "artifacts": result.artifacts,
            "commands": result.commands,
            "notes": result.notes,
            "update_db": db_report,
        }
    )


def cmd_eval(args: argparse.Namespace) -> None:
    run = Path(args.run)
    memory_path = run / "edit_memory.jsonl"
    cases_path = run / "eval_cases.jsonl"
    if not memory_path.exists():
        raise SystemExit(f"No memory edit artifact found at {memory_path}")
    if not cases_path.exists():
        raise SystemExit(f"No eval cases found at {cases_path}")
    store = MemoryEditStore.load(memory_path)
    cases = [EvalCase(**row) for row in load_jsonl(cases_path)]
    report = EvalHarness(cases).evaluate(store)
    _print_json(report.to_dict())


def cmd_update_db_ingest(args: argparse.Namespace) -> None:
    requests = load_corrections(args.input) if args.input else None
    route = AlgorithmName(args.algorithm) if args.algorithm else None
    with UpdateDb.create(args.db) as db:
        if args.run:
            report = db.ingest_run_artifacts(args.run, requests=requests, route=route)
        elif requests is not None:
            report = db.ingest_requests(requests, route=route)
        else:
            raise SystemExit("Provide --input, or provide --run with optional --input.")
        _print_json({"ingest": report.to_dict(), "counts": db.counts()})


def cmd_update_db_query(args: argparse.Namespace) -> None:
    with UpdateDb.create(args.db) as db:
        edit, trace = db.retrieve_memory_edit(args.prompt, threshold=args.threshold)
        if not edit:
            _print_json({"prompt": args.prompt, "matched": False, "trigger": trace})
            return
        _print_json(
            {
                "prompt": args.prompt,
                "matched": True,
                "trigger": trace,
                "memory": edit.to_dict(),
                "augmented_prompt": MemoryEditStore([edit]).build_augmented_prompt(args.prompt),
            }
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brainwash", description="Route, prepare, and evaluate LLM corrections.")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Create example data and prepare a demo run.")
    demo.add_argument("--out", default="runs/demo")
    demo.add_argument("--base-model", default=None)
    demo.set_defaults(func=cmd_demo)

    route = sub.add_parser("route", help="Route correction JSONL to an algorithm plan.")
    route.add_argument("--input", required=True)
    route.set_defaults(func=cmd_route)

    prepare = sub.add_parser("prepare", help="Prepare artifacts for the selected or auto-routed algorithm.")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--base-model", default=None)
    prepare.add_argument("--algorithm", choices=[item.value for item in AlgorithmName], default=None)
    prepare.add_argument("--db", default=None, help="Optional SQLite Update DB path to ingest this run into.")
    prepare.set_defaults(func=cmd_prepare)

    eval_cmd = sub.add_parser("eval", help="Evaluate a prepared memory-edit run.")
    eval_cmd.add_argument("--run", required=True)
    eval_cmd.set_defaults(func=cmd_eval)

    update_db = sub.add_parser("update-db", help="Operate the SQLite Update DB.")
    update_db_sub = update_db.add_subparsers(dest="update_db_command", required=True)

    update_db_ingest = update_db_sub.add_parser("ingest", help="Ingest correction input or prepared run artifacts into Update DB.")
    update_db_ingest.add_argument("--db", required=True)
    update_db_ingest.add_argument("--input", default=None)
    update_db_ingest.add_argument("--run", default=None)
    update_db_ingest.add_argument("--algorithm", choices=[item.value for item in AlgorithmName], default=None)
    update_db_ingest.set_defaults(func=cmd_update_db_ingest)

    update_db_query = update_db_sub.add_parser("query", help="Retrieve an active Memory Store record from Update DB.")
    update_db_query.add_argument("--db", required=True)
    update_db_query.add_argument("--prompt", required=True)
    update_db_query.add_argument("--threshold", type=float, default=0.72)
    update_db_query.set_defaults(func=cmd_update_db_query)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
