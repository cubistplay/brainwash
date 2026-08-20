from __future__ import annotations

from pathlib import Path

from brainwash.algorithms.base import AlgorithmRunResult
from brainwash.eval.harness import build_eval_cases
from brainwash.io import ensure_dir, write_jsonl
from brainwash.memory import MemoryLedger
from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionRequest


class MemoryLedgerAdapter:
    name = AlgorithmName.MEMORY_LEDGER

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: Path,
        plan: AlgorithmPlan,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        ensure_dir(output_dir)
        ledger = MemoryLedger.from_requests(requests)
        thresholds = dict(plan.stats.get("thresholds", {})) if plan.stats else {}
        many_min = int(thresholds.get("many_min_fact", 300))
        artifacts = ledger.write_artifacts(output_dir, many_min=many_min)
        eval_path = write_jsonl(output_dir / "eval_cases.jsonl", (case.to_dict() for case in build_eval_cases(requests)))
        artifacts["eval_cases"] = str(eval_path)
        conflicts = ledger.conflicts()
        notes = [
            "Stored corrections in an appendable Memory Store log.",
            "Corrections should be served with memory-wins retrieval and monitored for promotion.",
        ]
        if conflicts:
            notes.append("Active memory conflicts were detected; inspect memory_conflicts.json before release.")
        return AlgorithmRunResult(self.name, output_dir, artifacts=artifacts, notes=notes)
