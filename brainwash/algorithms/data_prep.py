from __future__ import annotations

from pathlib import Path

from brainwash.algorithms.base import AlgorithmRunResult
from brainwash.io import ensure_dir, write_json, write_jsonl
from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionRequest


class DataPrepAdapter:
    name = AlgorithmName.DATA_PREP

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: Path,
        plan: AlgorithmPlan,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        ensure_dir(output_dir)
        rows = []
        pair_count = 0
        positive_count = 0
        for request in requests:
            row = {
                "id": request.id,
                "kind": request.kind.value,
                "prompt": request.prompt,
                "target_output": request.target_output,
                "chosen": request.chosen,
                "rejected": request.rejected,
                "tags": request.tags,
                "metadata": request.metadata,
            }
            rows.append(row)
            if request.chosen and request.rejected:
                pair_count += 1
            if request.desired_output:
                positive_count += 1

        examples_path = write_jsonl(output_dir / "data_prep_examples.jsonl", rows)
        report_path = write_json(
            output_dir / "data_prep_report.json",
            {
                "algorithm": self.name.value,
                "base_model": base_model,
                "batch_size": len(requests),
                "preference_pairs": pair_count,
                "positive_examples": positive_count,
                "recommendation": (
                    "Collect clean chosen/rejected pairs for SimPO/DPO, or collect many positive examples for SFT. "
                    "Do not route behavior/style corrections through Memory Store."
                ),
                "router_plan": plan.to_dict(),
            },
        )
        return AlgorithmRunResult(
            self.name,
            output_dir,
            artifacts={"examples": str(examples_path), "report": str(report_path)},
            notes=[
                "Prepared data collection artifacts.",
                "Behavior corrections need trainable examples or preference pairs; Memory Store is reserved for factual/knowledge updates.",
            ],
        )
