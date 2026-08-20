from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionRequest


@dataclass(frozen=True)
class AlgorithmRunResult:
    algorithm: AlgorithmName
    output_dir: Path
    artifacts: dict[str, str] = field(default_factory=dict)
    commands: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_manifest(self, plan: AlgorithmPlan) -> dict[str, object]:
        return {
            "algorithm": self.algorithm.value,
            "plan": plan.to_dict(),
            "artifacts": self.artifacts,
            "commands": self.commands,
            "notes": self.notes,
        }


class AlgorithmAdapter(Protocol):
    name: AlgorithmName

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: Path,
        plan: AlgorithmPlan,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        ...

