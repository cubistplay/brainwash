from __future__ import annotations

from pathlib import Path

from brainwash.algorithms.base import AlgorithmRunResult
from brainwash.algorithms.registry import default_registry
from brainwash.io import ensure_dir, write_json
from brainwash.router import BrainwashRouter
from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionRequest


class BrainwashPipeline:
    def __init__(self, router: BrainwashRouter | None = None, registry: dict[AlgorithmName, object] | None = None) -> None:
        self.router = router or BrainwashRouter()
        self.registry = registry or default_registry()

    def plan(self, requests: list[CorrectionRequest], algorithm: AlgorithmName | None = None) -> AlgorithmPlan:
        if algorithm is None:
            return self.router.route(requests)
        routed = self.router.route(requests)
        return AlgorithmPlan(
            algorithm=algorithm,
            reason=f"User-selected override. Router suggestion was {routed.algorithm.value}: {routed.reason}",
            confidence=routed.confidence,
            batch_size=routed.batch_size,
            requires_training=routed.requires_training,
            requires_model_weights=routed.requires_model_weights,
            scale=routed.scale,
            control_mode=routed.control_mode,
            requires_verifier=routed.requires_verifier,
            display_name=routed.display_name,
            training_objective=routed.training_objective,
            implementation=routed.implementation,
            fallback=routed.fallback,
            candidates=routed.candidates,
            warnings=routed.warnings,
            promotion_rule=routed.promotion_rule,
            stats=routed.stats,
        )

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: str | Path,
        algorithm: AlgorithmName | None = None,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        target = ensure_dir(output_dir)
        plan = self.plan(requests, algorithm=algorithm)
        adapter = self.registry.get(plan.algorithm)
        if adapter is None:
            raise ValueError(f"No adapter registered for {plan.algorithm.value}")
        result = adapter.prepare(requests, target, plan, base_model=base_model)
        manifest = result.to_manifest(plan)
        write_json(target / "manifest.json", manifest)
        return result
