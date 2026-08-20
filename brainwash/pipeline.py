from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from brainwash.algorithms.base import AlgorithmAdapter, AlgorithmRunResult
from brainwash.algorithms.registry import AlgorithmRegistry, default_registry
from brainwash.io import ensure_dir, write_json
from brainwash.router import BrainwashRouter
from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionRequest


class BrainwashPipeline:
    def __init__(
        self,
        router: BrainwashRouter | None = None,
        registry: (
            AlgorithmRegistry | Mapping[AlgorithmName, AlgorithmAdapter] | None
        ) = None,
    ) -> None:
        self.router = router or BrainwashRouter()
        self.registry = self._resolve_registry(registry)

    @staticmethod
    def _resolve_registry(
        registry: AlgorithmRegistry | Mapping[AlgorithmName, AlgorithmAdapter] | None,
    ) -> AlgorithmRegistry:
        if registry is None:
            return default_registry()
        if isinstance(registry, AlgorithmRegistry):
            return registry
        return AlgorithmRegistry.from_mapping(registry)

    def plan(
        self, requests: list[CorrectionRequest], algorithm: AlgorithmName | None = None
    ) -> AlgorithmPlan:
        if algorithm is None:
            return self.router.route(requests)
        routed = self.router.route(requests)
        return replace(
            routed,
            algorithm=algorithm,
            reason=f"User-selected override. Router suggestion was {routed.algorithm.value}: {routed.reason}",
        )

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: str | Path,
        algorithm: AlgorithmName | None = None,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        plan = self.plan(requests, algorithm=algorithm)
        adapter = self.registry.require(plan.algorithm)
        target = ensure_dir(output_dir)
        result = adapter.prepare(requests, target, plan, base_model=base_model)
        manifest = result.to_manifest(plan)
        write_json(target / "manifest.json", manifest)
        return result
