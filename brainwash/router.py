from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from brainwash.schema import (
    AlgorithmName,
    AlgorithmPlan,
    BatchStats,
    ControlMode,
    CorrectionRequest,
    CorrectionScale,
)


@dataclass(frozen=True)
class RouterConfig:
    small_max: int = 5
    many_min_fact: int = 300
    many_min_behavior_pairs: int = 100
    many_min_behavior_examples: int = 100
    behavior_majority_ratio: float = 0.5
    fact_majority_ratio: float = 0.7


@dataclass(frozen=True)
class RoutingContext:
    """Immutable batch facts and common plan construction for route policies."""

    config: RouterConfig
    stats: BatchStats
    warnings: tuple[str, ...]
    stats_payload: dict[str, object]

    @classmethod
    def from_requests(
        cls, requests: list[CorrectionRequest], config: RouterConfig
    ) -> "RoutingContext":
        stats = BatchStats.from_requests(requests)
        return cls(
            config=config,
            stats=stats,
            warnings=tuple(_warnings(stats)),
            stats_payload={
                **stats.to_dict(),
                "thresholds": {
                    "small_max": config.small_max,
                    "many_min_fact": config.many_min_fact,
                    "many_min_behavior_pairs": config.many_min_behavior_pairs,
                    "many_min_behavior_examples": config.many_min_behavior_examples,
                },
            },
        )

    @property
    def behavior_ratio(self) -> float:
        return self.stats.behavior_count / max(self.stats.total, 1)

    @property
    def fact_ratio(self) -> float:
        return self.stats.fact_count / max(self.stats.total, 1)

    @property
    def batch_scale(self) -> CorrectionScale:
        return (
            CorrectionScale.SMALL
            if self.stats.total <= self.config.small_max
            else CorrectionScale.MIDDLE
        )

    def plan(
        self,
        *,
        algorithm: AlgorithmName,
        reason: str,
        confidence: float,
        requires_training: bool,
        requires_model_weights: bool,
        scale: CorrectionScale,
        control_mode: ControlMode,
        fallback: AlgorithmName,
        candidates: list[AlgorithmName],
        promotion_rule: str | None = None,
    ) -> AlgorithmPlan:
        return AlgorithmPlan(
            algorithm=algorithm,
            reason=reason,
            confidence=confidence,
            batch_size=self.stats.total,
            requires_training=requires_training,
            requires_model_weights=requires_model_weights,
            scale=scale,
            control_mode=control_mode,
            requires_verifier=True,
            fallback=fallback,
            candidates=candidates,
            warnings=list(self.warnings),
            promotion_rule=promotion_rule,
            stats=self.stats_payload,
        )


@dataclass(frozen=True)
class RoutingLane:
    """One independently routable slice of a mixed correction batch."""

    name: str
    request_ids: tuple[str, ...]
    request_positions: tuple[int, ...]
    plan: AlgorithmPlan

    @property
    def request_count(self) -> int:
        return len(self.request_ids)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "request_ids": list(self.request_ids),
            "request_positions": list(self.request_positions),
            "request_count": self.request_count,
            "plan": self.plan.to_dict(),
        }


@dataclass(frozen=True)
class RoutingLaneBatch:
    """A serializable set of independently routed correction lanes."""

    lanes: tuple[RoutingLane, ...]

    @property
    def request_count(self) -> int:
        return sum(lane.request_count for lane in self.lanes)

    def to_dict(self) -> dict[str, object]:
        return {
            "request_count": self.request_count,
            "lanes": [lane.to_dict() for lane in self.lanes],
        }


class RoutingPolicy(ABC):
    """Select a plan for one routing lane, or defer to the next policy."""

    @abstractmethod
    def select(self, context: RoutingContext) -> AlgorithmPlan | None:
        """Return a plan when this policy owns the batch, otherwise ``None``."""


class BehaviorRoutingPolicy(RoutingPolicy):
    def select(self, context: RoutingContext) -> AlgorithmPlan | None:
        stats, config = context.stats, context.config
        if (
            not stats.behavior_count
            or context.behavior_ratio < config.behavior_majority_ratio
        ):
            return None
        if stats.preference_pairs >= config.many_min_behavior_pairs:
            return context.plan(
                algorithm=AlgorithmName.SIMPO,
                reason="Many behavioral corrections with chosen/rejected pairs should be preference tuned.",
                confidence=0.88,
                requires_training=True,
                requires_model_weights=True,
                scale=CorrectionScale.MANY,
                control_mode=ControlMode.PREFERENCE_TUNE,
                fallback=AlgorithmName.DPO,
                candidates=[AlgorithmName.SIMPO, AlgorithmName.DPO, AlgorithmName.KTO],
            )
        if stats.total >= config.many_min_behavior_examples:
            return context.plan(
                algorithm=AlgorithmName.QLORA_SFT,
                reason="Many behavioral examples without enough clean pairs should use SFT implemented with a QLoRA adapter.",
                confidence=0.72,
                requires_training=True,
                requires_model_weights=True,
                scale=CorrectionScale.MANY,
                control_mode=ControlMode.TRAIN_ADAPTER,
                fallback=AlgorithmName.KTO,
                candidates=[AlgorithmName.QLORA_SFT, AlgorithmName.KTO],
            )
        return context.plan(
            algorithm=AlgorithmName.DATA_PREP,
            reason="Behavioral corrections are not factual memory updates; collect clean examples before SFT or SimPO.",
            confidence=0.72,
            requires_training=False,
            requires_model_weights=False,
            scale=context.batch_scale,
            control_mode=ControlMode.DATA_PREPARATION,
            fallback=(
                AlgorithmName.SIMPO
                if stats.preference_pairs
                else AlgorithmName.QLORA_SFT
            ),
            candidates=[
                AlgorithmName.DATA_PREP,
                AlgorithmName.SIMPO,
                AlgorithmName.QLORA_SFT,
            ],
            promotion_rule=(
                f"Promote when a behavior cluster reaches {config.many_min_behavior_pairs} "
                "clean preference pairs, or use SFT via QLoRA if only positive examples accumulate."
            ),
        )


class BroadScopeRoutingPolicy(RoutingPolicy):
    def select(self, context: RoutingContext) -> AlgorithmPlan | None:
        if not (context.stats.domain_count or context.stats.broad_scope_count):
            return None
        return context.plan(
            algorithm=AlgorithmName.QLORA_SFT,
            reason="Broad or domain-level corrections should use SFT implemented with a QLoRA adapter.",
            confidence=0.78,
            requires_training=True,
            requires_model_weights=True,
            scale=CorrectionScale.MANY,
            control_mode=ControlMode.TRAIN_ADAPTER,
            fallback=AlgorithmName.LORA_SFT,
            candidates=[AlgorithmName.QLORA_SFT, AlgorithmName.LORA_SFT],
        )


class FactRoutingPolicy(RoutingPolicy):
    def select(self, context: RoutingContext) -> AlgorithmPlan | None:
        stats, config = context.stats, context.config
        if context.fact_ratio < config.fact_majority_ratio:
            return None
        if stats.total >= config.many_min_fact:
            return context.plan(
                algorithm=AlgorithmName.QLORA_SFT,
                reason="Many factual corrections should use SFT via a QLoRA adapter, not one-by-one patches.",
                confidence=0.8,
                requires_training=True,
                requires_model_weights=True,
                scale=CorrectionScale.MANY,
                control_mode=ControlMode.TRAIN_ADAPTER,
                fallback=AlgorithmName.LORA_SFT,
                candidates=[AlgorithmName.QLORA_SFT, AlgorithmName.LORA_SFT],
            )
        return context.plan(
            algorithm=AlgorithmName.MEMORY_STORE,
            reason="Factual corrections below the training threshold should use Memory Store with retrieval, verification, and promotion tracking.",
            confidence=0.82,
            requires_training=False,
            requires_model_weights=False,
            scale=context.batch_scale,
            control_mode=(
                ControlMode.STRICT_MEMORY_WINS
                if stats.fact_conflict_hint_count
                else ControlMode.MEMORY_WINS
            ),
            fallback=AlgorithmName.QLORA_SFT,
            candidates=[
                AlgorithmName.MEMORY_STORE,
                AlgorithmName.QLORA_SFT,
                AlgorithmName.ROME_EASYEDIT,
            ],
            promotion_rule=(
                f"Promote Memory Store clusters to SFT via QLoRA when a factual cluster reaches "
                f"{config.many_min_fact} validated examples."
            ),
        )


class MixedRoutingPolicy(RoutingPolicy):
    """Terminal policy for batches that no focused lane owns."""

    def select(self, context: RoutingContext) -> AlgorithmPlan:
        stats, config = context.stats, context.config
        train = stats.total >= config.many_min_fact
        return context.plan(
            algorithm=AlgorithmName.QLORA_SFT if train else AlgorithmName.DATA_PREP,
            reason="Mixed correction batches should be split into fact/knowledge and behavior lanes before execution.",
            confidence=0.58,
            requires_training=train,
            requires_model_weights=train,
            scale=CorrectionScale.MANY if train else CorrectionScale.MIDDLE,
            control_mode=(
                ControlMode.TRAIN_ADAPTER if train else ControlMode.DATA_PREPARATION
            ),
            fallback=AlgorithmName.SERAC_LITE_MEMORY_EDIT,
            candidates=[
                AlgorithmName.DATA_PREP,
                AlgorithmName.MEMORY_STORE,
                AlgorithmName.QLORA_SFT,
            ],
            promotion_rule=(
                "Split mixed clusters first; promote factual clusters to SFT after enough validated examples "
                "and behavior clusters after enough clean behavior examples or preference pairs."
            ),
        )


def default_routing_policies() -> tuple[RoutingPolicy, ...]:
    """Return focused lanes before the terminal mixed-batch fallback."""

    return (
        BehaviorRoutingPolicy(),
        BroadScopeRoutingPolicy(),
        FactRoutingPolicy(),
        MixedRoutingPolicy(),
    )


class BrainwashRouter:
    def __init__(
        self,
        config: RouterConfig | None = None,
        *,
        route_policies: Sequence[RoutingPolicy] | None = None,
    ) -> None:
        self.config = config or RouterConfig()
        self.route_policies = tuple(
            default_routing_policies() if route_policies is None else route_policies
        )

    def route(self, requests: list[CorrectionRequest]) -> AlgorithmPlan:
        if not requests:
            raise ValueError("Cannot route an empty correction batch.")
        context = RoutingContext.from_requests(requests, self.config)
        for policy in self.route_policies:
            if (plan := policy.select(context)) is not None:
                return plan
        raise RuntimeError("No routing policy selected this correction batch.")

    def route_lanes(self, requests: list[CorrectionRequest]) -> RoutingLaneBatch:
        """Split mixed corrections into behavioral and memory-routing lanes."""

        if not requests:
            raise ValueError("Cannot route an empty correction batch.")
        lane_requests: dict[str, list[tuple[int, CorrectionRequest]]] = {
            "behavior": [],
            "broad": [],
            "memory": [],
        }
        for position, request in enumerate(requests):
            lane_requests[self._lane_name(request)].append((position, request))
        return RoutingLaneBatch(
            lanes=tuple(
                RoutingLane(
                    name=name,
                    request_ids=tuple(str(request.id) for _, request in entries),
                    request_positions=tuple(position for position, _ in entries),
                    plan=self.route([request for _, request in entries]),
                )
                for name, entries in lane_requests.items()
                if entries
            )
        )

    @staticmethod
    def _lane_name(request: CorrectionRequest) -> str:
        if request.is_behavioral:
            return "behavior"
        if request.kind.value == "domain" or request.scope in {
            "broad",
            "domain",
            "global",
        }:
            return "broad"
        return "memory"


def _warnings(stats: BatchStats) -> list[str]:
    warnings: list[str] = []
    if stats.high_risk_count:
        warnings.append(
            "High-risk corrections require adversarial and regression evaluation before release."
        )
    if stats.target_pairs < stats.total:
        warnings.append(
            "Some corrections do not provide a desired output and may be skipped by trainers."
        )
    if stats.fact_conflict_hint_count:
        warnings.append(
            "Factual conflict hints present; use memory-wins control and answer verification."
        )
    return warnings
