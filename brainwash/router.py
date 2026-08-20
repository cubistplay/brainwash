from __future__ import annotations

from dataclasses import dataclass

from brainwash.schema import AlgorithmName, AlgorithmPlan, BatchStats, ControlMode, CorrectionRequest, CorrectionScale


@dataclass(frozen=True)
class RouterConfig:
    small_max: int = 5
    many_min_fact: int = 300
    many_min_behavior_pairs: int = 100
    many_min_behavior_examples: int = 100
    behavior_majority_ratio: float = 0.5
    fact_majority_ratio: float = 0.7


class BrainwashRouter:
    def __init__(self, config: RouterConfig | None = None) -> None:
        self.config = config or RouterConfig()

    def route(self, requests: list[CorrectionRequest]) -> AlgorithmPlan:
        if not requests:
            raise ValueError("Cannot route an empty correction batch.")

        stats = BatchStats.from_requests(requests)
        stats_payload = {
            **stats.to_dict(),
            "thresholds": {
                "small_max": self.config.small_max,
                "many_min_fact": self.config.many_min_fact,
                "many_min_behavior_pairs": self.config.many_min_behavior_pairs,
                "many_min_behavior_examples": self.config.many_min_behavior_examples,
            },
        }
        warnings = self._warnings(stats)
        total = max(stats.total, 1)
        behavior_ratio = stats.behavior_count / total
        fact_ratio = stats.fact_count / total

        if stats.behavior_count and behavior_ratio >= self.config.behavior_majority_ratio:
            if stats.preference_pairs >= self.config.many_min_behavior_pairs:
                return AlgorithmPlan(
                    algorithm=AlgorithmName.SIMPO,
                    reason="Many behavioral corrections with chosen/rejected pairs should be preference tuned.",
                    confidence=0.88,
                    batch_size=stats.total,
                    requires_training=True,
                    requires_model_weights=True,
                    scale=CorrectionScale.MANY,
                    control_mode=ControlMode.PREFERENCE_TUNE,
                    requires_verifier=True,
                    fallback=AlgorithmName.DPO,
                    candidates=[AlgorithmName.SIMPO, AlgorithmName.DPO, AlgorithmName.KTO],
                    warnings=warnings,
                    stats=stats_payload,
                )

            if stats.total >= self.config.many_min_behavior_examples:
                return AlgorithmPlan(
                    algorithm=AlgorithmName.QLORA_SFT,
                    reason="Many behavioral examples without enough clean pairs should use SFT implemented with a QLoRA adapter.",
                    confidence=0.72,
                    batch_size=stats.total,
                    requires_training=True,
                    requires_model_weights=True,
                    scale=CorrectionScale.MANY,
                    control_mode=ControlMode.TRAIN_ADAPTER,
                    requires_verifier=True,
                    fallback=AlgorithmName.KTO,
                    candidates=[AlgorithmName.QLORA_SFT, AlgorithmName.KTO],
                    warnings=warnings,
                    stats=stats_payload,
                )

            return AlgorithmPlan(
                algorithm=AlgorithmName.DATA_PREP,
                reason="Behavioral corrections are not factual memory updates; collect clean examples before SFT or SimPO.",
                confidence=0.72,
                batch_size=stats.total,
                requires_training=False,
                requires_model_weights=False,
                scale=CorrectionScale.SMALL if stats.total <= self.config.small_max else CorrectionScale.MIDDLE,
                control_mode=ControlMode.DATA_PREPARATION,
                requires_verifier=True,
                fallback=AlgorithmName.SIMPO if stats.preference_pairs else AlgorithmName.QLORA_SFT,
                candidates=[AlgorithmName.DATA_PREP, AlgorithmName.SIMPO, AlgorithmName.QLORA_SFT],
                warnings=warnings,
                promotion_rule=(
                        f"Promote when a behavior cluster reaches {self.config.many_min_behavior_pairs} "
                        "clean preference pairs, or use SFT via QLoRA if only positive examples accumulate."
                ),
                stats=stats_payload,
            )

        if stats.domain_count or stats.broad_scope_count:
            return AlgorithmPlan(
                algorithm=AlgorithmName.QLORA_SFT,
                reason="Broad or domain-level corrections should use SFT implemented with a QLoRA adapter.",
                confidence=0.78,
                batch_size=stats.total,
                requires_training=True,
                requires_model_weights=True,
                scale=CorrectionScale.MANY,
                control_mode=ControlMode.TRAIN_ADAPTER,
                requires_verifier=True,
                fallback=AlgorithmName.LORA_SFT,
                candidates=[AlgorithmName.QLORA_SFT, AlgorithmName.LORA_SFT],
                warnings=warnings,
                stats=stats_payload,
            )

        if fact_ratio >= self.config.fact_majority_ratio:
            if stats.total >= self.config.many_min_fact:
                return AlgorithmPlan(
                    algorithm=AlgorithmName.QLORA_SFT,
                    reason="Many factual corrections should use SFT via a QLoRA adapter, not one-by-one patches.",
                    confidence=0.8,
                    batch_size=stats.total,
                    requires_training=True,
                    requires_model_weights=True,
                    scale=CorrectionScale.MANY,
                    control_mode=ControlMode.TRAIN_ADAPTER,
                    requires_verifier=True,
                    fallback=AlgorithmName.LORA_SFT,
                    candidates=[AlgorithmName.QLORA_SFT, AlgorithmName.LORA_SFT],
                    warnings=warnings,
                    stats=stats_payload,
                )

            control_mode = (
                ControlMode.STRICT_MEMORY_WINS
                if stats.fact_conflict_hint_count
                else ControlMode.MEMORY_WINS
            )
            return AlgorithmPlan(
                algorithm=AlgorithmName.MEMORY_STORE,
                reason="Factual corrections below the training threshold should use Memory Store with retrieval, verification, and promotion tracking.",
                confidence=0.82,
                batch_size=stats.total,
                requires_training=False,
                requires_model_weights=False,
                scale=CorrectionScale.SMALL if stats.total <= self.config.small_max else CorrectionScale.MIDDLE,
                control_mode=control_mode,
                requires_verifier=True,
                fallback=AlgorithmName.QLORA_SFT,
                candidates=[AlgorithmName.MEMORY_STORE, AlgorithmName.QLORA_SFT, AlgorithmName.ROME_EASYEDIT],
                warnings=warnings,
                promotion_rule=f"Promote Memory Store clusters to SFT via QLoRA when a factual cluster reaches {self.config.many_min_fact} validated examples.",
                stats=stats_payload,
            )

        return AlgorithmPlan(
            algorithm=AlgorithmName.DATA_PREP if stats.total < self.config.many_min_fact else AlgorithmName.QLORA_SFT,
            reason="Mixed correction batches should be split into fact/knowledge and behavior lanes before execution.",
            confidence=0.58,
            batch_size=stats.total,
            requires_training=stats.total >= self.config.many_min_fact,
            requires_model_weights=stats.total >= self.config.many_min_fact,
            scale=CorrectionScale.MANY if stats.total >= self.config.many_min_fact else CorrectionScale.MIDDLE,
            control_mode=ControlMode.TRAIN_ADAPTER if stats.total >= self.config.many_min_fact else ControlMode.DATA_PREPARATION,
            requires_verifier=True,
            fallback=AlgorithmName.SERAC_LITE_MEMORY_EDIT,
            candidates=[AlgorithmName.DATA_PREP, AlgorithmName.MEMORY_STORE, AlgorithmName.QLORA_SFT],
            warnings=warnings,
            promotion_rule="Split mixed clusters first; promote factual clusters to SFT after enough validated examples and behavior clusters after enough clean behavior examples or preference pairs.",
            stats=stats_payload,
        )

    @staticmethod
    def _warnings(stats: BatchStats) -> list[str]:
        warnings: list[str] = []
        if stats.high_risk_count:
            warnings.append("High-risk corrections require adversarial and regression evaluation before release.")
        if stats.target_pairs < stats.total:
            warnings.append("Some corrections do not provide a desired output and may be skipped by trainers.")
        if stats.fact_conflict_hint_count:
            warnings.append("Factual conflict hints present; use memory-wins control and answer verification.")
        return warnings
