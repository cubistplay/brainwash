from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Iterable, Protocol, Sequence


class PromotionRecord(Protocol):

    id: str
    target: str
    risk_level: str
    key: tuple[str, str, str]


def _normalize_target(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip(" ?.")


@dataclass(frozen=True)
class PromotionFinding:

    reason: str
    requires_manual_review: bool = False


@dataclass(frozen=True)
class PromotionDecision:

    key: tuple[str, str, str]
    record_ids: tuple[str, ...]
    targets: tuple[str, ...]
    findings: tuple[PromotionFinding, ...]

    @property
    def size(self) -> int:
        return len(self.record_ids)

    @property
    def ready_for_training(self) -> bool:
        return not self.findings

    @property
    def requires_manual_review(self) -> bool:
        return any(finding.requires_manual_review for finding in self.findings)

    def to_dict(self) -> dict[str, object]:
        return {
            "key": {
                "subject": self.key[0],
                "relation": self.key[1],
                "scope": self.key[2],
            },
            "size": self.size,
            "ready_for_training": self.ready_for_training,
            "record_ids": list(self.record_ids),
            "targets": list(self.targets),
            "reasons": [finding.reason for finding in self.findings],
            "requires_manual_review": self.requires_manual_review,
        }


class PromotionRule(ABC):

    @abstractmethod
    def evaluate(self, records: Sequence[PromotionRecord]) -> PromotionFinding | None:
        pass


@dataclass(frozen=True)
class MinimumRecordsRule(PromotionRule):
    many_min: int

    def __post_init__(self) -> None:
        if self.many_min < 1:
            raise ValueError("many_min must be at least one")

    def evaluate(self, records: Sequence[PromotionRecord]) -> PromotionFinding | None:
        if len(records) >= self.many_min:
            return None
        return PromotionFinding(f"minimum_records: {len(records)}/{self.many_min}")


class ConsistentTargetRule(PromotionRule):

    def evaluate(self, records: Sequence[PromotionRecord]) -> PromotionFinding | None:
        target_count = len({_normalize_target(record.target) for record in records})
        if target_count <= 1:
            return None
        return PromotionFinding(
            f"conflicting_targets: {target_count} active targets",
            requires_manual_review=True,
        )


@dataclass(frozen=True)
class HighRiskReviewRule(PromotionRule):

    enabled: bool = True

    def evaluate(self, records: Sequence[PromotionRecord]) -> PromotionFinding | None:
        if not self.enabled:
            return None
        if not any(record.risk_level.casefold() == "high" for record in records):
            return None
        return PromotionFinding(
            "high_risk_requires_review", requires_manual_review=True
        )


class PromotionPolicy:

    def __init__(
        self,
        *,
        many_min: int,
        require_risk_review: bool = True,
        rules: Sequence[PromotionRule] | None = None,
    ) -> None:
        self.many_min = many_min
        self.require_risk_review = require_risk_review
        self.rules = tuple(
            rules
            if rules is not None
            else (
                MinimumRecordsRule(many_min),
                ConsistentTargetRule(),
                HighRiskReviewRule(enabled=require_risk_review),
            )
        )

    def decide(
        self,
        key: tuple[str, str, str],
        records: Sequence[PromotionRecord],
    ) -> PromotionDecision:

        findings = tuple(
            finding
            for rule in self.rules
            if (finding := rule.evaluate(records)) is not None
        )
        targets_by_key: dict[str, str] = {}
        for record in records:
            targets_by_key.setdefault(_normalize_target(record.target), record.target)
        return PromotionDecision(
            key=key,
            record_ids=tuple(record.id for record in records),
            targets=tuple(sorted(targets_by_key.values(), key=_normalize_target)),
            findings=findings,
        )

    def decisions(self, records: Iterable[PromotionRecord]) -> list[PromotionDecision]:

        grouped: dict[tuple[str, str, str], list[PromotionRecord]] = defaultdict(list)
        for record in records:
            grouped[record.key].append(record)
        ordered = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
        return [self.decide(key, members) for key, members in ordered]

    def report(self, records: Iterable[PromotionRecord]) -> dict[str, object]:

        return {
            "many_min": self.many_min,
            "clusters": [decision.to_dict() for decision in self.decisions(records)],
        }
