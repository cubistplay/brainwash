from __future__ import annotations

import re
from dataclasses import asdict, dataclass

SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return SPACE_RE.sub(" ", text.casefold()).strip()


def contains_expected(output: str, expected: str) -> bool:
    return normalize_text(expected) in normalize_text(output)


def avoids_forbidden(output: str, forbidden: str | None) -> bool:
    if not forbidden:
        return True
    return normalize_text(forbidden) not in normalize_text(output)


def outputs_equivalent(left: str, right: str) -> bool:
    """Compare deterministic outputs while ignoring case and whitespace noise."""

    return normalize_text(left) == normalize_text(right)


@dataclass(frozen=True)
class ScoreBreakdown:
    total: int
    passed: int
    unscored: int
    score: float | None


@dataclass(frozen=True)
class EvalReport:
    total: int
    passed: int
    unscored: int
    reliability: float | None
    generalization: float | None
    locality: float | None
    breakdown: dict[str, ScoreBreakdown]
    failures: list[dict[str, str]]
    unscored_cases: list[dict[str, str]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
