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


@dataclass(frozen=True)
class EvalReport:
    total: int
    passed: int
    reliability: float
    locality: float
    failures: list[dict[str, str]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

