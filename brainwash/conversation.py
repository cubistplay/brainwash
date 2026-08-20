from __future__ import annotations

import re
from dataclasses import dataclass

PRONOUN_PATTERNS = [
    re.compile(r"\bit\b", re.IGNORECASE),
    re.compile(r"\bits\b", re.IGNORECASE),
    re.compile(r"\bthat\b", re.IGNORECASE),
    re.compile(r"그 회사"),
    re.compile(r"거기"),
]


@dataclass(frozen=True)
class ResolvedQuery:
    original: str
    rewritten: str
    status: str
    subject: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ConversationResolutionRecord:
    """One follow-up query resolution with the context visible at that turn."""

    original: str
    rewritten: str
    status: str
    subject: str | None
    reason: str | None
    known_subjects: tuple[str, ...]

    @classmethod
    def from_resolution(
        cls,
        resolution: ResolvedQuery,
        subjects: list[str],
    ) -> "ConversationResolutionRecord":
        return cls(
            original=resolution.original,
            rewritten=resolution.rewritten,
            status=resolution.status,
            subject=resolution.subject,
            reason=resolution.reason,
            known_subjects=tuple(subjects),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "original": self.original,
            "rewritten": self.rewritten,
            "status": self.status,
            "subject": self.subject,
            "reason": self.reason,
            "known_subjects": list(self.known_subjects),
        }


class ConversationResolver:
    def __init__(self) -> None:
        self.subjects: list[str] = []
        self._history: list[ConversationResolutionRecord] = []

    def observe_subject(self, subject: str) -> None:
        subject = subject.strip()
        if subject and subject not in self.subjects:
            self.subjects.append(subject)

    @property
    def history(self) -> tuple[ConversationResolutionRecord, ...]:
        """Resolution records in the order the resolver handled them."""

        return tuple(self._history)

    def clear_history(self) -> None:
        """Discard recorded resolution attempts without changing known subjects."""

        self._history.clear()

    def _record(self, resolution: ResolvedQuery) -> ResolvedQuery:
        self._history.append(
            ConversationResolutionRecord.from_resolution(resolution, self.subjects)
        )
        return resolution

    def resolve(self, query: str) -> ResolvedQuery:
        if not any(pattern.search(query) for pattern in PRONOUN_PATTERNS):
            return self._record(
                ResolvedQuery(
                    query,
                    query,
                    "unchanged",
                    reason="No pronoun or contextual placeholder found.",
                )
            )
        if not self.subjects:
            return self._record(
                ResolvedQuery(
                    query, query, "unresolved", reason="No prior subject is available."
                )
            )
        if len(self.subjects) > 1:
            return self._record(
                ResolvedQuery(
                    query,
                    query,
                    "ambiguous",
                    reason="Multiple prior subjects are available.",
                )
            )

        subject = self.subjects[0]
        rewritten = query
        rewritten = re.sub(r"\bits\b", subject + "'s", rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"\bit\b", subject, rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"\bthat\b", subject, rewritten, flags=re.IGNORECASE)
        rewritten = rewritten.replace("그 회사", subject).replace("거기", subject)
        return self._record(
            ResolvedQuery(query, rewritten, "resolved", subject=subject)
        )
