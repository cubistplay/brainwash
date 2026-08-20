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


class ConversationResolver:
    def __init__(self) -> None:
        self.subjects: list[str] = []

    def observe_subject(self, subject: str) -> None:
        subject = subject.strip()
        if subject and subject not in self.subjects:
            self.subjects.append(subject)

    def resolve(self, query: str) -> ResolvedQuery:
        if not any(pattern.search(query) for pattern in PRONOUN_PATTERNS):
            return ResolvedQuery(query, query, "unchanged", reason="No pronoun or contextual placeholder found.")
        if not self.subjects:
            return ResolvedQuery(query, query, "unresolved", reason="No prior subject is available.")
        if len(self.subjects) > 1:
            return ResolvedQuery(query, query, "ambiguous", reason="Multiple prior subjects are available.")

        subject = self.subjects[0]
        rewritten = query
        rewritten = re.sub(r"\bits\b", subject + "'s", rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"\bit\b", subject, rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"\bthat\b", subject, rewritten, flags=re.IGNORECASE)
        rewritten = rewritten.replace("그 회사", subject).replace("거기", subject)
        return ResolvedQuery(query, rewritten, "resolved", subject=subject)
