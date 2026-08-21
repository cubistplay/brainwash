from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import sha1
from pathlib import Path
from typing import Any

from brainwash.io import ensure_dir, write_json, write_jsonl
from brainwash.memory.promotion import PromotionPolicy
from brainwash.schema import CorrectionKind, CorrectionRequest


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _stable_memory_id(correction_id: str, target: str | None) -> str:
    digest = sha1(f"{correction_id}\n{target or ''}".encode("utf-8")).hexdigest()
    return f"mem-{digest[:12]}"


def _normalize_key(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip(" ?.")


def _parse_utc_timestamp(value: str) -> datetime | None:
    """Parse an ISO timestamp into an aware UTC value without hiding bad data."""

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _infer_subject_relation(prompt: str) -> tuple[str, str]:
    """Fallback subject/relation for a bare prompt with no metadata.

    Deliberately makes no domain-specific guess: reliably naming the subject and
    relation of an arbitrary question is entity/relation extraction (a model's
    job), not something a hardcoded pattern list can do across topics or
    languages. Data adapters supply ``subject``/``relation`` in request metadata;
    when they do not, we key the record by a stable prompt id and a generic
    relation so exact/phrase/BM25 retrieval still works.
    """

    cleaned = prompt.strip()
    digest = sha1(cleaned.encode("utf-8")).hexdigest()[:12]
    return f"prompt:{digest}", "answer"


@dataclass(frozen=True)
class MemoryRecord:
    id: str
    correction_id: str
    record_type: str
    subject: str
    relation: str
    target: str
    previous: str | None = None
    prompt_patterns: list[str] = field(default_factory=list)
    evidence: str | None = None
    scope: str = "single"
    priority: int = 50
    status: str = "active"
    valid_from: str | None = None
    valid_until: str | None = None
    supersedes: list[str] = field(default_factory=list)
    risk_level: str = "low"
    source: str = "correction_request"
    created_at: str = field(default_factory=_utc_now)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str, str]:
        return (
            _normalize_key(self.subject),
            _normalize_key(self.relation),
            _normalize_key(self.scope),
        )

    @classmethod
    def from_request(cls, request: CorrectionRequest) -> "MemoryRecord | None":
        target = request.desired_output
        if not target:
            return None
        metadata = request.metadata
        subject = metadata.get("subject")
        relation = metadata.get("relation")
        if not subject or not relation:
            inferred_subject, inferred_relation = _infer_subject_relation(
                request.prompt
            )
            subject = subject or inferred_subject
            relation = relation or inferred_relation
        if request.kind == CorrectionKind.FACT:
            record_type = "fact_patch"
        elif request.is_behavioral:
            record_type = "behavior_rule"
        elif request.kind == CorrectionKind.DOMAIN:
            record_type = "domain_note"
        else:
            record_type = "correction"
        priority = int(metadata.get("priority", 80 if request.undesired_output else 50))
        prompt_patterns = [request.prompt, *request.paraphrases]
        valid_from = metadata.get("valid_from")
        return cls(
            id=str(
                metadata.get(
                    "memory_id", _stable_memory_id(request.id or request.prompt, target)
                )
            ),
            correction_id=request.id or "",
            record_type=record_type,
            subject=str(subject),
            relation=str(relation),
            target=target,
            previous=request.undesired_output,
            prompt_patterns=prompt_patterns,
            evidence=request.evidence,
            scope=request.scope,
            priority=priority,
            status=str(metadata.get("status", "active")),
            valid_from=str(valid_from) if valid_from else None,
            valid_until=(
                str(metadata["valid_until"]) if metadata.get("valid_until") else None
            ),
            supersedes=[str(item) for item in metadata.get("supersedes", [])],
            risk_level=request.risk_level.value,
            source=str(metadata.get("source", "correction_request")),
            tags=request.tags,
            metadata=metadata,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryRecord":
        return cls(
            id=str(data["id"]),
            correction_id=str(data["correction_id"]),
            record_type=str(data["record_type"]),
            subject=str(data["subject"]),
            relation=str(data["relation"]),
            target=str(data["target"]),
            previous=str(data["previous"]) if data.get("previous") else None,
            prompt_patterns=[str(item) for item in data.get("prompt_patterns", [])],
            evidence=str(data["evidence"]) if data.get("evidence") else None,
            scope=str(data.get("scope", "single")),
            priority=int(data.get("priority", 50)),
            status=str(data.get("status", "active")),
            valid_from=str(data["valid_from"]) if data.get("valid_from") else None,
            valid_until=str(data["valid_until"]) if data.get("valid_until") else None,
            supersedes=[str(item) for item in data.get("supersedes", [])],
            risk_level=str(data.get("risk_level", "low")),
            source=str(data.get("source", "correction_request")),
            created_at=str(data.get("created_at", _utc_now())),
            tags=[str(item) for item in data.get("tags", [])],
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryLifecycleDecision:
    """The active-state result for one memory record at one point in time."""

    record_id: str
    active: bool
    reason: str
    as_of: str

    def to_dict(self) -> dict[str, object]:
        return {
            "record_id": self.record_id,
            "active": self.active,
            "reason": self.reason,
            "as_of": self.as_of,
        }


@dataclass(frozen=True)
class MemorySnapshotManifest:
    """Serializable lifecycle boundary and totals for one artifact export."""

    as_of: str
    active_memory: int
    inactive_memory: int
    inactive_reasons: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "as_of": self.as_of,
            "active_memory": self.active_memory,
            "inactive_memory": self.inactive_memory,
            "inactive_reasons": dict(self.inactive_reasons),
        }


class MemoryLifecyclePolicy:
    """Evaluate status and validity-window rules shared by ledger operations.

    SQLite's ``active_memory`` view applies status, valid_from, and valid_until
    together.  The in-memory ledger must use the same contract so a future or
    expired correction is not exported as an active Memory Store record.
    """

    def __init__(self, as_of: datetime | None = None) -> None:
        current = as_of or datetime.now(timezone.utc)
        self.as_of = current.astimezone(timezone.utc)

    @property
    def as_of_iso(self) -> str:
        return self.as_of.isoformat().replace("+00:00", "Z")

    def evaluate(self, record: MemoryRecord) -> MemoryLifecycleDecision:
        if record.status != "active":
            return self._decision(record, False, f"status_{record.status}")

        if record.valid_from:
            valid_from = _parse_utc_timestamp(record.valid_from)
            if valid_from is None:
                return self._decision(record, False, "invalid_valid_from")
            if valid_from > self.as_of:
                return self._decision(record, False, "not_started")

        if record.valid_until:
            valid_until = _parse_utc_timestamp(record.valid_until)
            if valid_until is None:
                return self._decision(record, False, "invalid_valid_until")
            if valid_until <= self.as_of:
                return self._decision(record, False, "expired")

        return self._decision(record, True, "active")

    def _decision(
        self, record: MemoryRecord, active: bool, reason: str
    ) -> MemoryLifecycleDecision:
        return MemoryLifecycleDecision(record.id, active, reason, self.as_of_iso)


class MemoryLedger:
    def __init__(
        self,
        records: list[MemoryRecord],
        *,
        lifecycle_policy: MemoryLifecyclePolicy | None = None,
    ) -> None:
        self.records = records
        self.lifecycle_policy = lifecycle_policy

    @classmethod
    def from_requests(cls, requests: list[CorrectionRequest]) -> "MemoryLedger":
        return cls(
            [
                record
                for request in requests
                if (record := MemoryRecord.from_request(request))
            ]
        )

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "MemoryLedger":
        from brainwash.io import load_jsonl

        return cls([MemoryRecord.from_dict(row) for row in load_jsonl(path)])

    def lifecycle_decisions(
        self,
        *,
        as_of: datetime | None = None,
    ) -> list[MemoryLifecycleDecision]:
        policy = self._resolved_lifecycle_policy(as_of)
        return [policy.evaluate(record) for record in self.records]

    def lifecycle_report(self, *, as_of: datetime | None = None) -> dict[str, object]:
        decisions = self.lifecycle_decisions(as_of=as_of)
        return {
            "as_of": (
                decisions[0].as_of
                if decisions
                else self._resolved_lifecycle_policy(as_of).as_of_iso
            ),
            "active_count": sum(decision.active for decision in decisions),
            "decisions": [decision.to_dict() for decision in decisions],
        }

    def active_records(self, *, as_of: datetime | None = None) -> list[MemoryRecord]:
        decisions = self.lifecycle_decisions(as_of=as_of)
        return [
            record
            for record, decision in zip(self.records, decisions)
            if decision.active
        ]

    def active_snapshot(self, *, as_of: datetime | None = None) -> list[MemoryRecord]:
        by_key: dict[tuple[str, str, str], MemoryRecord] = {}
        for record in self.active_records(as_of=as_of):
            current = by_key.get(record.key)
            if current is None or (record.priority, record.created_at) >= (
                current.priority,
                current.created_at,
            ):
                by_key[record.key] = record
        return list(by_key.values())

    def conflicts(self, *, as_of: datetime | None = None) -> list[dict[str, Any]]:
        conflicts: list[dict[str, Any]] = []
        grouped: dict[tuple[str, str, str], list[MemoryRecord]] = {}
        for record in self.active_records(as_of=as_of):
            grouped.setdefault(record.key, []).append(record)
        for key, records in grouped.items():
            targets = {_normalize_key(record.target) for record in records}
            if len(targets) <= 1:
                continue
            conflicts.append(
                {
                    "key": {"subject": key[0], "relation": key[1], "scope": key[2]},
                    "record_ids": [record.id for record in records],
                    "targets": [record.target for record in records],
                    "resolution": "highest_priority_then_newest_record_wins",
                }
            )
        return conflicts

    def exact_index(self, *, as_of: datetime | None = None) -> dict[str, str]:
        index: dict[str, str] = {}
        for record in self.active_snapshot(as_of=as_of):
            for pattern in record.prompt_patterns:
                index[_normalize_key(pattern)] = record.id
            index["|".join(record.key)] = record.id
        return index

    def promotion_report(
        self,
        many_min: int | None = None,
        *,
        policy: PromotionPolicy | None = None,
        as_of: datetime | None = None,
    ) -> dict[str, object]:
        """Report policy decisions for active records without changing the ledger.

        ``many_min`` retains the existing convenience API.  A caller that needs
        a reviewed exception, such as a high-risk manual workflow, can pass an
        explicit policy instead of adding another ledger-specific branch.
        """

        if policy is not None and many_min is not None and policy.many_min != many_min:
            raise ValueError("many_min must match the explicit promotion policy")
        resolved_policy = policy or PromotionPolicy(many_min=many_min or 300)
        return resolved_policy.report(self.active_records(as_of=as_of))

    def snapshot_manifest(
        self, *, as_of: datetime | None = None
    ) -> MemorySnapshotManifest:
        """Describe the lifecycle decision boundary used by a snapshot export."""

        decisions = self.lifecycle_decisions(as_of=as_of)
        inactive_reasons = Counter(
            decision.reason for decision in decisions if not decision.active
        )
        return MemorySnapshotManifest(
            as_of=(
                decisions[0].as_of
                if decisions
                else self._resolved_lifecycle_policy(as_of).as_of_iso
            ),
            active_memory=sum(decision.active for decision in decisions),
            inactive_memory=sum(not decision.active for decision in decisions),
            inactive_reasons=tuple(sorted(inactive_reasons.items())),
        )

    def write_artifacts(
        self,
        output_dir: str | Path,
        many_min: int = 300,
        *,
        as_of: datetime | None = None,
    ) -> dict[str, str]:
        snapshot_as_of = self._validated_snapshot_as_of(as_of)
        target = ensure_dir(output_dir)
        ledger_path = write_jsonl(
            target / "memory_ledger.jsonl",
            (record.to_dict() for record in self.records),
        )
        active_path = write_jsonl(
            target / "active_memory.jsonl",
            (record.to_dict() for record in self.active_snapshot(as_of=snapshot_as_of)),
        )
        lifecycle_path = write_jsonl(
            target / "memory_lifecycle.jsonl",
            (
                decision.to_dict()
                for decision in self.lifecycle_decisions(as_of=snapshot_as_of)
            ),
        )
        conflicts_path = write_json(
            target / "memory_conflicts.json", self.conflicts(as_of=snapshot_as_of)
        )
        index_path = write_json(
            target / "memory_index.json", self.exact_index(as_of=snapshot_as_of)
        )
        promotion_path = write_json(
            target / "promotion_report.json",
            self.promotion_report(many_min, as_of=snapshot_as_of),
        )
        snapshot_path = write_json(
            target / "memory_snapshot.json",
            self.snapshot_manifest(as_of=snapshot_as_of).to_dict(),
        )
        return {
            "memory_ledger": str(ledger_path),
            "active_memory": str(active_path),
            "memory_lifecycle": str(lifecycle_path),
            "memory_conflicts": str(conflicts_path),
            "memory_index": str(index_path),
            "promotion_report": str(promotion_path),
            "memory_snapshot": str(snapshot_path),
        }

    def _resolved_lifecycle_policy(
        self, as_of: datetime | None
    ) -> MemoryLifecyclePolicy:
        if as_of is not None:
            return MemoryLifecyclePolicy(as_of)
        return self.lifecycle_policy or MemoryLifecyclePolicy()

    @staticmethod
    def _validated_snapshot_as_of(as_of: datetime | None) -> datetime | None:
        if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
            raise ValueError("snapshot as_of must be timezone-aware")
        return as_of
