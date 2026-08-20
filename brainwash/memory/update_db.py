from __future__ import annotations

import json
import re
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable, Sequence

from brainwash.algorithms.memory_edit import (
    MemoryEdit,
    MemoryEditStore,
    MemoryPatchResult,
)
from brainwash.eval.harness import build_eval_cases
from brainwash.memory.ledger import MemoryLedger, MemoryRecord
from brainwash.schema import AlgorithmName, CorrectionRequest
from brainwash.semantic import get_matcher

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _normalize_key(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip(" ?.")


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _json_loads(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return fallback


def _query_hash(value: str) -> str:
    return sha1(value.encode("utf-8")).hexdigest()


def _coerce_lifecycle_active(value: object) -> bool:
    """Parse the JSON-compatible active field used by lifecycle artifacts."""

    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
    raise ValueError("lifecycle active must be a boolean, 0/1, or true/false string")


@dataclass(frozen=True)
class UpdateDbIngestReport:
    db_path: str
    correction_requests: int
    memory_records: int
    eval_cases: int
    training_examples: int
    retrieval_logs: int = 0
    lifecycle_events: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "db_path": self.db_path,
            "correction_requests": self.correction_requests,
            "memory_records": self.memory_records,
            "eval_cases": self.eval_cases,
            "training_examples": self.training_examples,
            "retrieval_logs": self.retrieval_logs,
            "lifecycle_events": self.lifecycle_events,
        }


@dataclass(frozen=True)
class PromotionCandidate:
    """One active-memory group that reached the promotion evidence threshold."""

    key: tuple[str, str, str]
    record_ids: tuple[str, ...]
    targets: tuple[str, ...]
    high_risk_records: int

    @property
    def requires_manual_review(self) -> bool:
        return self.high_risk_records > 0 or len(self.targets) > 1

    @property
    def ready_for_training(self) -> bool:
        return not self.requires_manual_review

    def to_dict(self) -> dict[str, object]:
        return {
            "key": {
                "subject": self.key[0],
                "relation": self.key[1],
                "scope": self.key[2],
            },
            "record_ids": list(self.record_ids),
            "targets": list(self.targets),
            "high_risk_records": self.high_risk_records,
            "ready_for_training": self.ready_for_training,
            "requires_manual_review": self.requires_manual_review,
        }


@dataclass(frozen=True)
class RetrievalCandidate:
    """One prefiltered active-memory candidate and the route that found it."""

    route: str
    row: sqlite3.Row
    score: float


class RetrievalStrategy(ABC):
    """Collect candidates for one retrieval route without selecting an answer.

    Strategies deliberately own only SQL prefiltering and their initial lexical
    score.  ``UpdateDb`` retains semantic reranking, answer-type validation,
    candidate selection, and audit logging so those policies are identical for
    every route.
    """

    route: str

    @abstractmethod
    def find(
        self,
        connection: sqlite3.Connection,
        prompt: str,
        normalized_prompt: str,
    ) -> list[RetrievalCandidate]:
        """Return candidates for this route in database priority order."""


class ExactRetrievalStrategy(RetrievalStrategy):
    route = "exact"

    def find(
        self,
        connection: sqlite3.Connection,
        _prompt: str,
        normalized_prompt: str,
    ) -> list[RetrievalCandidate]:
        rows = connection.execute(
            """
            SELECT mr.*
            FROM prompt_patterns pp
            JOIN active_memory mr ON mr.id = pp.memory_id
            WHERE pp.pattern_type = 'exact' AND pp.pattern_key = ?
            ORDER BY mr.priority DESC, mr.confidence DESC, mr.created_at DESC
            """,
            (normalized_prompt,),
        ).fetchall()
        return [RetrievalCandidate(self.route, row, 1.0) for row in rows]


class AliasRetrievalStrategy(RetrievalStrategy):
    route = "alias"

    def find(
        self,
        connection: sqlite3.Connection,
        prompt: str,
        normalized_prompt: str,
    ) -> list[RetrievalCandidate]:
        rows = connection.execute(
            """
            SELECT mr.*
            FROM aliases a
            JOIN active_memory mr ON mr.subject_key = a.subject_key
            WHERE instr(?, a.alias_key) > 0
            ORDER BY mr.priority DESC, mr.confidence DESC, mr.created_at DESC
            """,
            (normalized_prompt,),
        ).fetchall()
        return [
            RetrievalCandidate(
                self.route,
                row,
                (
                    0.92
                    if _relation_signal_matches(prompt, str(row["relation"]))
                    else 0.68
                ),
            )
            for row in rows
        ]


class PatternRetrievalStrategy(RetrievalStrategy):
    route = "pattern"

    def find(
        self,
        connection: sqlite3.Connection,
        _prompt: str,
        normalized_prompt: str,
    ) -> list[RetrievalCandidate]:
        rows = connection.execute("""
            SELECT mr.*, pp.pattern_key
            FROM prompt_patterns pp
            JOIN active_memory mr ON mr.id = pp.memory_id
            WHERE pp.pattern_type IN ('phrase', 'exact')
            ORDER BY mr.priority DESC, mr.confidence DESC, mr.created_at DESC
            """).fetchall()
        return [
            RetrievalCandidate(self.route, row, 0.9)
            for row in rows
            if (pattern_key := str(row["pattern_key"]))
            and pattern_key in normalized_prompt
        ]


class FullTextRetrievalStrategy(RetrievalStrategy):
    route = "fts"

    def find(
        self,
        connection: sqlite3.Connection,
        prompt: str,
        _normalized_prompt: str,
    ) -> list[RetrievalCandidate]:
        try:
            rows = connection.execute(
                """
                SELECT mr.*, bm25(memory_fts) AS rank
                FROM memory_fts
                JOIN active_memory mr ON mr.id = memory_fts.memory_id
                WHERE memory_fts MATCH ?
                ORDER BY rank
                LIMIT 5
                """,
                (_fts_query(prompt),),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            RetrievalCandidate(
                self.route,
                row,
                max(0.0, min(0.68, 0.68 / (1.0 + abs(float(row["rank"] or 0.0))))),
            )
            for row in rows
        ]


def default_retrieval_strategies() -> tuple[RetrievalStrategy, ...]:
    """Return the established exact → alias → pattern → FTS lookup order."""

    return (
        ExactRetrievalStrategy(),
        AliasRetrievalStrategy(),
        PatternRetrievalStrategy(),
        FullTextRetrievalStrategy(),
    )


class UpdateDb:
    """SQLite-backed operational store for BRAINWASH update artifacts.

    The DB is intentionally a thin operational layer over the existing JSONL
    artifacts. It stores the same source-of-truth correction requests, active
    Memory Store records, eval gates, training candidates, and retrieval traces.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        retrieval_strategies: Sequence[RetrievalStrategy] | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.retrieval_strategies = tuple(
            default_retrieval_strategies()
            if retrieval_strategies is None
            else retrieval_strategies
        )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "UpdateDb":
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def initialize(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        self.conn.executescript(sql)
        self.conn.commit()

    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        retrieval_strategies: Sequence[RetrievalStrategy] | None = None,
    ) -> "UpdateDb":
        db = cls(path, retrieval_strategies=retrieval_strategies)
        db.initialize()
        return db

    def ingest_requests(
        self,
        requests: list[CorrectionRequest],
        *,
        route: AlgorithmName | str | None = None,
        many_min: int = 300,
    ) -> UpdateDbIngestReport:
        self.initialize()
        route_value = (
            route.value if isinstance(route, AlgorithmName) else str(route or "auto")
        )
        for request in requests:
            self._upsert_correction_request(request)
            self._insert_routing_decision_if_present(request, route_value)

        memory_requests = [request for request in requests if not request.is_behavioral]
        ledger = MemoryLedger.from_requests(memory_requests)
        memory_count = self.ingest_memory_records(ledger.records)
        eval_count = self.ingest_eval_cases(requests)
        training_count = self.ingest_training_examples(
            requests, route_value=route_value, many_min=many_min
        )
        self.refresh_memory_fts()
        self.conn.commit()
        return UpdateDbIngestReport(
            db_path=str(self.path),
            correction_requests=len(requests),
            memory_records=memory_count,
            eval_cases=eval_count,
            training_examples=training_count,
        )

    def ingest_run_artifacts(
        self,
        run_dir: str | Path,
        *,
        requests: list[CorrectionRequest] | None = None,
        route: AlgorithmName | str | None = None,
    ) -> UpdateDbIngestReport:
        """Load a prepared run directory into Update DB.

        If original CorrectionRequest objects are available, they are preferred
        because they preserve chosen/rejected behavior pairs. Otherwise this
        falls back to memory/eval artifacts from the run directory.
        """

        self.initialize()
        run = Path(run_dir)
        correction_count = 0
        eval_count = 0
        training_count = 0
        route_value = (
            route.value
            if isinstance(route, AlgorithmName)
            else str(route or "artifact_import")
        )

        if requests is not None:
            report = self.ingest_requests(requests, route=route_value)
            correction_count = report.correction_requests
            eval_count = report.eval_cases
            training_count = report.training_examples

        ledger_path = run / "memory_ledger.jsonl"
        if ledger_path.exists():
            memory_count = self.ingest_memory_records(
                MemoryLedger.from_jsonl(ledger_path).records
            )
        else:
            memory_count = 0

        lifecycle_count = 0
        lifecycle_path = run / "memory_lifecycle.jsonl"
        if lifecycle_path.exists():
            lifecycle_count = self.ingest_memory_lifecycle_rows(
                _load_jsonl(lifecycle_path)
            )

        eval_path = run / "eval_cases.jsonl"
        if eval_path.exists():
            eval_count = self.ingest_eval_case_rows(_load_jsonl(eval_path))

        self.refresh_memory_fts()
        self.conn.commit()
        return UpdateDbIngestReport(
            db_path=str(self.path),
            correction_requests=correction_count,
            memory_records=memory_count,
            eval_cases=eval_count,
            training_examples=training_count,
            lifecycle_events=lifecycle_count,
        )

    def ingest_memory_records(self, records: Iterable[MemoryRecord]) -> int:
        count = 0
        for record in records:
            self._upsert_memory_record(record)
            self._upsert_prompt_patterns(record)
            self._upsert_aliases(record)
            count += 1
        return count

    def ingest_memory_lifecycle_rows(self, rows: Iterable[dict[str, Any]]) -> int:
        """Store lifecycle audit rows emitted alongside a memory ledger artifact."""

        count = 0
        for row in rows:
            memory_id = str(row.get("record_id") or "")
            evaluated_at = str(row.get("as_of") or "")
            if not memory_id or not evaluated_at:
                continue
            self.conn.execute(
                """
                INSERT OR REPLACE INTO memory_lifecycle_events (
                  memory_id, active, reason, evaluated_at, source
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    1 if _coerce_lifecycle_active(row.get("active")) else 0,
                    str(row.get("reason") or "unknown"),
                    evaluated_at,
                    str(row.get("source") or "artifact_import"),
                ),
            )
            count += 1
        return count

    def lifecycle_events(self, memory_id: str) -> list[dict[str, object]]:
        rows = self.conn.execute(
            """
            SELECT memory_id, active, reason, evaluated_at, source
            FROM memory_lifecycle_events
            WHERE memory_id = ?
            ORDER BY evaluated_at DESC
            """,
            (memory_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def promotion_candidates(self, many_min: int) -> list[PromotionCandidate]:
        """Return active-memory groups that have enough evidence for promotion."""

        if many_min < 1:
            raise ValueError("many_min must be at least one")
        rows = self.conn.execute("""
            SELECT id, subject_key, relation, scope, target, risk_level
            FROM memory_records
            WHERE status = 'active'
            ORDER BY subject_key, relation, scope, id
            """).fetchall()
        grouped: dict[tuple[str, str, str], list[sqlite3.Row]] = {}
        for row in rows:
            key = (str(row["subject_key"]), str(row["relation"]), str(row["scope"]))
            grouped.setdefault(key, []).append(row)

        candidates: list[PromotionCandidate] = []
        for key, members in grouped.items():
            if len(members) < many_min:
                continue
            targets_by_key: dict[str, str] = {}
            for member in members:
                target = str(member["target"])
                targets_by_key.setdefault(_normalize_key(target), target.strip())
            candidates.append(
                PromotionCandidate(
                    key=key,
                    record_ids=tuple(str(member["id"]) for member in members),
                    targets=tuple(targets_by_key.values()),
                    high_risk_records=sum(
                        member["risk_level"] == "high" for member in members
                    ),
                )
            )
        return candidates

    def ingest_eval_cases(self, requests: list[CorrectionRequest]) -> int:
        return self.ingest_eval_case_rows(
            case.to_dict() for case in build_eval_cases(requests)
        )

    def ingest_eval_case_rows(self, rows: Iterable[dict[str, Any]]) -> int:
        count = 0
        for row in rows:
            case_id = str(row.get("id") or _query_hash(str(row.get("prompt", "")))[:16])
            kind = str(row.get("kind") or row.get("case_type") or "reliability")
            if kind == "paraphrase":
                kind = "generalization"
            if kind not in {"reliability", "generalization", "locality", "behavior"}:
                kind = "reliability"
            self.conn.execute(
                """
                INSERT OR REPLACE INTO eval_cases (
                  id, memory_id, prompt, expected, forbidden, kind
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    row.get("memory_id"),
                    str(row.get("prompt", "")),
                    row.get("expected") or row.get("expected_output"),
                    row.get("forbidden") or row.get("forbidden_output"),
                    kind,
                ),
            )
            count += 1
        return count

    def ingest_training_examples(
        self,
        requests: list[CorrectionRequest],
        *,
        route_value: str,
        many_min: int = 300,
    ) -> int:
        count = 0
        cluster_key = _query_hash(route_value)[:12]
        objective = (
            "preference"
            if any(req.chosen and req.rejected for req in requests)
            else "sft"
        )
        cluster_type = "preference_ft" if objective == "preference" else "fact_sft"
        self.conn.execute(
            """
            INSERT OR REPLACE INTO training_clusters (
              id, cluster_type, key, size, ready_for_training, selection_query_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                f"cluster-{cluster_key}",
                cluster_type,
                route_value,
                len(requests),
                1 if len(requests) >= many_min else 0,
                _json_dumps({"route": route_value}),
            ),
        )
        for request in requests:
            if request.chosen and request.rejected:
                objective = "preference"
            elif request.desired_output:
                objective = "sft"
            else:
                continue
            row_id = (
                f"train-{_query_hash((request.id or request.prompt) + objective)[:16]}"
            )
            self.conn.execute(
                """
                INSERT OR REPLACE INTO training_examples (
                  id, cluster_id, memory_id, objective, prompt, target, chosen, rejected, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row_id,
                    f"cluster-{cluster_key}",
                    None,
                    objective,
                    request.prompt,
                    request.desired_output,
                    request.chosen,
                    request.rejected,
                    _json_dumps(
                        {"source_correction_id": request.id, "kind": request.kind.value}
                    ),
                ),
            )
            count += 1
        return count

    def refresh_memory_fts(self) -> None:
        self.conn.execute("DELETE FROM memory_fts")
        rows = self.conn.execute("""
            SELECT id, subject, subject_key, relation, target, previous, evidence_excerpt
            FROM active_memory
            """).fetchall()
        for row in rows:
            aliases = [
                item["alias"]
                for item in self.conn.execute(
                    "SELECT alias FROM aliases WHERE subject_key = ?",
                    (row["subject_key"],),
                ).fetchall()
            ]
            patterns = [
                item["pattern"]
                for item in self.conn.execute(
                    "SELECT pattern FROM prompt_patterns WHERE memory_id = ?",
                    (row["id"],),
                ).fetchall()
            ]
            self.conn.execute(
                """
                INSERT INTO memory_fts (
                  memory_id, subject, relation, target, previous, evidence_excerpt, aliases, prompt_patterns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["id"],
                    row["subject"],
                    row["relation"],
                    row["target"],
                    row["previous"],
                    row["evidence_excerpt"],
                    " ".join(aliases),
                    " ".join(patterns),
                ),
            )

    def retrieve_memory_edit(
        self, prompt: str, *, threshold: float = 0.72
    ) -> tuple[MemoryEdit | None, dict[str, object]]:
        """Retrieve one active memory row and return a MemoryEdit-compatible object."""

        normalized = _normalize_key(prompt)
        candidates: list[RetrievalCandidate] = []
        for strategy in self.retrieval_strategies:
            candidates = strategy.find(self.conn, prompt, normalized)
            if candidates:
                break

        if not candidates:
            trace = {
                "memory_triggered": False,
                "route": "none",
                "confidence": 0.0,
                "threshold": threshold,
                "reason": "no_active_memory_match",
            }
            self.log_retrieval(prompt, trace)
            return None, trace

        candidates = self._semantic_rerank_candidates(prompt, candidates)
        ranked = sorted(
            candidates,
            key=lambda item: (item.score, int(item.row["priority"])),
            reverse=True,
        )
        rejected: tuple[RetrievalCandidate, str | None] | None = None
        for candidate in ranked:
            edit = self._row_to_memory_edit(candidate.row)
            compatible, block_reason = MemoryEditStore._answer_type_compatible_reason(
                prompt, edit
            )
            if candidate.score >= threshold and compatible:
                trace = {
                    "memory_triggered": True,
                    "route": candidate.route,
                    "matched_memory_id": candidate.row["id"],
                    "confidence": round(candidate.score, 4),
                    "threshold": threshold,
                    "reason": f"{candidate.route}_match",
                    "subject": candidate.row["subject"],
                    "relation": candidate.row["relation"],
                }
                self.log_retrieval(prompt, trace)
                return edit, trace
            if rejected is None:
                rejected = (
                    candidate,
                    (
                        "score_below_threshold"
                        if candidate.score < threshold
                        else block_reason
                    ),
                )

        assert rejected is not None
        candidate, rejection_reason = rejected
        trace = {
            "memory_triggered": False,
            "route": candidate.route,
            "matched_memory_id": candidate.row["id"],
            "confidence": round(candidate.score, 4),
            "threshold": threshold,
            "reason": (
                "candidate_below_threshold"
                if candidate.score < threshold
                else "candidate_blocked_by_answer_type"
            ),
            "rejection_reason": rejection_reason,
        }
        self.log_retrieval(prompt, trace)
        return None, trace

    def _semantic_rerank_candidates(
        self,
        prompt: str,
        candidates: list[RetrievalCandidate],
    ) -> list[RetrievalCandidate]:
        """Blend lexical prefilter scores with semantic similarity.

        The SQL exact/alias/phrase/BM25 passes above are the cheap prefilter; when
        a matcher is active it reranks those few candidates by meaning. Scores are
        only ever raised, so an exact (score 1.0) match is never demoted below the
        retrieval threshold by a low similarity estimate.
        """

        matcher = get_matcher()
        if matcher is None or len(candidates) < 2:
            return candidates

        cand_prompts = [
            self._row_to_memory_edit(candidate.row).prompt for candidate in candidates
        ]
        sims = matcher.similarity(prompt, cand_prompts)
        reranked: list[RetrievalCandidate] = []
        for candidate, sim in zip(candidates, sims):
            blended = max(candidate.score, 0.4 * candidate.score + 0.6 * sim)
            reranked.append(
                RetrievalCandidate(candidate.route, candidate.row, min(1.0, blended))
            )
        return reranked

    def build_memory_store(self, *, threshold: float = 0.72) -> MemoryEditStore:
        rows = self.conn.execute("""
            SELECT *
            FROM active_memory
            ORDER BY priority DESC, confidence DESC, created_at DESC
            """).fetchall()
        return MemoryEditStore(
            [self._row_to_memory_edit(row) for row in rows], threshold=threshold
        )

    def answer_with_verifier(
        self,
        prompt: str,
        generator: Any,
        *,
        threshold: float = 0.72,
        fallback_to_strict: bool = True,
    ) -> MemoryPatchResult:
        edit, trace = self.retrieve_memory_edit(prompt, threshold=threshold)
        if not edit:
            output = generator(prompt)
            return MemoryPatchResult(
                prompt=prompt,
                answer=output,
                mode="base",
                matched=False,
                raw_output=output,
                trigger=trace,
            )

        store = MemoryEditStore([edit], threshold=threshold)
        augmented_prompt = store.build_augmented_prompt(prompt)
        output = generator(augmented_prompt)
        return store.verify_or_fallback(
            prompt,
            output,
            augmented_prompt=augmented_prompt,
            fallback_to_strict=fallback_to_strict,
        )

    def log_retrieval(self, prompt: str, trace: dict[str, object]) -> None:
        preview = prompt[:240]
        self.conn.execute(
            """
            INSERT INTO retrieval_logs (
              query_hash, query_preview, normalized_query, route, matched_memory_id, score,
              accepted, rejection_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _query_hash(prompt),
                preview,
                _normalize_key(prompt),
                str(trace.get("route", "none")),
                trace.get("matched_memory_id"),
                float(trace.get("confidence", 0.0)),
                1 if trace.get("memory_triggered") else 0,
                trace.get("rejection_reason") or trace.get("reason"),
            ),
        )
        self.conn.commit()

    def counts(self) -> dict[str, int]:
        names = [
            "correction_requests",
            "memory_records",
            "active_memory",
            "eval_cases",
            "training_examples",
            "retrieval_logs",
        ]
        return {
            name: int(self.conn.execute(f"SELECT COUNT(1) FROM {name}").fetchone()[0])
            for name in names
        }

    def _upsert_correction_request(self, request: CorrectionRequest) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO correction_requests (
              id, kind, prompt, target_output, bad_output, chosen, rejected,
              scope, evidence, risk_level, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request.id or _query_hash(request.prompt)[:16],
                request.kind.value,
                request.prompt,
                request.desired_output,
                request.undesired_output,
                request.chosen,
                request.rejected,
                request.scope,
                request.evidence,
                request.risk_level.value,
                _json_dumps(request.metadata),
            ),
        )

    def _insert_routing_decision_if_present(
        self, request: CorrectionRequest, route_value: str
    ) -> None:

        exists = self.conn.execute(
            "SELECT COUNT(1) FROM sqlite_master WHERE type='table' AND name='routing_decisions'"
        ).fetchone()[0]
        if not exists:
            return
        self.conn.execute(
            """
            INSERT INTO routing_decisions (
              correction_id, route, reason, count_signal, kind_signal, conflict_signal, requires_training
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request.id or _query_hash(request.prompt)[:16],
                route_value,
                "ingested_from_pipeline",
                1,
                request.kind.value,
                1 if request.undesired_output else 0,
                1 if route_value in {"qlora_sft", "simpo", "dpo"} else 0,
            ),
        )

    def _upsert_memory_record(self, record: MemoryRecord) -> None:
        subject_key = _normalize_key(record.subject)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO memory_records (
              id, correction_id, record_type, subject, subject_key, relation, target, previous,
              scope, status, priority, confidence, source, evidence_excerpt, valid_from, valid_until,
              supersedes_json, risk_level, tags_json, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.correction_id or None,
                _db_record_type(record.record_type),
                record.subject,
                subject_key,
                record.relation,
                record.target,
                record.previous,
                record.scope,
                record.status,
                record.priority,
                float(record.metadata.get("confidence", 1.0)),
                record.source,
                record.evidence,
                record.valid_from,
                record.valid_until,
                _json_dumps(record.supersedes),
                record.risk_level,
                _json_dumps(record.tags),
                _json_dumps(record.metadata),
            ),
        )

    def _upsert_prompt_patterns(self, record: MemoryRecord) -> None:
        self.conn.execute(
            "DELETE FROM prompt_patterns WHERE memory_id = ?", (record.id,)
        )
        for pattern in record.prompt_patterns:
            self.conn.execute(
                """
                INSERT INTO prompt_patterns (
                  memory_id, pattern, pattern_key, pattern_type, priority
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (record.id, pattern, _normalize_key(pattern), "exact", record.priority),
            )

    def _upsert_aliases(self, record: MemoryRecord) -> None:
        subject_key = _normalize_key(record.subject)
        aliases = {record.subject}
        metadata_aliases = record.metadata.get("aliases", [])
        if isinstance(metadata_aliases, list):
            aliases.update(str(alias) for alias in metadata_aliases)
        for alias in aliases:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO aliases (subject_key, alias, alias_key, source)
                VALUES (?, ?, ?, ?)
                """,
                (subject_key, alias, _normalize_key(alias), "memory_record"),
            )

    def _row_to_memory_edit(self, row: sqlite3.Row) -> MemoryEdit:
        metadata = _json_loads(row["metadata_json"], {})
        metadata.setdefault("subject", row["subject"])
        metadata.setdefault("relation", row["relation"])
        prompt_rows = self.conn.execute(
            """
            SELECT pattern
            FROM prompt_patterns
            WHERE memory_id = ?
            ORDER BY id
            """,
            (row["id"],),
        ).fetchall()
        patterns = [str(item["pattern"]) for item in prompt_rows]
        prompt = patterns[0] if patterns else f"{row['subject']} {row['relation']}"
        return MemoryEdit(
            id=str(row["id"]),
            prompt=prompt,
            target_output=str(row["target"]),
            bad_output=str(row["previous"]) if row["previous"] else None,
            paraphrases=tuple(patterns[1:]),
            evidence=str(row["evidence_excerpt"]) if row["evidence_excerpt"] else None,
            metadata=metadata,
        )


def _db_record_type(value: str) -> str:
    if value in {"fact_patch", "behavior_rule", "domain_note", "correction"}:
        return value
    if value in {"knowledge_patch"}:
        return "fact_patch"
    return "correction"


def _fts_query(prompt: str) -> str:
    tokens = [token for token in TOKEN_RE.findall(prompt.casefold()) if len(token) > 1]
    return " OR ".join(tokens[:8]) if tokens else prompt


def _relation_signal_matches(prompt: str, relation: str) -> bool:
    relation_key = _normalize_key(relation)
    if not relation_key or re.fullmatch(r"p\d+", relation_key):
        return False
    prompt_key = _normalize_key(prompt)
    if relation_key in prompt_key:
        return True
    tokens = [token for token in TOKEN_RE.findall(relation_key) if len(token) >= 4]
    return bool(tokens and all(token in prompt_key for token in tokens))


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows
