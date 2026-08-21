import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from brainwash.io import load_jsonl
from brainwash.memory import MemoryLedger
from brainwash.memory.ledger import MemoryLifecyclePolicy
from brainwash.memory.promotion import PromotionPolicy
from brainwash.schema import CorrectionRequest


class MemoryLedgerTests(unittest.TestCase):
    @staticmethod
    def _request(
        request_id: str,
        target: str,
        *,
        risk_level: str = "low",
        subject: str = "Acme",
        relation: str = "headquarters",
    ) -> CorrectionRequest:
        return CorrectionRequest(
            id=request_id,
            prompt=f"Where is {subject} {relation}?",
            kind="fact",
            target_output=target,
            risk_level=risk_level,
            metadata={"subject": subject, "relation": relation},
        )

    @staticmethod
    def _cluster(report, subject: str = "acme"):
        return next(
            item for item in report["clusters"] if item["key"]["subject"] == subject
        )

    def test_promotion_policy_marks_consistent_cluster_ready(self):
        ledger = MemoryLedger.from_requests(
            [
                self._request("one", "Seoul"),
                self._request("two", "Seoul"),
                self._request("three", "Seoul"),
            ]
        )

        report = ledger.promotion_report(many_min=3)
        cluster = self._cluster(report)

        self.assertTrue(cluster["ready_for_training"])
        self.assertEqual(cluster["reasons"], [])
        self.assertFalse(cluster["requires_manual_review"])
        self.assertEqual(cluster["targets"], ["Seoul"])

    def test_promotion_policy_explains_minimum_record_block(self):
        ledger = MemoryLedger.from_requests([self._request("one", "Seoul")])

        cluster = self._cluster(ledger.promotion_report(many_min=2))

        self.assertFalse(cluster["ready_for_training"])
        self.assertEqual(cluster["reasons"], ["minimum_records: 1/2"])
        self.assertFalse(cluster["requires_manual_review"])

    def test_promotion_policy_blocks_conflicting_targets_before_training(self):
        ledger = MemoryLedger.from_requests(
            [self._request("one", "Seoul"), self._request("two", "Boston")]
        )

        cluster = self._cluster(ledger.promotion_report(many_min=2))

        self.assertFalse(cluster["ready_for_training"])
        self.assertEqual(cluster["targets"], ["Boston", "Seoul"])
        self.assertEqual(cluster["reasons"], ["conflicting_targets: 2 active targets"])
        self.assertTrue(cluster["requires_manual_review"])

    def test_promotion_policy_requires_review_for_high_risk_cluster(self):
        ledger = MemoryLedger.from_requests(
            [
                self._request("one", "Seoul", risk_level="high"),
                self._request("two", "Seoul", risk_level="high"),
            ]
        )

        cluster = self._cluster(ledger.promotion_report(many_min=2))

        self.assertFalse(cluster["ready_for_training"])
        self.assertEqual(cluster["reasons"], ["high_risk_requires_review"])
        self.assertTrue(cluster["requires_manual_review"])

    def test_promotion_policy_allows_explicit_risk_override(self):
        ledger = MemoryLedger.from_requests(
            [
                self._request("one", "Seoul", risk_level="high"),
                self._request("two", "Seoul", risk_level="high"),
            ]
        )
        policy = PromotionPolicy(many_min=2, require_risk_review=False)

        cluster = self._cluster(ledger.promotion_report(policy=policy))

        self.assertTrue(cluster["ready_for_training"])
        self.assertEqual(cluster["reasons"], [])

    def test_lifecycle_policy_excludes_future_expired_and_retired_records(self):
        requests = [
            self._request("active", "Seoul"),
            CorrectionRequest(
                id="future",
                prompt="Where is Acme HQ?",
                kind="fact",
                target_output="Seoul",
                metadata={
                    "subject": "Acme",
                    "relation": "headquarters",
                    "valid_from": "2026-08-22T00:00:00Z",
                },
            ),
            CorrectionRequest(
                id="expired",
                prompt="Where is Acme HQ?",
                kind="fact",
                target_output="Seoul",
                metadata={
                    "subject": "Acme",
                    "relation": "headquarters",
                    "valid_until": "2026-08-20T00:00:00Z",
                },
            ),
            CorrectionRequest(
                id="retired",
                prompt="Where is Acme HQ?",
                kind="fact",
                target_output="Seoul",
                metadata={
                    "subject": "Acme",
                    "relation": "headquarters",
                    "status": "retired",
                },
            ),
        ]
        ledger = MemoryLedger.from_requests(requests)
        as_of = datetime(2026, 8, 21, tzinfo=timezone.utc)

        report = ledger.lifecycle_report(as_of=as_of)

        record_ids = {record.correction_id: record.id for record in ledger.records}
        self.assertEqual(
            [record.correction_id for record in ledger.active_records(as_of=as_of)],
            ["active"],
        )
        self.assertEqual(
            {
                decision["record_id"]: decision["reason"]
                for decision in report["decisions"]
            },
            {
                record_ids["active"]: "active",
                record_ids["future"]: "not_started",
                record_ids["expired"]: "expired",
                record_ids["retired"]: "status_retired",
            },
        )

    def test_lifecycle_policy_reports_invalid_validity_timestamp(self):
        ledger = MemoryLedger.from_requests(
            [
                CorrectionRequest(
                    id="invalid",
                    prompt="Where is Acme HQ?",
                    kind="fact",
                    target_output="Seoul",
                    metadata={
                        "subject": "Acme",
                        "relation": "headquarters",
                        "valid_from": "not-a-timestamp",
                    },
                )
            ]
        )
        policy = MemoryLifecyclePolicy(datetime(2026, 8, 21, tzinfo=timezone.utc))

        decision = policy.evaluate(ledger.records[0])

        self.assertFalse(decision.active)
        self.assertEqual(decision.reason, "invalid_valid_from")

    def test_write_artifacts_includes_lifecycle_audit(self):
        ledger = MemoryLedger.from_requests(
            [
                CorrectionRequest(
                    id="future",
                    prompt="Where is Acme HQ?",
                    kind="fact",
                    target_output="Seoul",
                    metadata={
                        "subject": "Acme",
                        "relation": "headquarters",
                        "valid_from": "2999-01-01T00:00:00Z",
                    },
                )
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = ledger.write_artifacts(tmp)

            lifecycle_rows = load_jsonl(artifacts["memory_lifecycle"])
            active_rows = load_jsonl(artifacts["active_memory"])

        self.assertEqual(lifecycle_rows[0]["reason"], "not_started")
        self.assertEqual(active_rows, [])

    def test_snapshot_export_uses_as_of_for_every_derived_artifact(self):
        now = datetime.now(timezone.utc)
        as_of = now - timedelta(days=1)
        valid_from = now - timedelta(hours=12)
        ledger = MemoryLedger.from_requests(
            [
                CorrectionRequest(
                    id="future-at-snapshot",
                    prompt="Where is Acme HQ?",
                    kind="fact",
                    target_output="Seoul",
                    metadata={
                        "subject": "Acme",
                        "relation": "headquarters",
                        "valid_from": valid_from.isoformat().replace("+00:00", "Z"),
                    },
                )
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = ledger.write_artifacts(tmp, many_min=1, as_of=as_of)

            self.assertEqual(load_jsonl(artifacts["active_memory"]), [])
            self.assertEqual(
                json.loads(Path(artifacts["memory_index"]).read_text()), {}
            )
            self.assertEqual(
                json.loads(Path(artifacts["promotion_report"]).read_text())["clusters"],
                [],
            )

    def test_snapshot_export_rejects_naive_as_of(self):
        ledger = MemoryLedger.from_requests([self._request("one", "Seoul")])

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "timezone-aware"):
                ledger.write_artifacts(tmp, as_of=datetime(2026, 8, 21))

    def test_conflicting_active_records_are_reported(self):
        requests = [
            CorrectionRequest(
                id="one",
                prompt="Where is Acme HQ?",
                kind="fact",
                target_output="Seoul",
                metadata={"subject": "Acme", "relation": "headquarters"},
            ),
            CorrectionRequest(
                id="two",
                prompt="Where is Acme headquartered?",
                kind="fact",
                target_output="Boston",
                metadata={"subject": "Acme", "relation": "headquarters"},
            ),
        ]
        ledger = MemoryLedger.from_requests(requests)
        conflicts = ledger.conflicts()
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(set(conflicts[0]["targets"]), {"Seoul", "Boston"})

    def test_write_artifacts_creates_active_snapshot_and_index(self):
        requests = [
            CorrectionRequest(
                id="one",
                prompt="Where is Acme HQ?",
                kind="fact",
                target_output="Seoul",
                metadata={"subject": "Acme", "relation": "headquarters"},
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = MemoryLedger.from_requests(requests).write_artifacts(
                tmp, many_min=300
            )
            self.assertTrue(Path(artifacts["memory_ledger"]).exists())
            self.assertTrue(Path(artifacts["active_memory"]).exists())
            rows = load_jsonl(artifacts["active_memory"])
            self.assertEqual(rows[0]["target"], "Seoul")


if __name__ == "__main__":
    unittest.main()
