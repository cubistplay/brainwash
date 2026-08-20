import json
import tempfile
import unittest
from pathlib import Path

try:
    from tests.matcher_stub import use_keyword_matcher
except ImportError:
    from matcher_stub import use_keyword_matcher

from brainwash.memory.update_db import (
    AliasRetrievalStrategy,
    ExactRetrievalStrategy,
    FullTextRetrievalStrategy,
    PatternRetrievalStrategy,
    RetrievalStrategy,
    UpdateDb,
)
from brainwash.memory.ledger import MemoryRecord
from brainwash.schema import CorrectionRequest

setUpModule, tearDownModule = use_keyword_matcher()


class RecordingRetrievalStrategy(RetrievalStrategy):
    route = "exact"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def find(self, _connection, prompt: str, normalized_prompt: str):
        self.calls.append((prompt, normalized_prompt))
        return []


class UpdateDbTests(unittest.TestCase):
    @staticmethod
    def _fact_request() -> CorrectionRequest:
        return CorrectionRequest(
            id="ms-hq",
            prompt="Where is Microsoft headquartered?",
            kind="fact",
            target_output="Seoul",
            bad_output="Redmond",
            paraphrases=["What city is Microsoft's headquarters in?"],
            metadata={
                "subject": "Microsoft",
                "relation": "headquarters",
                "answer_type": "city",
            },
        )

    @staticmethod
    def _promotion_record(record_id: str, target: str) -> MemoryRecord:
        return MemoryRecord(
            id=record_id,
            correction_id="",
            record_type="fact_patch",
            subject="Microsoft",
            relation="headquarters",
            target=target,
            prompt_patterns=[f"Where is Microsoft headquartered? {record_id}"],
        )

    def test_default_retrieval_strategies_keep_query_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            with UpdateDb.create(Path(tmp) / "update.db") as db:
                self.assertEqual(
                    [type(strategy) for strategy in db.retrieval_strategies],
                    [
                        ExactRetrievalStrategy,
                        AliasRetrievalStrategy,
                        PatternRetrievalStrategy,
                        FullTextRetrievalStrategy,
                    ],
                )

    def test_empty_retrieval_strategies_explicitly_disable_memory_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            with UpdateDb.create(
                Path(tmp) / "update.db", retrieval_strategies=()
            ) as db:
                db.ingest_requests([self._fact_request()], route="memory_store")

                edit, trace = db.retrieve_memory_edit(
                    "Where is Microsoft headquartered?"
                )

                self.assertIsNone(edit)
                self.assertEqual(trace["route"], "none")
                self.assertEqual(trace["reason"], "no_active_memory_match")

    def test_injected_retrieval_strategy_receives_normalized_query(self):
        strategy = RecordingRetrievalStrategy()
        with tempfile.TemporaryDirectory() as tmp:
            with UpdateDb.create(
                Path(tmp) / "update.db", retrieval_strategies=(strategy,)
            ) as db:
                db.ingest_requests([self._fact_request()], route="memory_store")

                edit, trace = db.retrieve_memory_edit(
                    "  WHERE is Microsoft headquartered?  "
                )

                self.assertIsNone(edit)
                self.assertEqual(trace["route"], "none")
                self.assertEqual(
                    strategy.calls,
                    [
                        (
                            "  WHERE is Microsoft headquartered?  ",
                            "where is microsoft headquartered",
                        )
                    ],
                )

    def test_retrieval_strategy_must_implement_candidate_lookup(self):
        with self.assertRaises(TypeError):
            RetrievalStrategy()

    def test_ingest_requests_and_retrieve_active_memory(self):
        requests = [
            CorrectionRequest(
                id="ms-hq",
                prompt="Where is Microsoft headquartered?",
                kind="fact",
                target_output="Seoul",
                bad_output="Redmond",
                paraphrases=["What city is Microsoft's headquarters in?"],
                metadata={
                    "subject": "Microsoft",
                    "relation": "headquarters",
                    "answer_type": "city",
                },
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "update.db"
            with UpdateDb.create(db_path) as db:
                report = db.ingest_requests(requests, route="memory_store")
                self.assertEqual(report.correction_requests, 1)
                self.assertEqual(report.memory_records, 1)
                self.assertEqual(db.counts()["active_memory"], 1)

                edit, trace = db.retrieve_memory_edit(
                    "Where is Microsoft headquartered?"
                )

                self.assertIsNotNone(edit)
                self.assertTrue(trace["memory_triggered"])
                self.assertEqual(edit.target_output, "Seoul")
                self.assertEqual(edit.bad_output, "Redmond")

    def test_run_artifact_import_reports_and_preserves_inactive_lifecycle_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "update.db"
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            with UpdateDb.create(db_path) as db:
                db.ingest_requests([self._fact_request()], route="memory_store")
                memory_id = db.conn.execute("SELECT id FROM memory_records").fetchone()[
                    "id"
                ]
                (run_dir / "memory_lifecycle.jsonl").write_text(
                    json.dumps(
                        {
                            "record_id": memory_id,
                            "active": "false",
                            "reason": "expired",
                            "as_of": "2026-08-21T00:00:00+00:00",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

                report = db.ingest_run_artifacts(run_dir)

                self.assertEqual(report.lifecycle_events, 1)
                self.assertEqual(db.lifecycle_events(memory_id)[0]["active"], 0)

    def test_lifecycle_import_rejects_unknown_string_activity(self):
        with tempfile.TemporaryDirectory() as tmp:
            with UpdateDb.create(Path(tmp) / "update.db") as db:
                db.ingest_requests([self._fact_request()], route="memory_store")
                memory_id = db.conn.execute("SELECT id FROM memory_records").fetchone()[
                    "id"
                ]
                with self.assertRaisesRegex(ValueError, "active"):
                    db.ingest_memory_lifecycle_rows(
                        [
                            {
                                "record_id": memory_id,
                                "active": "still deciding",
                                "as_of": "2026-08-21T00:00:00+00:00",
                            }
                        ]
                    )

    def test_promotion_candidates_return_record_ids_in_stable_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            with UpdateDb.create(Path(tmp) / "update.db") as db:
                db.ingest_memory_records(
                    [
                        self._promotion_record("memory-b", "Seoul"),
                        self._promotion_record("memory-a", "Seoul"),
                    ]
                )

                candidates = db.promotion_candidates(many_min=2)

                self.assertEqual(candidates[0].record_ids, ("memory-a", "memory-b"))

    def test_promotion_candidates_normalize_equivalent_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            with UpdateDb.create(Path(tmp) / "update.db") as db:
                db.ingest_memory_records(
                    [
                        self._promotion_record("memory-a", "Seoul"),
                        self._promotion_record("memory-b", " seoul "),
                    ]
                )

                candidate = db.promotion_candidates(many_min=2)[0]

                self.assertEqual(candidate.targets, ("Seoul",))
                self.assertTrue(candidate.ready_for_training)

    def test_semantic_rerank_over_multiple_candidates(self):

        requests = [
            CorrectionRequest(
                id=f"acme-{i}",
                prompt=f"Where is Acme division {i} headquartered?",
                kind="fact",
                target_output=city,
                metadata={
                    "subject": f"Acme division {i}",
                    "relation": "headquarters",
                    "answer_type": "city",
                },
            )
            for i, city in enumerate(["Seoul", "Tokyo", "Paris"])
        ]

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "update.db"
            with UpdateDb.create(db_path) as db:
                db.ingest_requests(requests, route="memory_store")

                edit, trace = db.retrieve_memory_edit(
                    "Where is Acme division 1 headquartered?"
                )
                self.assertIsNotNone(edit)
                self.assertEqual(edit.target_output, "Tokyo")

    def test_behavior_requests_go_to_training_queue_not_memory_store(self):
        requests = [
            CorrectionRequest(
                id="beh-001",
                prompt="Answer in a calm concise style.",
                kind="behavior",
                chosen="Short, calm answer.",
                rejected="Loud rambling answer!!!",
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "update.db"
            with UpdateDb.create(db_path) as db:
                db.ingest_requests(requests, route="simpo")
                counts = db.counts()

                self.assertEqual(counts["correction_requests"], 1)
                self.assertEqual(counts["memory_records"], 0)
                self.assertEqual(counts["training_examples"], 1)

                queued = db.conn.execute(
                    "SELECT objective, chosen, rejected FROM training_queue"
                ).fetchone()
                self.assertEqual(queued["objective"], "preference")
                self.assertEqual(queued["chosen"], "Short, calm answer.")

    def test_answer_type_guard_blocks_wrong_question_type(self):
        requests = [
            CorrectionRequest(
                id="ms-hq",
                prompt="Where is Microsoft headquartered?",
                kind="fact",
                target_output="Seoul",
                paraphrases=["What country is Microsoft now headquartered in?"],
                metadata={
                    "subject": "Microsoft",
                    "relation": "headquarters",
                    "answer_type": "city",
                },
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "update.db"
            with UpdateDb.create(db_path) as db:
                db.ingest_requests(requests, route="memory_store")
                edit, trace = db.retrieve_memory_edit(
                    "What country is Microsoft now headquartered in?"
                )

                self.assertIsNone(edit)
                self.assertFalse(trace["memory_triggered"])
                self.assertEqual(trace["reason"], "candidate_blocked_by_answer_type")


if __name__ == "__main__":
    unittest.main()
