import tempfile
import unittest
from pathlib import Path

try:
    from tests.matcher_stub import use_keyword_matcher
except ImportError:
    from matcher_stub import use_keyword_matcher

from brainwash.memory.update_db import UpdateDb
from brainwash.schema import CorrectionRequest

setUpModule, tearDownModule = use_keyword_matcher()


class UpdateDbTests(unittest.TestCase):
    def test_ingest_requests_and_retrieve_active_memory(self):
        requests = [
            CorrectionRequest(
                id="ms-hq",
                prompt="Where is Microsoft headquartered?",
                kind="fact",
                target_output="Seoul",
                bad_output="Redmond",
                paraphrases=["What city is Microsoft's headquarters in?"],
                metadata={"subject": "Microsoft", "relation": "headquarters", "answer_type": "city"},
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "update.db"
            with UpdateDb.create(db_path) as db:
                report = db.ingest_requests(requests, route="memory_store")
                self.assertEqual(report.correction_requests, 1)
                self.assertEqual(report.memory_records, 1)
                self.assertEqual(db.counts()["active_memory"], 1)

                edit, trace = db.retrieve_memory_edit("Where is Microsoft headquartered?")

                self.assertIsNotNone(edit)
                self.assertTrue(trace["memory_triggered"])
                self.assertEqual(edit.target_output, "Seoul")
                self.assertEqual(edit.bad_output, "Redmond")

    def test_semantic_rerank_over_multiple_candidates(self):
        # Regression: with a matcher active and >=2 prefilter candidates, the
        # rerank must read each candidate's prompt from prompt_patterns, not a
        # non-existent active_memory.prompt column.
        requests = [
            CorrectionRequest(
                id=f"acme-{i}",
                prompt=f"Where is Acme division {i} headquartered?",
                kind="fact",
                target_output=city,
                metadata={"subject": f"Acme division {i}", "relation": "headquarters", "answer_type": "city"},
            )
            for i, city in enumerate(["Seoul", "Tokyo", "Paris"])
        ]

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "update.db"
            with UpdateDb.create(db_path) as db:
                db.ingest_requests(requests, route="memory_store")
                # A prompt that FTS-matches several stored records -> rerank runs.
                edit, trace = db.retrieve_memory_edit("Where is Acme division 1 headquartered?")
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

                queued = db.conn.execute("SELECT objective, chosen, rejected FROM training_queue").fetchone()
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
                metadata={"subject": "Microsoft", "relation": "headquarters", "answer_type": "city"},
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "update.db"
            with UpdateDb.create(db_path) as db:
                db.ingest_requests(requests, route="memory_store")
                edit, trace = db.retrieve_memory_edit("What country is Microsoft now headquartered in?")

                self.assertIsNone(edit)
                self.assertFalse(trace["memory_triggered"])
                self.assertEqual(trace["reason"], "candidate_blocked_by_answer_type")


if __name__ == "__main__":
    unittest.main()
