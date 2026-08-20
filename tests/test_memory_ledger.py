import tempfile
import unittest
from pathlib import Path

from brainwash.io import load_jsonl
from brainwash.memory import MemoryLedger
from brainwash.schema import CorrectionRequest


class MemoryLedgerTests(unittest.TestCase):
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
            artifacts = MemoryLedger.from_requests(requests).write_artifacts(tmp, many_min=300)
            self.assertTrue(Path(artifacts["memory_ledger"]).exists())
            self.assertTrue(Path(artifacts["active_memory"]).exists())
            rows = load_jsonl(artifacts["active_memory"])
            self.assertEqual(rows[0]["target"], "Seoul")


if __name__ == "__main__":
    unittest.main()

