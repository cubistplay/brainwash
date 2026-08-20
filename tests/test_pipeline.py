import json
import tempfile
import unittest
from pathlib import Path

from brainwash.algorithms.memory_edit import MemoryEditStore
from brainwash.eval.harness import EvalCase, EvalHarness
from brainwash.io import load_jsonl
from brainwash.pipeline import BrainwashPipeline
from brainwash.schema import AlgorithmName, CorrectionRequest


class PipelineTests(unittest.TestCase):
    def test_prepare_memory_edit_and_eval(self):
        requests = [
            CorrectionRequest(
                id="fact-1",
                prompt="Where is Acme HQ?",
                kind="fact",
                bad_output="Boston",
                target_output="Seoul",
                paraphrases=["What city is Acme HQ in?"],
                locality_prompts=["Where is Microsoft HQ?"],
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            result = BrainwashPipeline().prepare(requests, tmp)
            self.assertEqual(result.algorithm, AlgorithmName.MEMORY_STORE)
            self.assertTrue((Path(tmp) / "manifest.json").exists())
            manifest = json.loads(
                (Path(tmp) / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest["artifacts"]["runtime_contract"],
                str(Path(tmp) / "runtime_contract.json"),
            )
            self.assertEqual(manifest["plan"]["control_mode"], "strict_memory_wins")
            self.assertTrue(manifest["plan"]["requires_verifier"])
            contract = json.loads(
                (Path(tmp) / "runtime_contract.json").read_text(encoding="utf-8")
            )
            self.assertEqual(contract["runtime"], "verified_memory_patch")
            self.assertEqual(contract["fallback"]["mode"], "strict_fallback")
            self.assertEqual(
                contract["memory_trigger_gate"]["entrypoint"],
                "MemoryEditStore.evaluate_trigger(prompt)",
            )
            store = MemoryEditStore.load(Path(tmp) / "edit_memory.jsonl")
            cases = [
                EvalCase(**row) for row in load_jsonl(Path(tmp) / "eval_cases.jsonl")
            ]
            report = EvalHarness(cases).evaluate(store)
            self.assertEqual(report.total, 3)
            self.assertGreaterEqual(report.reliability, 0.5)
            self.assertIsNone(report.locality)
            self.assertEqual(report.unscored, 1)

    def test_prepare_middle_batch_memory_store_files(self):
        requests = [
            CorrectionRequest(
                prompt=f"Where is Team {index} headquartered?",
                kind="fact",
                target_output=f"City {index}",
                metadata={"subject": f"Team {index}", "relation": "headquarters"},
            )
            for index in range(6)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            result = BrainwashPipeline().prepare(requests, tmp)
            self.assertEqual(result.algorithm, AlgorithmName.MEMORY_STORE)
            self.assertTrue((Path(tmp) / "edit_memory.jsonl").exists())
            self.assertTrue((Path(tmp) / "runtime_contract.json").exists())
            self.assertTrue((Path(tmp) / "memory_ledger.jsonl").exists())
            self.assertTrue((Path(tmp) / "promotion_report.json").exists())

    def test_prepare_many_fact_qlora_files(self):
        requests = [
            CorrectionRequest(
                prompt=f"Fact {index}?", kind="fact", target_output="Answer"
            )
            for index in range(300)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            result = BrainwashPipeline().prepare(
                requests, tmp, base_model="example/base-model"
            )
            self.assertEqual(result.algorithm, AlgorithmName.QLORA_SFT)
            self.assertTrue((Path(tmp) / "train_sft.jsonl").exists())
            self.assertTrue((Path(tmp) / "train_sft_qlora.py").exists())
            self.assertIn("--base-model example/base-model", result.commands[0])

    def test_prepare_sft_records_dataset_summary_in_the_manifest(self):
        requests = [
            CorrectionRequest(
                prompt="Where is Acme headquartered?",
                kind="fact",
                target_output="Seoul",
            ),
            CorrectionRequest(prompt="Who leads an unknown project?", kind="fact"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            result = BrainwashPipeline().prepare(
                requests,
                tmp,
                algorithm=AlgorithmName.QLORA_SFT,
            )
            manifest = json.loads(
                (Path(tmp) / "manifest.json").read_text(encoding="utf-8")
            )
            summary_path = Path(tmp) / "sft_dataset_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

        self.assertEqual(summary["total_requests"], 2)
        self.assertEqual(summary["training_rows"], 1)
        self.assertEqual(summary["skipped_without_target"], 1)
        self.assertEqual(summary["usable_ratio"], 0.5)
        self.assertEqual(manifest["artifacts"]["dataset_summary"], str(summary_path))
        self.assertIn("Prepared 1/2 usable SFT rows.", result.notes)

    def test_prepare_simpo_files_for_many_pairs(self):
        requests = [
            CorrectionRequest(
                prompt=f"Answer politely {index}.",
                kind="behavior",
                chosen="Sure, here is a concise answer.",
                rejected="No.",
            )
            for index in range(100)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            result = BrainwashPipeline().prepare(requests, tmp)
            self.assertEqual(result.algorithm, AlgorithmName.SIMPO)
            self.assertTrue((Path(tmp) / "train_preference.jsonl").exists())
            rows = load_jsonl(Path(tmp) / "train_preference.jsonl")
            self.assertEqual(rows[0]["chosen"], "Sure, here is a concise answer.")

    def test_prepare_small_behavior_uses_data_prep(self):
        requests = [
            CorrectionRequest(
                prompt="Answer in a careful review style.",
                kind="behavior",
                chosen="Two risks stand out. Add a regression test.",
                rejected="Looks fine.",
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            result = BrainwashPipeline().prepare(requests, tmp)
            self.assertEqual(result.algorithm, AlgorithmName.DATA_PREP)
            self.assertTrue((Path(tmp) / "data_prep_examples.jsonl").exists())
            self.assertTrue((Path(tmp) / "data_prep_report.json").exists())


if __name__ == "__main__":
    unittest.main()
