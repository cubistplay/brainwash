import json
import tempfile
import unittest
from pathlib import Path

from brainwash.algorithms.preference import (
    BinaryPreferenceRecords,
    DPOExportAdapter,
    KTOExportAdapter,
    PairedPreferenceRecords,
)
from brainwash.io import load_jsonl
from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionRequest


def preference_plan(algorithm):
    return AlgorithmPlan(
        algorithm=algorithm,
        reason="test",
        confidence=1.0,
        batch_size=1,
        requires_training=True,
        requires_model_weights=False,
    )


class PreferenceRecordStrategyTests(unittest.TestCase):
    def setUp(self):
        self.requests = [
            CorrectionRequest(
                id="paired",
                prompt="Answer carefully.",
                kind="behavior",
                chosen="Explain the risk.",
                rejected="Looks fine.",
            ),
            CorrectionRequest(
                id="chosen-only",
                prompt="Offer a safe option.",
                kind="behavior",
                chosen="Use a staged rollout.",
            ),
        ]

    def test_paired_strategy_keeps_only_complete_pairs_and_counts_skips(self):
        dataset = PairedPreferenceRecords().build(self.requests)

        self.assertEqual(
            dataset.rows,
            [
                {
                    "id": "paired",
                    "prompt": "Answer carefully.",
                    "chosen": "Explain the risk.",
                    "rejected": "Looks fine.",
                }
            ],
        )
        self.assertEqual(dataset.skipped, 1)

    def test_binary_strategy_exports_each_available_preference_independently(self):
        dataset = BinaryPreferenceRecords().build(self.requests)

        self.assertEqual(
            dataset.rows,
            [
                {
                    "id": "paired:chosen",
                    "prompt": "Answer carefully.",
                    "completion": "Explain the risk.",
                    "label": True,
                },
                {
                    "id": "paired:rejected",
                    "prompt": "Answer carefully.",
                    "completion": "Looks fine.",
                    "label": False,
                },
                {
                    "id": "chosen-only:chosen",
                    "prompt": "Offer a safe option.",
                    "completion": "Use a staged rollout.",
                    "label": True,
                },
            ],
        )
        self.assertEqual(dataset.skipped, 0)


class PreferenceExportAdapterTests(unittest.TestCase):
    def test_dpo_reuses_paired_dataset_and_keeps_its_extra_config(self):
        request = CorrectionRequest(
            id="pair-1",
            prompt="Answer carefully.",
            kind="behavior",
            chosen="Explain the risk.",
            rejected="Looks fine.",
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            result = DPOExportAdapter().prepare(
                [request],
                output_dir,
                preference_plan(AlgorithmName.DPO),
                base_model="example/base-model",
            )

            self.assertEqual(
                load_jsonl(output_dir / "train_preference.jsonl")[0]["chosen"],
                "Explain the risk.",
            )
            self.assertTrue((output_dir / "train_simpo.py").exists())
            self.assertEqual(result.commands, [])
            self.assertIn("dpo_config", result.artifacts)
            dpo_config = json.loads(
                (output_dir / "dpo_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                dpo_config["train_file"], str(output_dir / "train_preference.jsonl")
            )

    def test_kto_uses_binary_strategy_without_creating_paired_assets(self):
        request = CorrectionRequest(
            id="chosen-only",
            prompt="Offer a safe option.",
            kind="behavior",
            chosen="Use a staged rollout.",
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            result = KTOExportAdapter().prepare(
                [request],
                output_dir,
                preference_plan(AlgorithmName.KTO),
            )

            self.assertEqual(
                load_jsonl(output_dir / "train_kto.jsonl")[0]["label"], True
            )
            self.assertFalse((output_dir / "train_simpo.py").exists())
            self.assertEqual(set(result.artifacts), {"train_file", "config"})


if __name__ == "__main__":
    unittest.main()
