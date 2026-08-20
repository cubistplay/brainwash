import unittest

from brainwash.router import BrainwashRouter
from brainwash.schema import AlgorithmName, ControlMode, CorrectionRequest, CorrectionScale


class RouterTests(unittest.TestCase):
    def test_fact_batch_below_training_threshold_uses_memory_store(self):
        requests = [
            CorrectionRequest(prompt="Where is Acme HQ?", kind="fact", target_output="Seoul"),
            CorrectionRequest(prompt="Who leads X?", kind="fact", target_output="Min"),
        ]
        plan = BrainwashRouter().route(requests)
        self.assertEqual(plan.algorithm, AlgorithmName.MEMORY_STORE)
        self.assertEqual(plan.scale, CorrectionScale.SMALL)
        self.assertEqual(plan.control_mode, ControlMode.MEMORY_WINS)

    def test_small_fact_with_bad_output_uses_strict_memory(self):
        requests = [
            CorrectionRequest(
                prompt="Where is Acme HQ?",
                kind="fact",
                bad_output="Boston",
                target_output="Seoul",
            )
        ]
        plan = BrainwashRouter().route(requests)
        self.assertEqual(plan.algorithm, AlgorithmName.MEMORY_STORE)
        self.assertEqual(plan.control_mode, ControlMode.STRICT_MEMORY_WINS)
        self.assertTrue(plan.requires_verifier)

    def test_small_behavior_pair_uses_data_prep(self):
        requests = [
            CorrectionRequest(
                prompt="Review this code.",
                kind="behavior",
                chosen="Two issues stand out.",
                rejected="Looks good.",
            )
        ]
        plan = BrainwashRouter().route(requests)
        self.assertEqual(plan.algorithm, AlgorithmName.DATA_PREP)
        self.assertEqual(plan.scale, CorrectionScale.SMALL)

    def test_many_behavior_pairs_use_simpo(self):
        requests = [
            CorrectionRequest(
                prompt=f"Review code sample {index}.",
                kind="behavior",
                chosen="Two issues stand out.",
                rejected="Looks good.",
            )
            for index in range(100)
        ]
        plan = BrainwashRouter().route(requests)
        self.assertEqual(plan.algorithm, AlgorithmName.SIMPO)
        self.assertEqual(plan.scale, CorrectionScale.MANY)

    def test_middle_fact_batch_still_uses_memory_store(self):
        requests = [
            CorrectionRequest(prompt=f"Fact {index}?", kind="fact", target_output="Answer")
            for index in range(6)
        ]
        plan = BrainwashRouter().route(requests)
        self.assertEqual(plan.algorithm, AlgorithmName.MEMORY_STORE)
        self.assertEqual(plan.scale, CorrectionScale.MIDDLE)

    def test_large_fact_batch_uses_qlora(self):
        requests = [
            CorrectionRequest(prompt=f"Fact {index}?", kind="fact", target_output="Answer")
            for index in range(300)
        ]
        plan = BrainwashRouter().route(requests)
        self.assertEqual(plan.algorithm, AlgorithmName.QLORA_SFT)
        self.assertEqual(plan.scale, CorrectionScale.MANY)
        data = plan.to_dict()
        self.assertEqual(data["display_name"], "SFT (QLoRA adapter)")
        self.assertEqual(data["training_objective"], "sft")
        self.assertEqual(data["implementation"], "qlora_adapter")


if __name__ == "__main__":
    unittest.main()
