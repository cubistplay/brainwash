import unittest

from brainwash.router import (
    BehaviorRoutingPolicy,
    BrainwashRouter,
    BroadScopeRoutingPolicy,
    FactRoutingPolicy,
    MixedRoutingPolicy,
    RoutingPolicy,
)
from brainwash.schema import (
    AlgorithmName,
    ControlMode,
    CorrectionRequest,
    CorrectionScale,
)


class RecordingRoutingPolicy(RoutingPolicy):
    def __init__(self) -> None:
        self.seen_stats = None

    def select(self, context):
        self.seen_stats = context.stats
        return None


class RouterTests(unittest.TestCase):
    def test_default_policies_keep_routing_precedence(self):
        router = BrainwashRouter()

        self.assertEqual(
            [type(policy) for policy in router.route_policies],
            [
                BehaviorRoutingPolicy,
                BroadScopeRoutingPolicy,
                FactRoutingPolicy,
                MixedRoutingPolicy,
            ],
        )

    def test_injected_policy_receives_batch_stats_before_fact_policy(self):
        recorder = RecordingRoutingPolicy()
        router = BrainwashRouter(
            route_policies=(recorder, FactRoutingPolicy(), MixedRoutingPolicy())
        )
        requests = [
            CorrectionRequest(
                prompt="Where is Acme HQ?", kind="fact", target_output="Seoul"
            )
        ]

        plan = router.route(requests)

        self.assertIsNotNone(recorder.seen_stats)
        self.assertEqual(recorder.seen_stats.fact_count, 1)
        self.assertEqual(plan.algorithm, AlgorithmName.MEMORY_STORE)

    def test_routing_policy_requires_a_selection_implementation(self):
        with self.assertRaises(TypeError):
            RoutingPolicy()

    def test_fact_batch_below_training_threshold_uses_memory_store(self):
        requests = [
            CorrectionRequest(
                prompt="Where is Acme HQ?", kind="fact", target_output="Seoul"
            ),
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
            CorrectionRequest(
                prompt=f"Fact {index}?", kind="fact", target_output="Answer"
            )
            for index in range(6)
        ]
        plan = BrainwashRouter().route(requests)
        self.assertEqual(plan.algorithm, AlgorithmName.MEMORY_STORE)
        self.assertEqual(plan.scale, CorrectionScale.MIDDLE)

    def test_large_fact_batch_uses_qlora(self):
        requests = [
            CorrectionRequest(
                prompt=f"Fact {index}?", kind="fact", target_output="Answer"
            )
            for index in range(300)
        ]
        plan = BrainwashRouter().route(requests)
        self.assertEqual(plan.algorithm, AlgorithmName.QLORA_SFT)
        self.assertEqual(plan.scale, CorrectionScale.MANY)
        data = plan.to_dict()
        self.assertEqual(data["display_name"], "SFT (QLoRA adapter)")
        self.assertEqual(data["training_objective"], "sft")
        self.assertEqual(data["implementation"], "qlora_adapter")

    def test_route_lanes_separates_broad_corrections_from_memory_facts(self):
        router = BrainwashRouter()
        result = router.route_lanes(
            [
                CorrectionRequest(
                    id="fact-1",
                    prompt="Where is Acme HQ?",
                    kind="fact",
                    target_output="Seoul",
                ),
                CorrectionRequest(
                    id="domain-1",
                    prompt="Use the updated company policy.",
                    kind="domain",
                    target_output="Use policy v2.",
                    scope="broad",
                ),
            ]
        )

        lanes = {lane.name: lane for lane in result.lanes}

        self.assertEqual(lanes["memory"].plan.algorithm, AlgorithmName.MEMORY_STORE)
        self.assertEqual(lanes["broad"].plan.algorithm, AlgorithmName.QLORA_SFT)
        self.assertEqual(lanes["memory"].request_ids, ("fact-1",))
        self.assertEqual(lanes["broad"].request_ids, ("domain-1",))

    def test_route_lanes_record_original_request_positions(self):
        router = BrainwashRouter()
        result = router.route_lanes(
            [
                CorrectionRequest(
                    id="fact-1",
                    prompt="Where is Acme HQ?",
                    kind="fact",
                    target_output="Seoul",
                ),
                CorrectionRequest(
                    id="behavior-1",
                    prompt="Respond concisely.",
                    kind="behavior",
                    chosen="Concise response.",
                    rejected="Long response.",
                ),
            ]
        )

        lanes = {lane.name: lane for lane in result.lanes}

        self.assertEqual(result.request_count, 2)
        self.assertEqual(lanes["memory"].request_positions, (0,))
        self.assertEqual(lanes["behavior"].request_positions, (1,))


if __name__ == "__main__":
    unittest.main()
