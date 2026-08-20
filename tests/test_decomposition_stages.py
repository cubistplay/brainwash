import unittest

from brainwash.algorithms.memory_edit import MemoryEditStore
from brainwash.decomposition import (
    AnswerActionStage,
    AskActionStage,
    DynamicActionStageRegistry,
    DynamicEvidenceAction,
    DynamicEvidenceExecutor,
    DynamicEvidenceState,
    InvalidActionStage,
)


class ScriptedDynamicPlanner:
    name = "scripted_dynamic"

    def __init__(self, actions):
        self.actions = list(actions)

    def next_action(self, context):
        return self.actions.pop(0)


class DynamicActionStageRegistryTests(unittest.TestCase):
    def test_default_registry_routes_actions_to_specific_stages(self):
        registry = DynamicActionStageRegistry.defaults()

        self.assertIsInstance(
            registry.for_action(DynamicEvidenceAction(action="answer")),
            AnswerActionStage,
        )
        self.assertIsInstance(
            registry.for_action(DynamicEvidenceAction(action="ask")), AskActionStage
        )
        self.assertIsInstance(
            registry.for_action(DynamicEvidenceAction(action="give_up")),
            InvalidActionStage,
        )

    def test_state_deduplicates_memory_dependencies_and_records_actions(self):
        state = DynamicEvidenceState(
            question="Where is Acme headquartered?",
            target_answer_type="city",
            base_answer="",
            planner_name="unit",
        )
        action = DynamicEvidenceAction(
            action="ask", query="Where is Acme headquartered?"
        )

        state.record_action(action)
        state.record_dependencies(
            [
                {"id": "acme-hq", "answer": "Seoul"},
                {"id": "acme-hq", "answer": "Seoul"},
            ]
        )

        self.assertEqual(state.actions, [action.to_dict()])
        self.assertEqual(
            state.memory_dependencies, [{"id": "acme-hq", "answer": "Seoul"}]
        )
        self.assertTrue(state.memory_used)


class DynamicEvidenceStageIntegrationTests(unittest.TestCase):
    def test_invalid_action_is_recorded_before_the_executor_fails(self):
        planner = ScriptedDynamicPlanner(
            [DynamicEvidenceAction(action="give_up", reason="no reliable evidence")]
        )

        result = DynamicEvidenceExecutor(MemoryEditStore([])).answer(
            "Where is Acme headquartered?",
            planner,
            base_answer="unknown",
        )

        self.assertEqual((result.mode, result.answer), ("dynamic_failed", "unknown"))
        self.assertEqual(result.reason, "no reliable evidence")
        self.assertEqual(result.plan["actions"][0]["action"], "give_up")


if __name__ == "__main__":
    unittest.main()
