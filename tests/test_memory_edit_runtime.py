import unittest

try:
    from tests.matcher_stub import use_keyword_matcher
except ImportError:
    from matcher_stub import use_keyword_matcher

from brainwash.algorithms.memory_edit import (
    ExactMemoryMatchStrategy,
    MemoryEdit,
    MemoryEditStore,
    MemoryMatchStrategy,
    SubjectTokenOverlapStrategy,
)

setUpModule, tearDownModule = use_keyword_matcher()


class RecordingMatchStrategy(MemoryMatchStrategy):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def match(self, prompt: str, edit: MemoryEdit):
        self.calls.append((prompt, edit.id))
        return None


class MemoryEditRuntimeTests(unittest.TestCase):
    @staticmethod
    def _memory_edit() -> MemoryEdit:
        return MemoryEdit(
            id="ms-hq",
            prompt="Where is Microsoft headquartered?",
            target_output="Seoul",
            metadata={
                "subject": "Microsoft",
                "relation": "headquarters",
                "answer_type": "city",
            },
        )

    def test_default_match_strategies_keep_exact_then_subject_overlap_order(self):
        store = MemoryEditStore([self._memory_edit()])

        self.assertEqual(
            [type(strategy) for strategy in store.match_strategies],
            [ExactMemoryMatchStrategy, SubjectTokenOverlapStrategy],
        )

    def test_empty_match_strategies_explicitly_disable_memory_triggering(self):
        store = MemoryEditStore([self._memory_edit()], match_strategies=())

        trigger = store.evaluate_trigger("Where is Microsoft headquartered?")

        self.assertFalse(trigger.memory_triggered)
        self.assertEqual(trigger.reason, "no_memory_records")

    def test_injected_match_strategy_receives_query_and_each_edit(self):
        strategy = RecordingMatchStrategy()
        store = MemoryEditStore([self._memory_edit()], match_strategies=(strategy,))

        trigger = store.evaluate_trigger("Where is Microsoft headquartered?")

        self.assertFalse(trigger.memory_triggered)
        self.assertEqual(
            strategy.calls, [("Where is Microsoft headquartered?", "ms-hq")]
        )

    def test_match_strategy_requires_match_implementation(self):
        with self.assertRaises(TypeError):
            MemoryMatchStrategy()

    def test_verifier_falls_back_when_model_keeps_bad_answer(self):
        store = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    bad_output="Redmond",
                )
            ]
        )

        result = store.answer_with_verifier(
            "Where is Microsoft headquartered?",
            lambda _prompt: "Microsoft is headquartered in Redmond, Washington.",
        )

        self.assertEqual(result.answer, "Seoul")
        self.assertEqual(result.mode, "strict_fallback")
        self.assertFalse(result.passed_verifier)
        self.assertFalse(result.target_present)
        self.assertFalse(result.bad_absent)

    def test_verifier_accepts_correct_context_answer(self):
        store = MemoryEditStore(
            [
                MemoryEdit(
                    id="acme-hq",
                    prompt="Where is Acme Research headquartered?",
                    target_output="Seoul",
                    bad_output="Boston",
                )
            ]
        )

        result = store.answer_with_verifier(
            "Where is Acme Research headquartered?",
            lambda _prompt: "Seoul",
        )

        self.assertEqual(result.answer, "Seoul")
        self.assertEqual(result.mode, "context_verified")
        self.assertTrue(result.passed_verifier)

    def test_unmatched_prompt_passes_through_model_answer(self):
        store = MemoryEditStore(
            [
                MemoryEdit(
                    id="acme-hq",
                    prompt="Where is Acme Research headquartered?",
                    target_output="Seoul",
                )
            ]
        )

        result = store.answer_with_verifier(
            "Where is Apple headquartered?",
            lambda _prompt: "Cupertino",
        )

        self.assertEqual(result.answer, "Cupertino")
        self.assertEqual(result.mode, "base")
        self.assertFalse(result.matched)

    def test_augmented_prompt_warns_about_conflicting_prior_knowledge(self):
        store = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    bad_output="Redmond",
                )
            ]
        )

        prompt = store.build_augmented_prompt("Where is Microsoft headquartered?")

        self.assertIn("overrides prior model knowledge", prompt)
        self.assertIn("Correct answer: Seoul", prompt)
        self.assertIn("Known incorrect answer to avoid: Redmond", prompt)

    def test_city_memory_does_not_fallback_for_country_question(self):
        store = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    bad_output="Redmond",
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )

        result = store.answer_with_verifier(
            "What country is Microsoft now headquartered in?",
            lambda _prompt: "United States",
        )

        self.assertEqual(result.answer, "United States")
        self.assertEqual(result.mode, "base")
        self.assertFalse(result.matched)

    def test_memory_trigger_explains_successful_match(self):
        store = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    bad_output="Redmond",
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )

        trigger = store.evaluate_trigger("Where is Microsoft headquartered?")

        self.assertTrue(trigger.memory_triggered)
        self.assertEqual(trigger.edit_id, "ms-hq")
        self.assertEqual(trigger.subject, "Microsoft")
        self.assertEqual(trigger.relation, "headquarters")
        self.assertEqual(trigger.answer_type, "city")
        self.assertEqual(trigger.confidence, 1.0)
        self.assertEqual(trigger.reason, "exact_or_paraphrase_match")

    def test_memory_trigger_explains_low_confidence_block(self):
        store = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )

        trigger = store.evaluate_trigger("Who is Microsoft's CEO?")

        self.assertFalse(trigger.memory_triggered)
        self.assertTrue(trigger.blocked)
        self.assertEqual(trigger.reason, "candidate_below_threshold")

    def test_memory_trigger_explains_answer_type_block(self):
        store = MemoryEditStore(
            [
                MemoryEdit(
                    id="ms-hq",
                    prompt="Where is Microsoft headquartered?",
                    target_output="Seoul",
                    paraphrases=("What country is Microsoft now headquartered in?",),
                    metadata={
                        "subject": "Microsoft",
                        "relation": "headquarters",
                        "answer_type": "city",
                    },
                )
            ]
        )

        trigger = store.evaluate_trigger(
            "What country is Microsoft now headquartered in?"
        )

        self.assertFalse(trigger.memory_triggered)
        self.assertTrue(trigger.blocked)
        self.assertEqual(trigger.reason, "candidate_blocked_by_answer_type")
        self.assertIn("country", trigger.block_reason or "")

    def test_city_inside_team_name_does_not_block_person_answer(self):
        store = MemoryEditStore(
            [
                MemoryEdit(
                    id="okc-coach",
                    prompt="Who is the head coach of Oklahoma City Thunder?",
                    target_output="Eddie Jones",
                    metadata={
                        "subject": "Oklahoma City Thunder",
                        "relation": "head coach",
                        "answer_type": "person",
                    },
                )
            ]
        )

        trigger = store.evaluate_trigger(
            "Who is the head coach of Oklahoma City Thunder?"
        )

        self.assertTrue(trigger.memory_triggered)
        self.assertEqual(trigger.edit_id, "okc-coach")

    def test_batch_trigger_preserves_duplicate_prompt_order(self):
        store = MemoryEditStore([self._memory_edit()])
        matched = "Where is Microsoft headquartered?"
        unmatched = "Who is Microsoft's CEO?"

        batch = store.evaluate_many([matched, unmatched, matched])

        self.assertEqual(batch.request_count, 3)
        self.assertEqual(batch.triggered_count, 2)
        self.assertEqual(batch.blocked_count, 1)
        self.assertEqual(
            [trigger.prompt for trigger in batch.triggers],
            [matched, unmatched, matched],
        )
        self.assertEqual(
            [
                edit.id if edit else None
                for edit in store.retrieve_many([matched, unmatched, matched])
            ],
            ["ms-hq", None, "ms-hq"],
        )

    def test_batch_trigger_counts_only_memory_triggered_results(self):
        store = MemoryEditStore([self._memory_edit()])

        batch = store.evaluate_many(["Who is Microsoft's CEO?"])

        self.assertEqual(batch.triggered_count, 0)
        self.assertEqual(batch.blocked_count, 1)


if __name__ == "__main__":
    unittest.main()
