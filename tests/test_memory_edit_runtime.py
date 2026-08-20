import unittest

try:
    from tests.matcher_stub import use_keyword_matcher
except ImportError:
    from matcher_stub import use_keyword_matcher

from brainwash.algorithms.memory_edit import MemoryEdit, MemoryEditStore

setUpModule, tearDownModule = use_keyword_matcher()


class MemoryEditRuntimeTests(unittest.TestCase):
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
                    metadata={"subject": "Microsoft", "relation": "headquarters", "answer_type": "city"},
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
                    metadata={"subject": "Microsoft", "relation": "headquarters", "answer_type": "city"},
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
                    metadata={"subject": "Microsoft", "relation": "headquarters", "answer_type": "city"},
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
                    metadata={"subject": "Microsoft", "relation": "headquarters", "answer_type": "city"},
                )
            ]
        )

        trigger = store.evaluate_trigger("What country is Microsoft now headquartered in?")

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

        trigger = store.evaluate_trigger("Who is the head coach of Oklahoma City Thunder?")

        self.assertTrue(trigger.memory_triggered)
        self.assertEqual(trigger.edit_id, "okc-coach")


if __name__ == "__main__":
    unittest.main()
