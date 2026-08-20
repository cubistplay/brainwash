import unittest

from brainwash.algorithms.memory_edit import MemoryEdit, MemoryEditStore
from brainwash.decomposition import SupportKnowledgeStore
from brainwash.semantic import (
    LexicalMatcher,
    LlmMatcher,
    _first_label,
    _parse_score_array,
    get_matcher,
    set_matcher,
)


class StubCompleter:
    """Deterministic stand-in for the OAuth-CLI / API completion callable.

    Maps answer-type prompts to a label and similarity prompts to a JSON array,
    so tests exercise the semantic wiring without any network or model.
    """

    def __init__(self, *, type_label=None, scores=None):
        self.type_label = type_label
        self.scores = scores
        self.calls = 0

    def __call__(self, prompt, *, system=""):
        self.calls += 1
        if "one lowercase label" in system:
            return self.type_label or "other"
        return "" if self.scores is None else str(list(self.scores))


class SemanticMatcherWiringTests(unittest.TestCase):
    def tearDown(self):
        set_matcher(None)  # never leak an active matcher across tests

    def test_default_is_no_matcher(self):
        self.assertIsNone(get_matcher())

    # --- answer-type guard (memory_edit) ---------------------------------

    def _okc_store(self):
        return MemoryEditStore(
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

    def test_no_matcher_does_not_false_block_on_city_token(self):
        # With the hardcoded word-set guard removed, no active matcher means no
        # answer-type gating at all - so the old false block (triggered by the
        # bare "City" token in the team name) no longer fires.
        trigger = self._okc_store().evaluate_trigger(
            "Who is the head coach of Oklahoma City Thunder?"
        )
        self.assertTrue(trigger.memory_triggered)
        self.assertEqual(trigger.edit_id, "okc-coach")

    def test_llm_matcher_fixes_okc_city_token(self):
        set_matcher(LlmMatcher(StubCompleter(type_label="person")))
        trigger = self._okc_store().evaluate_trigger(
            "Who is the head coach of Oklahoma City Thunder?"
        )
        self.assertTrue(trigger.memory_triggered)
        self.assertEqual(trigger.edit_id, "okc-coach")

    def test_llm_matcher_still_blocks_a_real_type_mismatch(self):
        # A genuine city question must not match a person-typed memory.
        set_matcher(LlmMatcher(StubCompleter(type_label="city")))
        trigger = self._okc_store().evaluate_trigger(
            "Who is the head coach of Oklahoma City Thunder?"
        )
        # Same prompt that succeeds when typed 'person' is now blocked when the
        # matcher (mis)labels it 'city' -> proves the guard consults the matcher.
        self.assertFalse(trigger.memory_triggered)
        self.assertEqual(trigger.reason, "candidate_blocked_by_answer_type")

    # --- support retrieval (decomposition), incl. Korean -----------------

    def test_korean_question_recalled_via_semantic_similarity(self):
        store = SupportKnowledgeStore(
            [("Where was Hong Gildong born?", "Seoul")]
        )
        # Lexical path drops the Korean question (ASCII tokenizer -> no tokens).
        self.assertIsNone(store.retrieve("홍길동은 어디서 태어났는가?"))

        set_matcher(
            LlmMatcher(StubCompleter(type_label="city", scores=[0.95]))
        )
        self.assertEqual(store.retrieve("홍길동은 어디서 태어났는가?"), "Seoul")

    def test_lexical_matcher_is_unicode_aware(self):
        matcher = LexicalMatcher()
        # Shared Korean tokens produce non-zero overlap where ASCII yields zero.
        (score,) = matcher.similarity("서울 날씨", ["서울 지도"])
        self.assertGreater(score, 0.0)


class LlmReplyParsingTests(unittest.TestCase):
    """CLI/API backends wrap answers in prose; the parsers must survive that."""

    def test_parses_numbered_list_scores_not_the_indices(self):
        # Real Claude CLI shape: "0. 1.0" — the leading 0/1 are indices, not scores.
        raw = "Scores:\n0. 1.0\n1. 0.0\n\nCandidate 0 is an exact match; candidate 1 is unrelated."
        self.assertEqual(_parse_score_array(raw, 2), [1.0, 0.0])

    def test_parses_json_array(self):
        self.assertEqual(_parse_score_array("[0.9, 0.1]", 2), [0.9, 0.1])

    def test_parses_bare_floats_fallback(self):
        self.assertEqual(_parse_score_array("first 0.5 second 0.2", 2), [0.5, 0.2])

    def test_pads_and_clamps(self):
        self.assertEqual(_parse_score_array("[1.7]", 3), [1.0, 0.0, 0.0])

    def test_first_label_ignores_surrounding_prose(self):
        self.assertEqual(_first_label("The answer type is a person."), "person")
        self.assertEqual(_first_label("country"), "country")
        self.assertEqual(_first_label("I think this asks for a city name"), "city")

    def test_llm_matcher_reads_numbered_similarity_reply(self):
        # End-to-end through LlmMatcher with a stub completer returning CLI prose.
        def completer(prompt, *, system=""):
            if "one lowercase label" in system:
                return "The answer type is person."
            return "0. 0.95\n1. 0.10"
        m = LlmMatcher(completer)
        self.assertEqual(m.answer_type("Who leads it?"), "person")
        self.assertEqual(m.similarity("q", ["a", "b"]), [0.95, 0.10])


if __name__ == "__main__":
    unittest.main()
