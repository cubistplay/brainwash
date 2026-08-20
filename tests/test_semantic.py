import os
import unittest
from unittest.mock import patch

import brainwash.semantic as semantic
from brainwash.algorithms.memory_edit import MemoryEdit, MemoryEditStore
from brainwash.decomposition import SupportKnowledgeStore
from brainwash.semantic import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingMatcher,
    LexicalMatcher,
    LlmMatcher,
    MatcherSettings,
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
        set_matcher(None)

    def test_default_is_no_matcher(self):
        self.assertIsNone(get_matcher())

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

        set_matcher(LlmMatcher(StubCompleter(type_label="city")))
        trigger = self._okc_store().evaluate_trigger(
            "Who is the head coach of Oklahoma City Thunder?"
        )

        self.assertFalse(trigger.memory_triggered)
        self.assertEqual(trigger.reason, "candidate_blocked_by_answer_type")

    def test_korean_question_recalled_via_semantic_similarity(self):
        store = SupportKnowledgeStore([("Where was Hong Gildong born?", "Seoul")])

        self.assertIsNone(store.retrieve("홍길동은 어디서 태어났는가?"))

        set_matcher(LlmMatcher(StubCompleter(type_label="city", scores=[0.95])))
        self.assertEqual(store.retrieve("홍길동은 어디서 태어났는가?"), "Seoul")

    def test_lexical_matcher_is_unicode_aware(self):
        matcher = LexicalMatcher()

        (score,) = matcher.similarity("서울 날씨", ["서울 지도"])
        self.assertGreater(score, 0.0)


class LlmReplyParsingTests(unittest.TestCase):
    """CLI/API backends wrap answers in prose; the parsers must survive that."""

    def test_parses_numbered_list_scores_not_the_indices(self):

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

        def completer(prompt, *, system=""):
            if "one lowercase label" in system:
                return "The answer type is person."
            return "0. 0.95\n1. 0.10"

        m = LlmMatcher(completer)
        self.assertEqual(m.answer_type("Who leads it?"), "person")
        self.assertEqual(m.similarity("q", ["a", "b"]), [0.95, 0.10])


class MatcherSettingsTests(unittest.TestCase):
    """Environment settings must not leak across backend selections."""

    def setUp(self):
        semantic._ENV_CACHE.clear()
        set_matcher(None)

    def tearDown(self):
        semantic._ENV_CACHE.clear()
        set_matcher(None)

    def test_embedding_cache_tracks_the_selected_model(self):
        with patch.dict(
            os.environ,
            {"BRAINWASH_MATCHER": "embedding", "BRAINWASH_EMBED_MODEL": "model/a"},
            clear=True,
        ):
            first = get_matcher()
        with patch.dict(
            os.environ,
            {"BRAINWASH_MATCHER": "embedding", "BRAINWASH_EMBED_MODEL": "model/b"},
            clear=True,
        ):
            second = get_matcher()

        self.assertIsInstance(first, EmbeddingMatcher)
        self.assertIsInstance(second, EmbeddingMatcher)
        self.assertEqual(first.model_name, "model/a")
        self.assertEqual(second.model_name, "model/b")
        self.assertIsNot(first, second)

    def test_llm_cache_tracks_the_selected_provider(self):
        providers: list[str] = []

        def build_matcher(provider):
            providers.append(provider)
            return LexicalMatcher()

        with patch.object(semantic, "_make_llm_matcher", side_effect=build_matcher):
            with patch.dict(
                os.environ,
                {"BRAINWASH_MATCHER": "llm", "BRAINWASH_LLM_PROVIDER": "claude"},
                clear=True,
            ):
                first = get_matcher()
            with patch.dict(
                os.environ,
                {"BRAINWASH_MATCHER": "llm", "BRAINWASH_LLM_PROVIDER": "openai"},
                clear=True,
            ):
                second = get_matcher()

        self.assertIsNot(first, second)
        self.assertEqual(providers, ["claude", "openai"])

    def test_environment_default_uses_the_shared_model_constant(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = MatcherSettings.from_environment()
        self.assertEqual(settings.embedding_model, DEFAULT_EMBEDDING_MODEL)


if __name__ == "__main__":
    unittest.main()
