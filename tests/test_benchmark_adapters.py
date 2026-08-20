import unittest

try:
    from tests.matcher_stub import use_keyword_matcher
except ImportError:
    from matcher_stub import use_keyword_matcher

from brainwash.benchmarks import (
    BenchmarkProvenance,
    BenchmarkRequestFactory,
    BenchmarkRequestSpec,
    load_counterfact_requests,
    load_mquake_requests,
)
from brainwash.conversation import ConversationResolver

setUpModule, tearDownModule = use_keyword_matcher()


class BenchmarkAdapterTests(unittest.TestCase):
    def test_counterfact_loader_sets_answer_type(self):
        rows = [
            {
                "case_id": 1,
                "requested_rewrite": {
                    "prompt": "{} is headquartered in",
                    "subject": "Microsoft",
                    "target_true": {"str": "Redmond"},
                    "target_new": {"str": "Seoul"},
                    "relation_id": "headquarters",
                },
                "question": "Where is Microsoft headquartered?",
            }
        ]

        requests = load_counterfact_requests(rows)

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].target_output, "Seoul")
        self.assertEqual(requests[0].bad_output, "Redmond")
        self.assertEqual(requests[0].metadata["answer_type"], "city")

    def test_mquake_loader_returns_multihop_cases(self):
        rows = [
            {
                "case_id": 1,
                "requested_rewrite": [
                    {
                        "prompt": "{} is headquartered in",
                        "subject": "Microsoft",
                        "target_true": {"str": "Redmond"},
                        "target_new": {"str": "Seoul"},
                        "question": "Where is Microsoft headquartered?",
                    }
                ],
                "questions": [
                    "What country is the city where Microsoft is headquartered in?"
                ],
                "answer": "United States",
                "new_answer": "South Korea",
            }
        ]

        requests, multihop = load_mquake_requests(rows)

        self.assertEqual(len(requests), 1)
        self.assertEqual(len(multihop), 1)
        self.assertEqual(multihop[0]["new_answer"], "South Korea")

    def test_mquake_loader_does_not_treat_supporting_hops_as_paraphrases(self):
        rows = [
            {
                "case_id": 1,
                "requested_rewrite": [
                    {
                        "prompt": "{} is headquartered in",
                        "subject": "Microsoft",
                        "target_true": {"str": "Redmond"},
                        "target_new": {"str": "Seoul"},
                        "question": "Where is Microsoft headquartered?",
                    }
                ],
                "questions": [
                    "What country is the city where Microsoft is headquartered in?"
                ],
                "new_answer": "South Korea",
                "new_single_hops": [
                    {
                        "question": "Where is Microsoft headquartered?",
                        "answer": "Seoul",
                    },
                    {"question": "Which country is Seoul in?", "answer": "South Korea"},
                ],
            }
        ]

        requests, _ = load_mquake_requests(rows)

        self.assertIn("Where is Microsoft headquartered?", requests[0].paraphrases)
        self.assertNotIn("Which country is Seoul in?", requests[0].paraphrases)

    def test_mquake_loader_does_not_read_national_as_nation_question(self):
        rows = [
            {
                "case_id": 1,
                "requested_rewrite": [
                    {
                        "prompt": "{} is coached by",
                        "subject": "Iran national football team",
                        "relation_id": "P286",
                        "target_true": {"str": "Amir Ghalenoei"},
                        "target_new": {"str": "Tom Thibodeau"},
                        "question": "Who is the head coach of Iran national football team?",
                    }
                ],
                "questions": [],
            }
        ]

        requests, _ = load_mquake_requests(rows)

        self.assertEqual(requests[0].metadata["answer_type"], "person")

    def test_conversation_resolver_rewrites_single_subject_follow_up(self):
        resolver = ConversationResolver()
        resolver.observe_subject("Microsoft")

        resolved = resolver.resolve("Where is it headquartered?")

        self.assertEqual(resolved.status, "resolved")
        self.assertEqual(resolved.rewritten, "Where is Microsoft headquartered?")

    def test_conversation_resolver_blocks_ambiguous_follow_up(self):
        resolver = ConversationResolver()
        resolver.observe_subject("Microsoft")
        resolver.observe_subject("Apple")

        resolved = resolver.resolve("Where is it headquartered?")

        self.assertEqual(resolved.status, "ambiguous")
        self.assertEqual(resolved.rewritten, "Where is it headquartered?")


class ConversationResolutionHistoryTests(unittest.TestCase):
    def test_history_returns_an_immutable_snapshot(self):
        resolver = ConversationResolver()
        resolver.observe_subject("Microsoft")
        resolver.resolve("Where is it headquartered?")

        history = resolver.history

        self.assertIsInstance(history, tuple)
        with self.assertRaises(AttributeError):
            history.append("not a resolution record")
        self.assertEqual(len(resolver.history), 1)

    def test_record_keeps_immutable_subjects_from_its_resolution_turn(self):
        resolver = ConversationResolver()
        resolver.observe_subject("Microsoft")
        resolver.resolve("Where is it headquartered?")
        resolver.observe_subject("Apple")

        record = resolver.history[0]

        self.assertEqual(record.known_subjects, ("Microsoft",))
        with self.assertRaises(AttributeError):
            record.known_subjects.append("Injected subject")
        self.assertEqual(record.to_dict()["known_subjects"], ["Microsoft"])

    def test_clear_history_keeps_the_conversation_subject(self):
        resolver = ConversationResolver()
        resolver.observe_subject("Microsoft")
        resolver.resolve("Where is it headquartered?")

        resolver.clear_history()
        resolved = resolver.resolve("Where is it headquartered?")

        self.assertEqual(resolved.status, "resolved")
        self.assertEqual(len(resolver.history), 1)


class BenchmarkProvenanceTests(unittest.TestCase):
    def test_provenance_metadata_cannot_be_overridden_by_adapter_extra_metadata(self):
        factory = BenchmarkRequestFactory(
            answer_type_resolver=lambda prompt, relation: None
        )

        request = factory.create(
            BenchmarkRequestSpec(
                id="counterfact-7",
                prompt="Where is Acme headquartered?",
                target="Seoul",
                bad="Boston",
                subject="Acme",
                relation="headquarters",
                evidence="Benchmark fixture.",
                extra_metadata={"benchmark_source": "not-the-source"},
                provenance=BenchmarkProvenance("counterfact", "7"),
            )
        )

        self.assertEqual(request.metadata["benchmark_source"], "counterfact")
        self.assertEqual(request.metadata["benchmark_reference"], "counterfact:7")

    def test_mquake_provenance_uses_source_rewrite_index_and_string_case_id(self):
        rows = [
            {
                "case_id": 17,
                "requested_rewrite": [
                    {"subject": "Missing target", "prompt": "{} is based in"},
                    {
                        "subject": "Microsoft",
                        "prompt": "{} is headquartered in",
                        "target_new": {"str": "Seoul"},
                    },
                ],
            }
        ]

        requests, _ = load_mquake_requests(rows)

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].metadata["benchmark_case_id"], "17")
        self.assertEqual(requests[0].metadata["benchmark_rewrite_index"], 1)
        self.assertEqual(requests[0].metadata["benchmark_reference"], "mquake:17#1")


if __name__ == "__main__":
    unittest.main()
