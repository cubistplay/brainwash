import unittest

from brainwash.benchmarks import (
    BenchmarkRequestFactory,
    BenchmarkRequestSpec,
    load_knowedit_requests,
    load_ripple_requests,
)


class RecordingAnswerTypeResolver:
    def __init__(self, answer_type=None):
        self.answer_type = answer_type
        self.calls = []

    def __call__(self, prompt, relation):
        self.calls.append((prompt, relation))
        return self.answer_type


class BenchmarkRequestFactoryTests(unittest.TestCase):
    def test_factory_builds_request_with_shared_metadata_contract(self):
        resolver = RecordingAnswerTypeResolver("city")
        factory = BenchmarkRequestFactory(answer_type_resolver=resolver)
        request = factory.create(
            BenchmarkRequestSpec(
                id="case-1",
                prompt="Where is Acme headquartered?",
                target="Seoul",
                bad="Boston",
                subject="Acme",
                relation="headquarters",
                paraphrases=("What city is Acme based in?",),
                locality_prompts=("Where is Microsoft headquartered?",),
                evidence="fixture",
                extra_metadata={"source_case": 7},
            )
        )

        self.assertEqual(request.id, "case-1")
        self.assertEqual(request.paraphrases, ["What city is Acme based in?"])
        self.assertEqual(
            request.locality_prompts, ["Where is Microsoft headquartered?"]
        )
        self.assertEqual(
            request.metadata,
            {
                "subject": "Acme",
                "relation": "headquarters",
                "source_case": 7,
                "answer_type": "city",
            },
        )
        self.assertEqual(
            resolver.calls, [("Where is Acme headquartered?", "headquarters")]
        )

    def test_factory_does_not_mutate_caller_metadata_or_add_unknown_type(self):
        metadata = {"source_case": 9}
        request = BenchmarkRequestFactory(
            answer_type_resolver=RecordingAnswerTypeResolver()
        ).create(
            BenchmarkRequestSpec(
                id="case-2",
                prompt="Question?",
                target="Answer",
                bad=None,
                subject="Subject",
                relation="",
                evidence="fixture",
                extra_metadata=metadata,
            )
        )

        self.assertEqual(metadata, {"source_case": 9})
        self.assertEqual(
            request.metadata, {"subject": "Subject", "relation": "", "source_case": 9}
        )

    def test_knowedit_and_ripple_keep_adapter_specific_prompts(self):
        knowedit = load_knowedit_requests(
            [
                {
                    "case_id": "know-1",
                    "subject": "Acme",
                    "prompt": "{} is headquartered in",
                    "target_new": "Seoul",
                    "ground_truth": "Boston",
                    "portability": ["What city is Acme based in?"],
                    "locality": ["Where is Microsoft headquartered?"],
                }
            ]
        )
        ripple, criteria = load_ripple_requests(
            [
                {
                    "example_type": "recent",
                    "edit": {
                        "subject": "Acme",
                        "question": "Where is Acme headquartered?",
                        "target_new": "Seoul",
                        "original_fact": {"target": "Boston"},
                    },
                    "alias_tests": [{"test_queries": ["What city is Acme based in?"]}],
                    "specificity_tests": [
                        {"test_queries": ["Where is Microsoft headquartered?"]}
                    ],
                }
            ]
        )

        self.assertEqual(knowedit[0].prompt, "Acme is headquartered in?")
        self.assertEqual(knowedit[0].paraphrases, ["What city is Acme based in?"])
        self.assertEqual(
            ripple[0].locality_prompts, ["Where is Microsoft headquartered?"]
        )
        self.assertEqual(criteria[0]["criterion"], "alias_tests")


if __name__ == "__main__":
    unittest.main()
