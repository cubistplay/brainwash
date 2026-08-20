import unittest

from brainwash.eval.harness import (
    CaseVerdict,
    EvalCase,
    EvalHarness,
    EvaluationContext,
    build_eval_cases,
)
from brainwash.schema import CorrectionRequest


class StubGenerator:
    def __init__(self, answers):
        self.answers, self.prompts = answers, []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.answers[prompt]


class AlwaysPassEvaluator:
    def __init__(self):
        self.contexts = []

    def evaluate(self, context):
        self.contexts.append(context)
        return CaseVerdict(True, "custom_policy_passed")


class EvalHarnessContractTests(unittest.TestCase):
    def test_locality_preserves_baseline_and_records_regressions(self):
        case = EvalCase(
            "fact:locality", "Where is Microsoft headquartered?", None, kind="locality"
        )
        edited = StubGenerator({case.prompt: "Microsoft is headquartered in Redmond."})
        baseline = StubGenerator(
            {case.prompt: "  Microsoft is headquartered in REDMOND.  "}
        )
        preserved = EvalHarness([case]).evaluate(edited, baseline_generator=baseline)
        regressed = EvalHarness([case]).evaluate(
            StubGenerator({case.prompt: "I do not know."}), baseline_generator=edited
        )

        self.assertEqual(preserved.locality, 1.0)
        self.assertEqual(regressed.locality, 0.0)
        self.assertEqual(regressed.failures[0]["reason"], "baseline_output_changed")
        self.assertEqual(
            regressed.failures[0]["baseline_output"], edited.answers[case.prompt]
        )

    def test_missing_baseline_is_unscored(self):
        case = EvalCase(
            "fact:locality", "Where is Microsoft headquartered?", None, kind="locality"
        )
        report = EvalHarness([case]).evaluate(StubGenerator({case.prompt: "Redmond"}))

        self.assertEqual((report.total, report.passed, report.unscored), (1, 0, 1))
        self.assertIsNone(report.locality)
        self.assertEqual(
            report.unscored_cases[0]["reason"], "baseline_generator_required"
        )

    def test_scores_keep_case_kinds_separate(self):
        direct = EvalCase("fact:direct", "Where is Acme?", "Seoul")
        paraphrase = EvalCase(
            "fact:para", "What city is Acme in?", "Seoul", kind="generalization"
        )
        report = EvalHarness([direct, paraphrase]).evaluate(
            StubGenerator({direct.prompt: "Seoul", paraphrase.prompt: "Boston"})
        )

        self.assertEqual((report.reliability, report.generalization), (1.0, 0.0))

    def test_registry_rejects_missing_kind_before_generator_call(self):
        case = EvalCase("bad-kind", "Question?", None, kind="typo")
        generator = StubGenerator({case.prompt: "Answer"})

        with self.assertRaisesRegex(ValueError, "Unsupported evaluation kind: typo"):
            EvalHarness([case], evaluators={}).evaluate(generator)
        self.assertEqual(generator.prompts, [])

    def test_custom_evaluator_receives_execution_context(self):
        case = EvalCase("custom", "Question?", "Expected")
        evaluator = AlwaysPassEvaluator()
        report = EvalHarness([case], evaluators={"reliability": evaluator}).evaluate(
            StubGenerator({case.prompt: "Different"})
        )

        self.assertEqual(report.reliability, 1.0)
        self.assertIsInstance(evaluator.contexts[0], EvaluationContext)
        self.assertEqual(evaluator.contexts[0].output, "Different")

    def test_behavior_request_uses_behavior_kind(self):
        request = CorrectionRequest(
            "Answer with a concrete risk.",
            id="behavior",
            kind="behavior",
            chosen="Name the risk.",
            rejected="Looks fine.",
        )
        case = build_eval_cases([request])[0]

        self.assertEqual((case.kind, case.expected), ("behavior", "Name the risk."))
