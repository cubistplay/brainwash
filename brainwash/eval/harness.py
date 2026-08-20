from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Protocol

from brainwash.eval.metrics import (
    EvalReport,
    ScoreBreakdown,
    avoids_forbidden,
    contains_expected,
    outputs_equivalent,
)
from brainwash.schema import CorrectionRequest


class Generator(Protocol):
    def generate(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class EvalCase:
    id: str
    prompt: str
    expected: str | None
    forbidden: str | None = None
    kind: str = "reliability"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CaseVerdict:
    passed: bool | None
    reason: str


@dataclass(frozen=True)
class EvaluationContext:
    case: EvalCase
    output: str
    baseline_output: str | None


class CaseEvaluator(Protocol):
    def evaluate(self, context: EvaluationContext) -> CaseVerdict: ...


class ExpectedAnswerEvaluator:
    def evaluate(self, context: EvaluationContext) -> CaseVerdict:
        case = context.case
        if case.expected is not None and not contains_expected(
            context.output, case.expected
        ):
            return CaseVerdict(False, "expected_answer_missing")
        if not avoids_forbidden(context.output, case.forbidden):
            return CaseVerdict(False, "forbidden_answer_present")
        return CaseVerdict(True, "expected_answer_present")


class LocalityPreservationEvaluator:
    def evaluate(self, context: EvaluationContext) -> CaseVerdict:
        if context.baseline_output is None:
            return CaseVerdict(None, "baseline_generator_required")
        if not outputs_equivalent(context.output, context.baseline_output):
            return CaseVerdict(False, "baseline_output_changed")
        return CaseVerdict(True, "baseline_output_preserved")


class EvaluatorRegistry:
    def __init__(self, evaluators: Mapping[str, CaseEvaluator]) -> None:
        self._evaluators = dict(evaluators)

    @classmethod
    def defaults(cls) -> "EvaluatorRegistry":
        expected = ExpectedAnswerEvaluator()
        return cls(
            {
                "reliability": expected,
                "generalization": expected,
                "behavior": expected,
                "locality": LocalityPreservationEvaluator(),
            }
        )

    def validate(self, cases: list[EvalCase]) -> None:
        missing = sorted({case.kind for case in cases} - self._evaluators.keys())
        if missing:
            raise ValueError(f"Unsupported evaluation kind: {', '.join(missing)}")

    def for_case(self, case: EvalCase) -> CaseEvaluator:
        return self._evaluators[case.kind]


class EvaluationReportBuilder:
    def __init__(self) -> None:
        self._results: list[tuple[EvaluationContext, CaseVerdict]] = []

    def add(self, context: EvaluationContext, verdict: CaseVerdict) -> None:
        self._results.append((context, verdict))

    def build(self) -> EvalReport:
        scores = {
            kind: self._breakdown(kind)
            for kind in {context.case.kind for context, _ in self._results}
        }
        return EvalReport(
            total=sum(score.total for score in scores.values()),
            passed=sum(score.passed for score in scores.values()),
            unscored=sum(score.unscored for score in scores.values()),
            reliability=self._score_for(scores, "reliability"),
            generalization=self._score_for(scores, "generalization"),
            locality=self._score_for(scores, "locality"),
            breakdown=scores,
            failures=self._evidence_for(False),
            unscored_cases=self._evidence_for(None),
        )

    def _breakdown(self, kind: str) -> ScoreBreakdown:
        verdicts = [
            verdict for context, verdict in self._results if context.case.kind == kind
        ]
        passed = sum(verdict.passed is True for verdict in verdicts)
        unscored = sum(verdict.passed is None for verdict in verdicts)
        scored = len(verdicts) - unscored
        return ScoreBreakdown(
            len(verdicts), passed, unscored, passed / scored if scored else None
        )

    @staticmethod
    def _score_for(scores: dict[str, ScoreBreakdown], kind: str) -> float | None:
        score = scores.get(kind)
        return score.score if score else None

    def _evidence_for(self, passed: bool | None) -> list[dict[str, str]]:
        return [
            self._evidence(context, verdict)
            for context, verdict in self._results
            if verdict.passed is passed
        ]

    @staticmethod
    def _evidence(context: EvaluationContext, verdict: CaseVerdict) -> dict[str, str]:
        case = context.case
        evidence = {
            "id": case.id,
            "prompt": case.prompt,
            "expected": case.expected or "",
        }
        evidence.update(
            forbidden=case.forbidden or "", output=context.output, reason=verdict.reason
        )
        if context.baseline_output is not None:
            evidence["baseline_output"] = context.baseline_output
        return evidence


def build_eval_cases(requests: list[CorrectionRequest]) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for request in requests:
        if request.desired_output:
            direct_kind = "behavior" if request.is_behavioral else "reliability"
            cases.append(
                EvalCase(
                    id=f"{request.id}:direct",
                    prompt=request.prompt,
                    expected=request.desired_output,
                    forbidden=request.undesired_output,
                    kind=direct_kind,
                )
            )
            for index, prompt in enumerate(request.paraphrases):
                cases.append(
                    EvalCase(
                        id=f"{request.id}:para:{index}",
                        prompt=prompt,
                        expected=request.desired_output,
                        forbidden=request.undesired_output,
                        kind="generalization",
                    )
                )
            for index, prompt in enumerate(request.locality_prompts):
                cases.append(
                    EvalCase(
                        id=f"{request.id}:locality:{index}",
                        prompt=prompt,
                        expected=None,
                        forbidden=request.desired_output,
                        kind="locality",
                    )
                )
    return cases


class EvalHarness:
    def __init__(
        self,
        cases: list[EvalCase],
        evaluators: Mapping[str, CaseEvaluator] | None = None,
    ) -> None:
        self.cases = cases
        self._registry = (
            EvaluatorRegistry.defaults()
            if evaluators is None
            else EvaluatorRegistry(evaluators)
        )

    def evaluate(
        self,
        generator: Generator,
        *,
        baseline_generator: Generator | None = None,
    ) -> EvalReport:
        self._registry.validate(self.cases)
        report = EvaluationReportBuilder()
        for case in self.cases:
            context = EvaluationContext(
                case=case,
                output=generator.generate(case.prompt),
                baseline_output=self._baseline_output(case, baseline_generator),
            )
            verdict = self._registry.for_case(case).evaluate(context)
            report.add(context, verdict)
        return report.build()

    @staticmethod
    def _baseline_output(
        case: EvalCase,
        baseline_generator: Generator | None,
    ) -> str | None:
        if case.kind != "locality" or baseline_generator is None:
            return None
        return baseline_generator.generate(case.prompt)
