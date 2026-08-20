from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

from brainwash.eval.metrics import EvalReport, avoids_forbidden, contains_expected
from brainwash.schema import CorrectionRequest


class Generator(Protocol):
    def generate(self, prompt: str) -> str:
        ...


@dataclass(frozen=True)
class EvalCase:
    id: str
    prompt: str
    expected: str | None
    forbidden: str | None = None
    kind: str = "reliability"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_eval_cases(requests: list[CorrectionRequest]) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for request in requests:
        if request.desired_output:
            cases.append(
                EvalCase(
                    id=f"{request.id}:direct",
                    prompt=request.prompt,
                    expected=request.desired_output,
                    forbidden=request.undesired_output,
                    kind="reliability",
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
    def __init__(self, cases: list[EvalCase]) -> None:
        self.cases = cases

    def evaluate(self, generator: Generator) -> EvalReport:
        failures: list[dict[str, str]] = []
        scored = 0
        passed = 0
        locality_total = 0
        locality_passed = 0
        reliability_total = 0
        reliability_passed = 0

        for case in self.cases:
            output = generator.generate(case.prompt)
            ok = True
            if case.expected is not None:
                ok = ok and contains_expected(output, case.expected)
            ok = ok and avoids_forbidden(output, case.forbidden)

            scored += 1
            passed += int(ok)
            if case.kind == "locality":
                locality_total += 1
                locality_passed += int(ok)
            else:
                reliability_total += 1
                reliability_passed += int(ok)
            if not ok:
                failures.append(
                    {
                        "id": case.id,
                        "prompt": case.prompt,
                        "expected": case.expected or "",
                        "forbidden": case.forbidden or "",
                        "output": output,
                    }
                )

        reliability = reliability_passed / reliability_total if reliability_total else 1.0
        locality = locality_passed / locality_total if locality_total else 1.0
        return EvalReport(total=scored, passed=passed, reliability=reliability, locality=locality, failures=failures)

