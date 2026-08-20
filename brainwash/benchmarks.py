from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from brainwash.schema import CorrectionRequest
from brainwash.semantic import get_matcher


def _target_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        if "str" in value:
            return str(value["str"])
        if "value" in value:
            return str(value["value"])
    return str(value)


def _prompts_from_items(items: Any) -> list[str]:
    if not items:
        return []
    if isinstance(items, str):
        return [items]
    prompts = []
    for item in items:
        if isinstance(item, str):
            prompts.append(item)
        elif isinstance(item, dict):
            prompt = item.get("prompt") or item.get("question")
            if prompt:
                prompts.append(str(prompt))
    return prompts


def _prompts_matching_answer(items: Any, target: str) -> list[str]:
    if not items:
        return []
    prompts = []
    target_key = target.casefold()
    for item in items:
        if isinstance(item, str):
            prompts.append(item)
            continue
        if not isinstance(item, dict):
            continue
        prompt = item.get("prompt") or item.get("question")
        answer = _target_str(
            item.get("answer") or item.get("target") or item.get("target_new")
        )
        if prompt and (answer is None or answer.casefold() == target_key):
            prompts.append(str(prompt))
    return prompts


def _question_from_template(prompt: str, subject: str) -> str:
    if "{}" in prompt:
        filled = prompt.format(subject).strip()
    else:
        filled = prompt.strip()
    lowered = filled.casefold()
    if lowered.startswith(("who ", "what ", "where ", "when ", "which ", "how ")):
        return filled
    return filled.rstrip(".") + "?"


def _infer_answer_type(prompt: str, relation: str | None = None) -> str | None:
    """Expected answer category for a dataset prompt, via the active matcher.

    No hardcoded relation vocabulary: when no semantic backend is enabled this
    returns ``None`` and the built request simply carries no ``answer_type``
    metadata, rather than guessing from a keyword list tuned to one benchmark.
    Enable a backend (``BRAINWASH_MATCHER=embedding``/``llm``) to populate it.
    """

    matcher = get_matcher()
    if matcher is None:
        return None
    question = prompt if not relation else f"{prompt} ({relation})"
    return matcher.answer_type(question)


@dataclass(frozen=True)
class BenchmarkProvenance:
    """Source coordinates needed to trace a request back to its benchmark row."""

    source: str
    case_id: Any
    rewrite_index: int | None = None

    @classmethod
    def from_row(
        cls,
        source: str,
        row: Mapping[str, Any],
        fallback_case_id: int,
        rewrite_index: int | None = None,
    ) -> "BenchmarkProvenance":
        return cls(
            source=source,
            case_id=row.get("case_id", row.get("example_type", fallback_case_id)),
            rewrite_index=rewrite_index,
        )

    @property
    def reference(self) -> str:
        """Compact source coordinate for reports and audit logs."""
        suffix = "" if self.rewrite_index is None else f"#{self.rewrite_index}"
        return f"{self.source}:{self.case_id}{suffix}"

    def to_metadata(self) -> dict[str, object]:
        return {
            "benchmark_source": self.source,
            "benchmark_case_id": self.case_id,
            "benchmark_rewrite_index": self.rewrite_index,
            "benchmark_reference": self.reference,
        }


@dataclass(frozen=True)
class BenchmarkRequestSpec:
    id: str
    prompt: str
    target: str
    bad: str | None
    subject: str
    relation: str
    evidence: str
    paraphrases: tuple[str, ...] = ()
    locality_prompts: tuple[str, ...] = ()
    extra_metadata: Mapping[str, object] = field(default_factory=dict)
    provenance: BenchmarkProvenance | None = None


class BenchmarkRequestFactory:
    """Build fact-edit requests while preserving shared metadata invariants."""

    def __init__(
        self,
        answer_type_resolver: Callable[[str, str | None], str | None] | None = None,
    ) -> None:
        self._answer_type_resolver = answer_type_resolver or _infer_answer_type

    def create(self, spec: BenchmarkRequestSpec) -> CorrectionRequest:
        provenance_metadata = spec.provenance.to_metadata() if spec.provenance else {}
        metadata = {
            **provenance_metadata,
            **dict(spec.extra_metadata),
            "subject": spec.subject,
            "relation": spec.relation,
        }
        answer_type = self._answer_type_resolver(spec.prompt, spec.relation)
        if answer_type:
            metadata["answer_type"] = answer_type
        return CorrectionRequest(
            id=spec.id,
            kind="fact",
            prompt=spec.prompt,
            bad_output=spec.bad,
            target_output=spec.target,
            paraphrases=list(spec.paraphrases),
            locality_prompts=list(spec.locality_prompts),
            evidence=spec.evidence,
            metadata=metadata,
        )


def load_counterfact_requests(
    rows: Iterable[dict[str, Any]], limit: int | None = None
) -> list[CorrectionRequest]:
    requests: list[CorrectionRequest] = []
    factory = BenchmarkRequestFactory()
    for row in rows:
        rewrite = row.get("requested_rewrite", row)
        if isinstance(rewrite, list):
            rewrite = rewrite[0] if rewrite else {}
        subject = str(rewrite.get("subject", row.get("subject", ""))).strip()
        prompt_template = str(rewrite.get("prompt", row.get("prompt", ""))).strip()
        target = _target_str(rewrite.get("target_new", row.get("target_new")))
        bad = _target_str(
            rewrite.get("target_true", row.get("target_true", row.get("ground_truth")))
        )
        if not subject or not prompt_template or not target:
            continue
        prompt = str(
            row.get("question")
            or rewrite.get("question")
            or _question_from_template(prompt_template, subject)
        )
        paraphrases = _prompts_from_items(
            row.get("paraphrase_prompts") or row.get("portability")
        )
        locality = _prompts_from_items(
            row.get("neighborhood_prompts")
            or row.get("locality_prompts")
            or row.get("locality")
        )
        relation = str(rewrite.get("relation_id", row.get("relation", "")))
        requests.append(
            factory.create(
                BenchmarkRequestSpec(
                    id=f"counterfact-{row.get('case_id', len(requests))}",
                    prompt=prompt,
                    target=target,
                    bad=bad,
                    subject=subject,
                    relation=relation,
                    paraphrases=tuple(paraphrases),
                    locality_prompts=locality,
                    evidence="CounterFact-style benchmark sample.",
                    provenance=BenchmarkProvenance.from_row(
                        "counterfact", row, len(requests)
                    ),
                )
            )
        )
        if limit and len(requests) >= limit:
            break
    return requests


def load_knowedit_requests(
    rows: Iterable[dict[str, Any]], limit: int | None = None
) -> list[CorrectionRequest]:
    requests: list[CorrectionRequest] = []
    factory = BenchmarkRequestFactory()
    for row in rows:
        subject = str(row.get("subject", "")).strip()
        target = _target_str(row.get("target_new", row.get("target")))
        bad = _target_str(
            row.get("ground_truth", row.get("target_true", row.get("bad_output")))
        )
        prompt = str(row.get("question") or row.get("prompt", "")).strip()
        if subject and "{}" in prompt:
            prompt = _question_from_template(prompt, subject)
        if not prompt or not target:
            continue
        relation = str(row.get("relation", row.get("relation_id", "")))
        requests.append(
            factory.create(
                BenchmarkRequestSpec(
                    id=f"knowedit-{row.get('case_id', len(requests))}",
                    prompt=prompt,
                    target=target,
                    bad=bad,
                    subject=subject,
                    relation=relation,
                    paraphrases=tuple(
                        _prompts_from_items(
                            row.get("portability") or row.get("paraphrase_prompts")
                        )
                    ),
                    locality_prompts=tuple(
                        _prompts_from_items(
                            row.get("locality") or row.get("locality_prompts")
                        )
                    ),
                    evidence="KnowEdit-style benchmark sample.",
                    provenance=BenchmarkProvenance.from_row(
                        "knowedit", row, len(requests)
                    ),
                )
            )
        )
        if limit and len(requests) >= limit:
            break
    return requests


def load_mquake_requests(
    rows: Iterable[dict[str, Any]], limit: int | None = None
) -> tuple[list[CorrectionRequest], list[dict[str, Any]]]:
    requests: list[CorrectionRequest] = []
    multihop_cases: list[dict[str, Any]] = []
    factory = BenchmarkRequestFactory()
    for row in rows:
        case_id = row.get("case_id", len(multihop_cases))
        for index, rewrite in enumerate(row.get("requested_rewrite", [])):
            subject = str(rewrite.get("subject", "")).strip()
            prompt_template = str(rewrite.get("prompt", "")).strip()
            target = _target_str(rewrite.get("target_new"))
            bad = _target_str(rewrite.get("target_true"))
            if not subject or not prompt_template or not target:
                continue
            prompt = str(
                rewrite.get("question")
                or _question_from_template(prompt_template, subject)
            )
            relation = str(rewrite.get("relation_id", ""))
            requests.append(
                factory.create(
                    BenchmarkRequestSpec(
                        id=f"mquake-{case_id}-{index}",
                        prompt=prompt,
                        target=target,
                        bad=bad,
                        subject=subject,
                        relation=relation,
                        paraphrases=tuple(
                            _prompts_matching_answer(row.get("new_single_hops"), target)
                        ),
                        evidence="MQuAKE-style benchmark sample.",
                        extra_metadata={"mquake_case_id": case_id},
                        provenance=BenchmarkProvenance.from_row(
                            "mquake", row, len(requests), len(requests)
                        ),
                    )
                )
            )
        multihop_cases.append(
            {
                "case_id": case_id,
                "questions": _prompts_from_items(row.get("questions")),
                "old_answer": _target_str(row.get("answer")),
                "new_answer": _target_str(row.get("new_answer")),
                "new_single_hops": row.get("new_single_hops", []),
            }
        )
        if limit and len(multihop_cases) >= limit:
            break
    return requests, multihop_cases


def load_ripple_requests(
    rows: Iterable[dict[str, Any]], limit: int | None = None
) -> tuple[list[CorrectionRequest], list[dict[str, Any]]]:
    requests: list[CorrectionRequest] = []
    criteria: list[dict[str, Any]] = []
    factory = BenchmarkRequestFactory()
    for row in rows:
        edit = row.get("edit", {})
        original = (
            edit.get("original_fact", {})
            if isinstance(edit.get("original_fact"), dict)
            else {}
        )
        prompt = str(edit.get("question") or edit.get("prompt", "")).strip()
        target = _target_str(edit.get("target_new", edit.get("target")))
        bad = _target_str(original.get("target", original.get("target_true")))
        subject = str(edit.get("subject", edit.get("subject_id", "")))
        if not prompt or not target:
            continue
        alias_prompts: list[str] = []
        locality_prompts: list[str] = []
        for key, value in row.items():
            if key in {"edit", "example_type"} or not isinstance(value, list):
                continue
            test_prompts = []
            for criterion in value:
                test_prompts.extend(_prompts_from_items(criterion.get("test_queries")))
            criteria.append(
                {"case": len(requests), "criterion": key, "prompts": test_prompts}
            )
            if "alias" in key.casefold() or "generalization" in key.casefold():
                alias_prompts.extend(test_prompts)
            if "specific" in key.casefold() or "forget" in key.casefold():
                locality_prompts.extend(test_prompts)
        relation = str(edit.get("relation", ""))
        requests.append(
            factory.create(
                BenchmarkRequestSpec(
                    id=f"ripple-{row.get('example_type', len(requests))}-{len(requests)}",
                    prompt=prompt,
                    target=target,
                    bad=bad,
                    subject=subject,
                    relation=relation,
                    paraphrases=tuple(alias_prompts),
                    locality_prompts=tuple(locality_prompts),
                    evidence="RippleEdits-style benchmark sample.",
                    provenance=BenchmarkProvenance.from_row(
                        "ripple", row, len(requests)
                    ),
                )
            )
        )
        if limit and len(requests) >= limit:
            break
    return requests, criteria
