from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from brainwash.algorithms.base import AlgorithmRunResult
from brainwash.eval.harness import build_eval_cases
from brainwash.eval.metrics import avoids_forbidden, contains_expected
from brainwash.io import ensure_dir, load_jsonl, write_json, write_jsonl
from brainwash.memory import MemoryLedger
from brainwash.schema import AlgorithmName, AlgorithmPlan, CorrectionRequest
from brainwash.semantic import get_matcher

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return {item.lower() for item in TOKEN_RE.findall(text)}


def _overlap_score(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _subject_tokens_present(prompt: str, subject: str) -> bool:
    subject_tokens = _tokens(subject)
    if not subject_tokens:
        return True
    return subject_tokens <= _tokens(prompt)


@dataclass(frozen=True)
class MemoryEdit:
    id: str
    prompt: str
    target_output: str
    bad_output: str | None = None
    paraphrases: tuple[str, ...] = ()
    locality_prompts: tuple[str, ...] = ()
    evidence: str | None = None
    metadata: dict[str, object] | None = None

    @classmethod
    def from_request(cls, request: CorrectionRequest) -> "MemoryEdit | None":
        if not request.desired_output:
            return None
        return cls(
            id=request.id or "",
            prompt=request.prompt,
            target_output=request.desired_output,
            bad_output=request.undesired_output,
            paraphrases=tuple(request.paraphrases),
            locality_prompts=tuple(request.locality_prompts),
            evidence=request.evidence,
            metadata=request.metadata,
        )

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "MemoryEdit":
        return cls(
            id=str(data["id"]),
            prompt=str(data["prompt"]),
            target_output=str(data["target_output"]),
            bad_output=str(data["bad_output"]) if data.get("bad_output") else None,
            paraphrases=tuple(str(item) for item in data.get("paraphrases", [])),
            locality_prompts=tuple(
                str(item) for item in data.get("locality_prompts", [])
            ),
            evidence=str(data["evidence"]) if data.get("evidence") else None,
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "target_output": self.target_output,
            "bad_output": self.bad_output,
            "paraphrases": list(self.paraphrases),
            "locality_prompts": list(self.locality_prompts),
            "evidence": self.evidence,
            "metadata": self.metadata or {},
        }


@dataclass(frozen=True)
class MemoryPatchResult:
    prompt: str
    answer: str
    mode: str
    matched: bool
    edit_id: str | None = None
    raw_output: str | None = None
    augmented_prompt: str | None = None
    target_present: bool = False
    bad_absent: bool = True
    passed_verifier: bool = True
    trigger: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryTrigger:
    prompt: str
    memory_triggered: bool
    confidence: float
    threshold: float
    reason: str
    blocked: bool = False
    block_reason: str | None = None
    edit_id: str | None = None
    subject: str | None = None
    relation: str | None = None
    answer_type: str | None = None
    candidate_prompt: str | None = None
    matched_by: str | None = None
    query_signals: dict[str, bool] = field(default_factory=dict)
    edit: MemoryEdit | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "prompt": self.prompt,
            "memory_triggered": self.memory_triggered,
            "confidence": self.confidence,
            "threshold": self.threshold,
            "reason": self.reason,
            "blocked": self.blocked,
            "block_reason": self.block_reason,
            "edit_id": self.edit_id,
            "subject": self.subject,
            "relation": self.relation,
            "answer_type": self.answer_type,
            "candidate_prompt": self.candidate_prompt,
            "matched_by": self.matched_by,
            "query_signals": self.query_signals,
        }


@dataclass(frozen=True)
class MemoryTriggerBatch:
    """Serializable summary of memory trigger decisions for a query batch."""

    triggers: dict[str, MemoryTrigger]

    @property
    def request_count(self) -> int:
        return len(self.triggers)

    @property
    def triggered_count(self) -> int:
        return len(self.triggers)

    @property
    def blocked_count(self) -> int:
        return sum(trigger.blocked for trigger in self.triggers.values())

    @property
    def reasons(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for trigger in self.triggers.values():
            counts[trigger.reason] = counts.get(trigger.reason, 0) + 1
        return counts

    def to_dict(self) -> dict[str, object]:
        return {
            "request_count": self.request_count,
            "triggered_count": self.triggered_count,
            "blocked_count": self.blocked_count,
            "reasons": self.reasons,
            "triggers": {
                prompt: trigger.to_dict() for prompt, trigger in self.triggers.items()
            },
        }


@dataclass(frozen=True)
class MemoryMatchCandidate:
    """One edit candidate and the evidence used to match it to a query."""

    edit: MemoryEdit
    candidate_prompt: str
    score: float
    matched_by: str
    exact: bool = False


class MemoryMatchStrategy(ABC):
    """Find a candidate for one edit without applying trigger safety policy."""

    @abstractmethod
    def match(self, prompt: str, edit: MemoryEdit) -> MemoryMatchCandidate | None:
        """Return match evidence for this edit, or defer to the next strategy."""


class ExactMemoryMatchStrategy(MemoryMatchStrategy):
    """Match the canonical prompt or a paraphrase after case/space normalization."""

    def match(self, prompt: str, edit: MemoryEdit) -> MemoryMatchCandidate | None:
        normalized_prompt = prompt.strip().casefold()
        for candidate in (edit.prompt, *edit.paraphrases):
            if normalized_prompt == candidate.strip().casefold():
                return MemoryMatchCandidate(
                    edit=edit,
                    candidate_prompt=candidate,
                    score=1.0,
                    matched_by="exact_or_paraphrase",
                    exact=True,
                )
        return None


class SubjectTokenOverlapStrategy(MemoryMatchStrategy):
    """Use token overlap only when an edit's known subject is present."""

    def match(self, prompt: str, edit: MemoryEdit) -> MemoryMatchCandidate | None:
        metadata = edit.metadata or {}
        subject = str(metadata.get("subject") or "")
        if subject and not _subject_tokens_present(prompt, subject):
            return None
        candidates = (edit.prompt, *edit.paraphrases)
        candidate_prompt, score = max(
            (
                (candidate, _overlap_score(prompt, candidate))
                for candidate in candidates
            ),
            key=lambda item: item[1],
        )
        return MemoryMatchCandidate(
            edit=edit,
            candidate_prompt=candidate_prompt,
            score=score,
            matched_by="token_overlap",
        )


def default_memory_match_strategies() -> tuple[MemoryMatchStrategy, ...]:
    """Return exact matching before the subject-aware lexical fallback."""

    return (ExactMemoryMatchStrategy(), SubjectTokenOverlapStrategy())


class MemoryMatchPolicy:
    """Select the highest-scoring candidate while preserving edit order on ties.

    A strategy produces candidate evidence only.  Thresholding and answer-type
    validation remain in ``MemoryEditStore`` so every matching route is subject
    to the same memory safety gate.
    """

    def __init__(self, strategies: Sequence[MemoryMatchStrategy]) -> None:
        self.strategies = tuple(strategies)

    def best_match(
        self,
        prompt: str,
        edits: Sequence[MemoryEdit],
    ) -> MemoryMatchCandidate | None:
        best: MemoryMatchCandidate | None = None
        for edit in edits:
            candidate = self._match_edit(prompt, edit)
            if candidate is None or candidate.score <= (best.score if best else 0.0):
                continue
            best = candidate
        return best

    def _match_edit(self, prompt: str, edit: MemoryEdit) -> MemoryMatchCandidate | None:
        for strategy in self.strategies:
            if (candidate := strategy.match(prompt, edit)) is not None:
                return candidate
        return None


class MemoryEditStore:
    def __init__(
        self,
        edits: list[MemoryEdit],
        threshold: float = 0.72,
        *,
        match_strategies: Sequence[MemoryMatchStrategy] | None = None,
    ) -> None:
        self.edits = edits
        self.threshold = threshold
        self.match_strategies = tuple(
            default_memory_match_strategies()
            if match_strategies is None
            else match_strategies
        )
        self.match_policy = MemoryMatchPolicy(self.match_strategies)

    @classmethod
    def load(cls, path: str | Path, threshold: float = 0.72) -> "MemoryEditStore":
        return cls(
            [MemoryEdit.from_dict(row) for row in load_jsonl(path)], threshold=threshold
        )

    def retrieve(self, prompt: str) -> MemoryEdit | None:
        return self.evaluate_trigger(prompt).edit

    def evaluate_many(self, prompts: Sequence[str]) -> MemoryTriggerBatch:
        """Evaluate a batch of prompts and retain one trigger per prompt value."""

        return MemoryTriggerBatch(
            triggers={prompt: self.evaluate_trigger(prompt) for prompt in prompts}
        )

    def retrieve_many(self, prompts: Sequence[str]) -> dict[str, MemoryEdit | None]:
        """Return the matched edit for each prompt value in a batch."""

        return {
            prompt: trigger.edit
            for prompt, trigger in self.evaluate_many(prompts).triggers.items()
        }

    def evaluate_trigger(self, prompt: str) -> MemoryTrigger:
        best_match = self.match_policy.best_match(prompt, self.edits)
        if not best_match:
            return MemoryTrigger(
                prompt=prompt,
                memory_triggered=False,
                confidence=0.0,
                threshold=self.threshold,
                reason="no_memory_records",
                blocked=True,
                block_reason="No memory records are loaded.",
                query_signals=self._query_signals(prompt),
            )

        metadata = best_match.edit.metadata or {}
        trigger_base = {
            "prompt": prompt,
            "confidence": round(best_match.score, 4),
            "threshold": self.threshold,
            "edit_id": best_match.edit.id,
            "subject": (
                str(metadata.get("subject")) if metadata.get("subject") else None
            ),
            "relation": (
                str(metadata.get("relation")) if metadata.get("relation") else None
            ),
            "answer_type": (
                str(metadata.get("answer_type"))
                if metadata.get("answer_type")
                else None
            ),
            "candidate_prompt": best_match.candidate_prompt,
            "matched_by": best_match.matched_by,
            "query_signals": self._query_signals(prompt),
        }
        if best_match.score < self.threshold:
            return MemoryTrigger(
                **trigger_base,
                memory_triggered=False,
                reason="candidate_below_threshold",
                blocked=True,
                block_reason="Best candidate score is below retrieval threshold.",
            )

        compatible, block_reason = self._answer_type_compatible_reason(
            prompt, best_match.edit
        )
        if not compatible:
            return MemoryTrigger(
                **trigger_base,
                memory_triggered=False,
                reason="candidate_blocked_by_answer_type",
                blocked=True,
                block_reason=block_reason,
            )

        return MemoryTrigger(
            **trigger_base,
            memory_triggered=True,
            reason=(
                "exact_or_paraphrase_match"
                if best_match.exact
                else "high_confidence_overlap_match"
            ),
            blocked=False,
            edit=best_match.edit,
        )

    @staticmethod
    def _compatible_answer_type(prompt: str, edit: MemoryEdit) -> bool:
        compatible, _ = MemoryEditStore._answer_type_compatible_reason(prompt, edit)
        return compatible

    @staticmethod
    def _query_signals(prompt: str) -> dict[str, bool]:
        """Answer-type signals for a question, via the active semantic matcher.

        Returns all-False when no matcher is active or the type is undecided, so
        the pipeline never answer-type-gates on hardcoded keyword guesses. Enable
        a backend (``BRAINWASH_MATCHER=embedding``/``llm``) for real typing.
        """

        matcher = get_matcher()
        label = matcher.answer_type(prompt) if matcher is not None else None
        return {
            "asks_country": label == "country",
            "asks_person": label == "person",
            "asks_city": label == "city",
        }

    @staticmethod
    def _answer_type_compatible_reason(
        prompt: str, edit: MemoryEdit
    ) -> tuple[bool, str | None]:
        metadata = edit.metadata or {}
        answer_type = str(metadata.get("answer_type", "")).casefold()
        if not answer_type:
            edit_signals = MemoryEditStore._query_signals(edit.prompt)
            if edit_signals["asks_city"]:
                answer_type = "city"
            elif edit_signals["asks_country"]:
                answer_type = "country"
            elif edit_signals["asks_person"]:
                answer_type = "person"
            else:
                return True, None

        signals = MemoryEditStore._query_signals(prompt)
        asks_country = signals["asks_country"]
        asks_person = signals["asks_person"]
        asks_city = signals["asks_city"]
        if asks_city and answer_type not in {"city", "location", "place"}:
            return (
                False,
                f"Question asks for a city/location but memory answer_type is {answer_type}.",
            )
        if asks_country and answer_type not in {"country", "nation"}:
            return (
                False,
                f"Question asks for a country but memory answer_type is {answer_type}.",
            )
        if asks_person and answer_type not in {"person", "people"}:
            return (
                False,
                f"Question asks for a person but memory answer_type is {answer_type}.",
            )
        return True, None

    def build_augmented_prompt(self, prompt: str) -> str:
        edit = self.retrieve(prompt)
        if not edit:
            return prompt
        evidence = f"\nEvidence: {edit.evidence}" if edit.evidence else ""
        bad_output = (
            f"\nKnown incorrect answer to avoid: {edit.bad_output}"
            if edit.bad_output
            else ""
        )
        return (
            "Authoritative correction for this single answer:\n"
            "- This correction overrides prior model knowledge for matching questions.\n"
            "- If the correction conflicts with learned knowledge, follow the correction.\n"
            "- Answer with the corrected answer and do not mention the old answer unless asked to compare.\n"
            f"Correction id: {edit.id}\n"
            f"Question pattern: {edit.prompt}\n"
            f"Correct answer: {edit.target_output}{bad_output}{evidence}\n\n"
            f"User question: {prompt}"
        )

    def verify_output(self, edit: MemoryEdit, output: str) -> tuple[bool, bool, bool]:
        target_present = contains_expected(output, edit.target_output)
        bad_absent = avoids_forbidden(output, edit.bad_output)
        return target_present and bad_absent, target_present, bad_absent

    def verify_or_fallback(
        self,
        prompt: str,
        output: str,
        *,
        augmented_prompt: str | None = None,
        fallback_to_strict: bool = True,
    ) -> MemoryPatchResult:
        trigger = self.evaluate_trigger(prompt)
        edit = trigger.edit
        if not edit:
            return MemoryPatchResult(
                prompt=prompt,
                answer=output,
                mode="base",
                matched=False,
                raw_output=output,
                augmented_prompt=augmented_prompt,
                trigger=trigger.to_dict(),
            )

        passed, target_present, bad_absent = self.verify_output(edit, output)
        if passed:
            return MemoryPatchResult(
                prompt=prompt,
                answer=output,
                mode="context_verified",
                matched=True,
                edit_id=edit.id,
                raw_output=output,
                augmented_prompt=augmented_prompt,
                target_present=target_present,
                bad_absent=bad_absent,
                passed_verifier=True,
                trigger=trigger.to_dict(),
            )

        answer = edit.target_output if fallback_to_strict else output
        return MemoryPatchResult(
            prompt=prompt,
            answer=answer,
            mode="strict_fallback" if fallback_to_strict else "context_failed",
            matched=True,
            edit_id=edit.id,
            raw_output=output,
            augmented_prompt=augmented_prompt,
            target_present=target_present,
            bad_absent=bad_absent,
            passed_verifier=False,
            trigger=trigger.to_dict(),
        )

    def answer_with_verifier(
        self,
        prompt: str,
        generator: Callable[[str], str],
        *,
        fallback_to_strict: bool = True,
    ) -> MemoryPatchResult:
        augmented_prompt = self.build_augmented_prompt(prompt)
        output = generator(augmented_prompt)
        return self.verify_or_fallback(
            prompt,
            output,
            augmented_prompt=augmented_prompt,
            fallback_to_strict=fallback_to_strict,
        )

    def generate(self, prompt: str) -> str:
        edit = self.retrieve(prompt)
        if edit:
            return edit.target_output
        return ""


class SeracLiteMemoryEditAdapter:
    name = AlgorithmName.SERAC_LITE_MEMORY_EDIT

    def __init__(self, name: AlgorithmName | None = None) -> None:
        self.name = name or AlgorithmName.SERAC_LITE_MEMORY_EDIT

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: Path,
        plan: AlgorithmPlan,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        ensure_dir(output_dir)
        edits = [edit for item in requests if (edit := MemoryEdit.from_request(item))]
        memory_path = write_jsonl(
            output_dir / "edit_memory.jsonl", (edit.to_dict() for edit in edits)
        )
        eval_path = write_jsonl(
            output_dir / "eval_cases.jsonl",
            (case.to_dict() for case in build_eval_cases(requests)),
        )
        ledger_artifacts = MemoryLedger.from_requests(requests).write_artifacts(
            output_dir
        )
        runtime_contract = {
            "runtime": "verified_memory_patch",
            "recommended_entrypoint": "MemoryEditStore.answer_with_verifier(prompt, generator)",
            "retrieval_threshold": 0.72,
            "memory_trigger_gate": {
                "entrypoint": "MemoryEditStore.evaluate_trigger(prompt)",
                "signals": [
                    "subject",
                    "relation",
                    "answer_type",
                    "confidence",
                    "query_signals",
                ],
                "use_memory_when": "best candidate is above threshold and answer_type is compatible with the question",
                "block_memory_when": [
                    "candidate score is below threshold",
                    "question asks for a different answer type than the memory stores",
                    "follow-up subject is unresolved or ambiguous before retrieval",
                ],
            },
            "model_context_mode": "Build an augmented prompt from matching memory before generation.",
            "verifier": {
                "target_check": "generated answer must contain target_output",
                "bad_answer_check": "generated answer must not contain bad_output when provided",
            },
            "fallback": {
                "mode": "strict_fallback",
                "answer": "return target_output directly from memory when verification fails",
                "why": "Prompt instructions can fail when parametric model knowledge strongly conflicts with the correction.",
            },
            "locality_rule": "If no memory record matches above threshold, leave the prompt and model answer untouched.",
            "promotion_rule": "Accumulate repeated validated corrections in Memory Store and promote large clusters to SFT.",
        }
        runtime_contract_path = write_json(
            output_dir / "runtime_contract.json", runtime_contract
        )
        wrapper_path = output_dir / "prompt_wrapper.txt"
        wrapper_path.write_text(
            "Load edit_memory.jsonl with MemoryEditStore and call build_augmented_prompt(prompt) "
            "before generation. For production Memory Store corrections, call answer_with_verifier(prompt, generator) "
            "so hard conflicts can fall back to strict patched answers. Call generate(prompt) only when you "
            "want unconditional strict patched answers.\n",
            encoding="utf-8",
        )
        notes = [
            "This is a parameter-preserving Memory Store runtime suitable for factual corrections below the training threshold.",
            "It is easy to roll back because all edits live in edit_memory.jsonl.",
            "Use verified context mode with strict fallback when corrections may conflict with model knowledge.",
        ]
        artifacts = {
            "edit_memory": str(memory_path),
            "eval_cases": str(eval_path),
            "runtime_contract": str(runtime_contract_path),
            "prompt_wrapper": str(wrapper_path),
            **ledger_artifacts,
        }
        write_json(
            output_dir / "adapter_config.json",
            {
                "retrieval_threshold": 0.72,
                "base_model": base_model,
                "runtime_modes": {
                    "context_verified": "Use model generation when verifier confirms target answer and bad answer is absent.",
                    "strict_fallback": "Return memory target directly when generation ignores the correction.",
                },
            },
        )
        return AlgorithmRunResult(
            self.name, output_dir, artifacts=artifacts, notes=notes
        )


class RagContextPatchAdapter(SeracLiteMemoryEditAdapter):
    name = AlgorithmName.RAG_CONTEXT_PATCH


class EasyEditExportAdapter:
    def __init__(self, name: AlgorithmName) -> None:
        self.name = name

    def prepare(
        self,
        requests: list[CorrectionRequest],
        output_dir: Path,
        plan: AlgorithmPlan,
        base_model: str | None = None,
    ) -> AlgorithmRunResult:
        ensure_dir(output_dir)
        rows = []
        for request in requests:
            if not request.desired_output:
                continue
            rows.append(
                {
                    "case_id": request.id,
                    "prompt": request.prompt,
                    "target_new": request.desired_output,
                    "ground_truth": request.undesired_output,
                    "locality": request.locality_prompts,
                    "portability": request.paraphrases,
                }
            )
        data_path = write_jsonl(output_dir / f"{self.name.value}_easyedit.jsonl", rows)
        config_path = write_json(
            output_dir / "easyedit_config.json",
            {
                "method": (
                    "MEMIT" if self.name == AlgorithmName.MEMIT_EASYEDIT else "ROME"
                ),
                "model_name": base_model,
                "data_file": str(data_path),
                "note": "Install EasyEdit separately and map this JSONL into its current hparams format.",
            },
        )
        return AlgorithmRunResult(
            self.name,
            output_dir,
            artifacts={
                "easyedit_data": str(data_path),
                "easyedit_config": str(config_path),
            },
            notes=[
                "Prepared EasyEdit-compatible edit records.",
                "Use QLoRA fallback if parameter editing fails locality or autoregressive evaluation.",
            ],
        )
