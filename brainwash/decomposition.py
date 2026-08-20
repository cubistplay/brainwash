from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Iterable, Mapping, Protocol

from brainwash.algorithms.memory_edit import MemoryEdit, MemoryEditStore
from brainwash.semantic import get_matcher

DEFAULT_SOURCE_PRIORITY = ("memory_store", "support_store", "base_model")
PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z0-9_-]+)\.answer\s*\}\}")

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _normalize_question(value: str) -> str:
    return " ".join(TOKEN_RE.findall(value.casefold()))


def _support_tokens(value: str) -> set[str]:
    """Generic, language-agnostic content tokens.

    Deliberately free of domain relation synonyms or English stopword lists:
    semantic understanding (synonymy, answer typing) is the matcher's job, not a
    hand-maintained dictionary that only fits one benchmark's relations.
    """

    return {token for token in TOKEN_RE.findall(value.casefold()) if len(token) > 1}


def _infer_question_answer_type(question: str) -> str | None:
    """Expected answer category via the active semantic matcher, else unknown.

    There is no hardcoded fallback: without a matcher this returns ``None`` and
    callers simply do not answer-type-gate, rather than pretending to know
    domain relations from a keyword list.
    """

    matcher = get_matcher()
    if matcher is not None:
        return matcher.answer_type(question)
    return None


def _answer_types_match(expected: str | None, candidate: str | None) -> bool:
    if not expected or not candidate:
        return True
    if expected == candidate:
        return True
    if expected == "country" and candidate in {"nation"}:
        return True
    if expected == "city" and candidate in {"location", "place"}:
        return True
    return False


@dataclass(frozen=True)
class DecompositionStep:
    id: str
    query: str
    source_priority: tuple[str, ...] = DEFAULT_SOURCE_PRIORITY

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "DecompositionStep":
        priority = data.get("source_priority") or DEFAULT_SOURCE_PRIORITY
        return cls(
            id=str(data["id"]),
            query=str(data["query"]),
            source_priority=tuple(str(item) for item in priority),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DecompositionPlan:
    question: str
    steps: tuple[DecompositionStep, ...]
    final_answer_from: str
    answer_type: str | None = None
    planner: str = "unknown"

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "DecompositionPlan":
        steps = tuple(
            DecompositionStep.from_dict(item) for item in data.get("steps", [])
        )
        final_answer_from = str(
            data.get("final_answer_from") or (steps[-1].id if steps else "")
        )
        return cls(
            question=str(data.get("question", "")),
            steps=steps,
            final_answer_from=final_answer_from,
            answer_type=str(data["answer_type"]) if data.get("answer_type") else None,
            planner=str(data.get("planner", "json")),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "answer_type": self.answer_type,
            "planner": self.planner,
            "steps": [step.to_dict() for step in self.steps],
            "final_answer_from": self.final_answer_from,
        }


@dataclass(frozen=True)
class StepResult:
    id: str
    query: str
    rendered_query: str
    answer: str
    source: str
    matched_memory_id: str | None = None
    confidence: float | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SupportRetrieval:
    """Support-store answer with the route that produced it."""

    query: str
    normalized_query: str
    answer: str | None
    source: str
    score: float | None
    reason: str

    @property
    def matched(self) -> bool:
        return self.answer is not None

    @classmethod
    def for_query(
        cls,
        question: str,
        answer: str | None,
        source: str,
        score: float | None,
        reason: str,
    ) -> "SupportRetrieval":
        return cls(
            question, _normalize_question(question), answer, source, score, reason
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DecompositionAnswer:
    prompt: str
    answer: str
    mode: str
    matched: bool
    memory_used: bool
    plan: dict[str, object] | None
    steps: list[dict[str, object]]
    reason: str | None = None

    @property
    def subquestions(self) -> list[str]:
        return [str(step["rendered_query"]) for step in self.steps]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["subquestions"] = self.subquestions
        return data


@dataclass(frozen=True)
class MemoryCandidate:
    edit_id: str
    prompt: str
    target_output: str
    bad_output: str | None
    subject: str | None
    relation: str | None
    answer_type: str | None
    score: float
    reason: str
    can_answer_directly: bool = False

    def to_prompt_dict(self) -> dict[str, object]:
        return {
            "id": self.edit_id,
            "question": self.prompt,
            "answer": self.target_output,
            "bad_answer": self.bad_output,
            "subject": self.subject,
            "relation": self.relation,
            "answer_type": self.answer_type,
            "score": round(self.score, 4),
            "can_answer_directly": self.can_answer_directly,
        }


class Planner(Protocol):
    def plan(self, question: str) -> DecompositionPlan | None: ...


@dataclass(frozen=True)
class DynamicEvidenceAction:
    action: str
    query: str = ""
    answer_from: str = ""
    answer: str = ""
    answer_type: str | None = None
    reason: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "DynamicEvidenceAction":
        answer_type = str(data["answer_type"]) if data.get("answer_type") else None
        if answer_type and answer_type.casefold() in {"null", "none"}:
            answer_type = None
        return cls(
            action=str(data.get("action", "give_up")),
            query=str(data.get("query") or ""),
            answer_from=str(data.get("answer_from") or ""),
            answer=str(data.get("answer") or ""),
            answer_type=answer_type,
            reason=str(data["reason"]) if data.get("reason") else None,
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class DynamicPlanner(Protocol):
    name: str

    def next_action(self, context: dict[str, object]) -> DynamicEvidenceAction: ...


@dataclass
class DynamicEvidenceState:
    """Mutable execution state shared by dynamic evidence action stages."""

    question: str
    target_answer_type: str | None
    base_answer: str
    planner_name: str
    step_results: list[StepResult] = field(default_factory=list)
    answers_by_id: dict[str, str] = field(default_factory=dict)
    actions: list[dict[str, object]] = field(default_factory=list)
    memory_dependencies: list[dict[str, object]] = field(default_factory=list)
    memory_used: bool = False

    def record_action(self, action: DynamicEvidenceAction) -> None:
        self.actions.append(action.to_dict())

    def record_dependencies(self, dependencies: Iterable[dict[str, object]]) -> None:
        known_ids = {str(item.get("id")) for item in self.memory_dependencies}
        for dependency in dependencies:
            dependency_id = str(dependency.get("id"))
            if dependency_id not in known_ids:
                self.memory_dependencies.append(dependency)
                known_ids.add(dependency_id)
        if self.memory_dependencies:
            self.memory_used = True

    def record_step(self, result: StepResult) -> None:
        self.step_results.append(result)
        self.answers_by_id[result.id] = result.answer
        self.memory_used = self.memory_used or result.source == "memory_store"

    def next_step_id(self) -> str:
        return f"s{len(self.step_results) + 1}"


class DynamicActionStage(Protocol):
    """Strategy for one planner action in a dynamic evidence execution."""

    def execute(
        self,
        executor: "DynamicEvidenceExecutor",
        state: DynamicEvidenceState,
        action: DynamicEvidenceAction,
        context: dict[str, object],
    ) -> DecompositionAnswer | None: ...


class AnswerActionStage:
    def execute(
        self,
        executor: "DynamicEvidenceExecutor",
        state: DynamicEvidenceState,
        action: DynamicEvidenceAction,
        context: dict[str, object],
    ) -> DecompositionAnswer | None:
        return executor._handle_answer_action(state, action, context)


class AskActionStage:
    def execute(
        self,
        executor: "DynamicEvidenceExecutor",
        state: DynamicEvidenceState,
        action: DynamicEvidenceAction,
        context: dict[str, object],
    ) -> DecompositionAnswer | None:
        return executor._handle_ask_action(state, action, context)


class InvalidActionStage:
    def execute(
        self,
        executor: "DynamicEvidenceExecutor",
        state: DynamicEvidenceState,
        action: DynamicEvidenceAction,
        context: dict[str, object],
    ) -> DecompositionAnswer:
        return executor._failure_from_state(
            state,
            action.reason or "Planner did not produce a next question.",
        )


class DynamicActionStageRegistry:
    """Maps planner action names to the execution strategy for that action."""

    def __init__(
        self,
        stages: Mapping[str, DynamicActionStage],
        *,
        fallback: DynamicActionStage | None = None,
    ) -> None:
        self._stages = dict(stages)
        self._fallback = fallback or InvalidActionStage()

    @classmethod
    def defaults(cls) -> "DynamicActionStageRegistry":
        return cls({"answer": AnswerActionStage(), "ask": AskActionStage()})

    def for_action(self, action: DynamicEvidenceAction) -> DynamicActionStage:
        return self._stages.get(action.action, self._fallback)


class JsonPlanner:
    """Adapter for an LLM planner that returns a JSON decomposition plan."""

    def __init__(self, planner: Callable[[str], str]) -> None:
        self.planner = planner

    def plan(self, question: str) -> DecompositionPlan | None:
        raw = self.planner(question)
        data = json.loads(raw)
        data.setdefault("question", question)
        data.setdefault("planner", "llm_json")
        plan = DecompositionPlan.from_dict(data)
        return plan if plan.steps else None


class HybridMemoryRetriever:
    """Small in-process hybrid retriever over MemoryEditStore records.

    It combines direct trigger checks, entity/relation lexical overlap, and prompt
    token overlap. Embedding recall can be added behind the same search() method.
    """

    def __init__(self, store: MemoryEditStore) -> None:
        self.store = store

    def search(self, question: str, limit: int = 5) -> list[MemoryCandidate]:
        trigger = self.store.evaluate_trigger(question)
        candidates: dict[str, MemoryCandidate] = {}
        if trigger.edit:
            edit = trigger.edit
            candidates[edit.id] = self._candidate_from_edit(
                edit,
                score=trigger.confidence,
                reason=trigger.reason,
                can_answer_directly=True,
            )

        matcher_on = get_matcher() is not None
        question_tokens = self._tokens(question)
        question_key = _normalize_question(question)
        for edit in getattr(self.store, "edits", []):
            metadata = edit.metadata or {}
            subject = str(metadata.get("subject", ""))
            relation = str(metadata.get("relation", ""))
            fields = [edit.prompt, *edit.paraphrases, subject, relation]
            overlap = max(
                (
                    self._overlap(question_tokens, self._tokens(field))
                    for field in fields
                    if field
                ),
                default=0.0,
            )
            entity_bonus = (
                0.25
                if subject and _normalize_question(subject) in question_key
                else 0.0
            )
            relation_bonus = (
                0.15
                if relation and self._relation_hint_matches(question, relation)
                else 0.0
            )
            score = min(0.99, overlap + entity_bonus + relation_bonus)
            if score <= 0 and not matcher_on:
                continue
            existing = candidates.get(edit.id)
            if existing and existing.score >= score:
                continue
            candidates[edit.id] = self._candidate_from_edit(
                edit,
                score=score,
                reason="hybrid_lexical",
                can_answer_directly=bool(existing and existing.can_answer_directly),
            )

        ranked = sorted(candidates.values(), key=lambda item: item.score, reverse=True)
        ranked = self._semantic_rerank(question, ranked)
        return ranked[:limit]

    @staticmethod
    def _semantic_rerank(
        question: str,
        ranked: list[MemoryCandidate],
        pool_cap: int = 128,
    ) -> list[MemoryCandidate]:
        """Hybrid rerank: blend lexical score with embedding similarity.

        Final score = ``0.4 * lexical + 0.6 * embedding`` (both in ``[0, 1]``), so
        the lexical term keeps entity precision while the embedding term supplies
        recall for paraphrases / cross-language questions that share no tokens.
        Up to ``pool_cap`` candidates are embedded per query — a bounded cost for
        the correction store (hundreds–thousands of edits). With no active matcher
        this is a no-op and lexical order is preserved.

        (A future optimization is to cache each edit's vector at insert time so
        the per-query cost drops to one query embedding + cosine dot products.)
        """

        matcher = get_matcher()
        if matcher is None or not ranked:
            return ranked

        head, tail = ranked[:pool_cap], ranked[pool_cap:]
        sims = matcher.similarity(question, [item.prompt for item in head])
        rescored: list[MemoryCandidate] = []
        for item, sim in zip(head, sims):
            blended = 0.4 * item.score + 0.6 * sim
            if item.can_answer_directly:
                blended = max(blended, item.score)
            rescored.append(replace(item, score=min(0.99, blended)))
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored + tail

    @staticmethod
    def _candidate_from_edit(
        edit: MemoryEdit,
        *,
        score: float,
        reason: str,
        can_answer_directly: bool,
    ) -> MemoryCandidate:
        metadata = edit.metadata or {}
        prompt_answer_type = _infer_question_answer_type(edit.prompt)
        return MemoryCandidate(
            edit_id=edit.id,
            prompt=edit.prompt,
            target_output=edit.target_output,
            bad_output=edit.bad_output,
            subject=str(metadata.get("subject")) if metadata.get("subject") else None,
            relation=(
                str(metadata.get("relation")) if metadata.get("relation") else None
            ),
            answer_type=prompt_answer_type
            or (
                str(metadata.get("answer_type"))
                if metadata.get("answer_type")
                else None
            ),
            score=score,
            reason=reason,
            can_answer_directly=can_answer_directly,
        )

    @staticmethod
    def _tokens(value: str) -> set[str]:
        return _support_tokens(value or "")

    @staticmethod
    def _overlap(left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)

    @staticmethod
    def _relation_hint_matches(question: str, relation: str) -> bool:
        relation_key = _normalize_question(relation)
        if not relation_key or re.fullmatch(r"p\d+", relation_key):
            return False
        question_key = _normalize_question(question)
        return relation_key in question_key


class MemoryAwareHeuristicPlanner:
    """No-API smoke planner. It never uses dataset-provided decomposition hints."""

    def __init__(
        self, retriever: HybridMemoryRetriever, *, min_score: float = 0.18
    ) -> None:
        self.retriever = retriever
        self.min_score = min_score

    def plan(self, question: str) -> DecompositionPlan | None:
        candidates = [
            item
            for item in self.retriever.search(question)
            if item.score >= self.min_score
        ]
        if not candidates:
            return None
        candidate = candidates[0]
        question_key = question.casefold()
        if "country" in question_key and candidate.answer_type == "city":
            return DecompositionPlan(
                question=question,
                answer_type="country",
                planner="memory_aware_heuristic",
                steps=(
                    DecompositionStep(id="s1", query=candidate.prompt),
                    DecompositionStep(
                        id="s2", query="Which country is {{s1.answer}} in?"
                    ),
                ),
                final_answer_from="s2",
            )
        if "head of state" in question_key and candidate.answer_type == "country":
            return DecompositionPlan(
                question=question,
                answer_type="person",
                planner="memory_aware_heuristic",
                steps=(
                    DecompositionStep(id="s1", query=candidate.prompt),
                    DecompositionStep(
                        id="s2", query="Who is the head of state of {{s1.answer}}?"
                    ),
                ),
                final_answer_from="s2",
            )
        return None


class OpenAICompatiblePlanner:
    """LLM planner using an OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        retriever: HybridMemoryRetriever,
        *,
        api_key: str | None = None,
        model: str | None = None,
        url: str | None = None,
        timeout: int = 45,
    ) -> None:
        self.retriever = retriever
        self.api_key = (
            api_key
            or os.environ.get("BRAINWASH_PLANNER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        self.model = model or os.environ.get("BRAINWASH_PLANNER_MODEL") or "gpt-4o-mini"
        self.url = (
            url
            or os.environ.get("BRAINWASH_PLANNER_URL")
            or "https://api.openai.com/v1/chat/completions"
        )
        self.timeout = timeout

    def plan(self, question: str) -> DecompositionPlan | None:
        if not self.api_key:
            raise RuntimeError(
                "Missing planner API key. Set BRAINWASH_PLANNER_API_KEY or OPENAI_API_KEY."
            )
        candidates = self.retriever.search(question, limit=6)
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a decomposition planner. Return only valid JSON. "
                        "Do not answer the user question. Create a minimal plan of single-hop questions. "
                        "Use memory candidates when relevant, especially for updated facts. "
                        "Each step must have id, query, and optional source_priority. "
                        "Use placeholders like {{s1.answer}} when later steps depend on earlier answers."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": question,
                            "memory_candidates": [
                                item.to_prompt_dict() for item in candidates
                            ],
                            "required_schema": {
                                "answer_type": "person|city|country|date|organization|text|null",
                                "steps": [{"id": "s1", "query": "single-hop question"}],
                                "final_answer_from": "step id",
                            },
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        plan_data = _extract_json_object(content)
        plan_data.setdefault("question", question)
        plan_data.setdefault("planner", "openai_compatible")
        plan = DecompositionPlan.from_dict(plan_data)
        return plan if plan.steps else None


class OAuthCliPlanner:
    """Planner backed by the local OAuth CLI client in api/oauth_cli_client.py."""

    def __init__(
        self,
        retriever: HybridMemoryRetriever,
        *,
        provider: str = "codex",
        model: str | None = None,
        timeout: int = 300,
        complete_func: Callable[[str, str], str] | None = None,
    ) -> None:
        self.retriever = retriever
        self.provider = provider
        self.model = model
        self.timeout = timeout
        self.complete_func = complete_func

    def plan(self, question: str) -> DecompositionPlan | None:
        candidates = self.retriever.search(question, limit=6)
        system = _planner_system_prompt()
        prompt = _planner_user_prompt(question, candidates)
        if self.complete_func:
            content = self.complete_func(prompt, system)
        else:
            from api.oauth_cli_client import OAuthCliConfig, complete

            kwargs: dict[str, object] = {"timeout_s": self.timeout}
            if self.provider == "codex" and self.model:
                kwargs["gpt_model"] = self.model
            if self.provider == "claude" and self.model:
                kwargs["claude_model"] = self.model
            config = OAuthCliConfig(**kwargs)
            content = complete(self.provider, prompt, system=system, config=config)
        plan_data = _extract_json_object(content)
        plan_data.setdefault("question", question)
        plan_data.setdefault("planner", f"oauth_cli_{self.provider}")
        plan = DecompositionPlan.from_dict(plan_data)
        return plan if plan.steps else None


class OAuthCliDynamicPlanner:
    """Evidence-aware one-step planner backed by the local OAuth CLI client."""

    name = "dynamic_oauth_cli"

    def __init__(
        self,
        *,
        provider: str = "codex",
        model: str | None = None,
        timeout: int = 300,
        complete_func: Callable[[str, str], str] | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.timeout = timeout
        self.complete_func = complete_func

    def next_action(self, context: dict[str, object]) -> DynamicEvidenceAction:
        system = _dynamic_planner_system_prompt()
        prompt = _dynamic_planner_user_prompt(context)
        if self.complete_func:
            content = self.complete_func(prompt, system)
        else:
            from api.oauth_cli_client import OAuthCliConfig, complete

            kwargs: dict[str, object] = {"timeout_s": self.timeout}
            if self.provider == "codex" and self.model:
                kwargs["gpt_model"] = self.model
            if self.provider == "claude" and self.model:
                kwargs["claude_model"] = self.model
            config = OAuthCliConfig(**kwargs)
            content = complete(self.provider, prompt, system=system, config=config)
        data = _extract_json_object(content)
        return DynamicEvidenceAction.from_dict(data)


class SupportKnowledgeStore:
    def __init__(self, qa_pairs: Iterable[tuple[str, str]] = ()) -> None:
        self._answers: dict[str, str] = {}
        self._items: list[tuple[str, str, set[str], str | None]] = []
        for question, answer in qa_pairs:
            self.add(question, answer)

    def add(self, question: str, answer: str) -> None:
        if question and answer:
            self._answers[_normalize_question(question)] = answer
            self._items.append(
                (
                    question,
                    answer,
                    _support_tokens(question),
                    _infer_question_answer_type(question),
                )
            )

    def retrieve(self, question: str) -> str | None:
        return self.retrieve_with_trace(question).answer

    def retrieve_with_trace(self, question: str) -> SupportRetrieval:
        exact = self._answers.get(_normalize_question(question))
        if exact:
            return SupportRetrieval.for_query(
                question, exact, "exact", 1.0, "normalized question matched"
            )

        matcher = get_matcher()
        if matcher is not None and self._items:
            semantic, semantic_score = self._semantic_retrieve(question, matcher)
            if semantic is not None:
                return SupportRetrieval.for_query(
                    question,
                    semantic,
                    "semantic",
                    semantic_score,
                    "semantic similarity matched",
                )

        query_tokens = _support_tokens(question)
        expected_answer_type = _infer_question_answer_type(question)
        if expected_answer_type == "city":
            query_tokens.add("location")
        if len(query_tokens) < 2:
            return SupportRetrieval.for_query(
                question, None, "none", None, "not enough query tokens"
            )

        best_answer = None
        best_score = 0.0
        for _, answer, candidate_tokens, candidate_answer_type in self._items:
            if not _answer_types_match(expected_answer_type, candidate_answer_type):
                continue
            if len(candidate_tokens) < 2:
                continue
            intersection = len(query_tokens & candidate_tokens)
            union = len(query_tokens | candidate_tokens)
            if not union:
                continue
            score = intersection / union
            if score > best_score:
                best_score = score
                best_answer = answer
        if best_answer is None or best_score < 0.6:
            return SupportRetrieval.for_query(
                question,
                None,
                "none",
                best_score or None,
                "no lexical match above threshold",
            )
        return SupportRetrieval.for_query(
            question, best_answer, "lexical", best_score, "token overlap matched"
        )

    def retrieve_many_with_trace(
        self, questions: Iterable[str]
    ) -> list[SupportRetrieval]:
        """Resolve a batch while retaining one trace per input question."""

        return [self.retrieve_with_trace(question) for question in questions]

    def _semantic_retrieve(
        self, question: str, matcher, *, min_score: float = 0.6
    ) -> tuple[str | None, float | None]:
        """Best stored answer by semantic similarity, gated by answer type.

        Language- and vocabulary-agnostic, so it recalls e.g. Korean questions
        that the ASCII token path drops. Answer-type compatibility is still
        enforced so a city-valued fact never answers a country question.
        """

        expected = _infer_question_answer_type(question)
        sims = matcher.similarity(question, [item[0] for item in self._items])
        best_answer, best = None, min_score
        for (_, answer, _tokens, candidate_type), sim in zip(self._items, sims):
            if not _answer_types_match(expected, candidate_type):
                continue
            if sim >= best:
                best, best_answer = sim, answer
        return best_answer, best if best_answer is not None else None

    @classmethod
    def from_mquake_cases(
        cls, cases: Iterable[dict[str, object]]
    ) -> "SupportKnowledgeStore":
        store = cls()
        for case in cases:
            for item in case.get("new_single_hops", []):
                if not isinstance(item, dict):
                    continue
                question = str(item.get("question") or item.get("prompt") or "")
                answer = str(item.get("answer") or "")
                store.add(question, answer)
        return store


class SupportHopPlanner:
    """Planner backed by already decomposed single-hop questions.

    This is useful for dataset evaluation and executor tests. In production, replace it
    with JsonPlanner backed by an LLM that emits the same DecompositionPlan schema.
    """

    def __init__(self, plans: dict[str, DecompositionPlan]) -> None:
        self.plans = plans

    def plan(self, question: str) -> DecompositionPlan | None:
        return self.plans.get(_normalize_question(question))

    @classmethod
    def from_mquake_cases(
        cls, cases: Iterable[dict[str, object]]
    ) -> "SupportHopPlanner":
        plans: dict[str, DecompositionPlan] = {}
        for case in cases:
            hops = [
                item
                for item in case.get("new_single_hops", [])
                if isinstance(item, dict)
                and (item.get("question") or item.get("prompt"))
            ]
            if not hops:
                continue
            steps = tuple(
                DecompositionStep(
                    id=f"s{index + 1}",
                    query=str(item.get("question") or item.get("prompt")),
                )
                for index, item in enumerate(hops)
            )
            for question in case.get("questions", []):
                if not question:
                    continue
                plan = DecompositionPlan(
                    question=str(question),
                    steps=steps,
                    final_answer_from=steps[-1].id,
                    planner="support_hop_oracle",
                )
                plans[_normalize_question(str(question))] = plan
        return cls(plans)


class MemoryFirstPlanExecutor:
    def __init__(
        self,
        memory_store: MemoryEditStore,
        *,
        support_store: SupportKnowledgeStore | None = None,
        base_model: Callable[[str], str] | None = None,
        min_memory_score: float = 0.45,
    ) -> None:
        self.memory_store = memory_store
        self.memory_retriever = HybridMemoryRetriever(memory_store)
        self.support_store = support_store or SupportKnowledgeStore()
        self.base_model = base_model
        self.min_memory_score = min_memory_score

    def answer(
        self, question: str, planner: Planner, base_answer: str = ""
    ) -> DecompositionAnswer:
        plan = planner.plan(question)
        if not plan:
            return DecompositionAnswer(
                prompt=question,
                answer=base_answer,
                mode="base",
                matched=False,
                memory_used=False,
                plan=None,
                steps=[],
                reason="No decomposition plan was produced.",
            )

        step_results: list[StepResult] = []
        answers_by_id: dict[str, str] = {}
        memory_used = False
        for step in plan.steps:
            rendered_query = self._render_query(step.query, answers_by_id)
            result = self._execute_step(step, rendered_query)
            if not result.answer:
                return DecompositionAnswer(
                    prompt=question,
                    answer=base_answer,
                    mode="decomposition_failed",
                    matched=memory_used,
                    memory_used=memory_used,
                    plan=plan.to_dict(),
                    steps=[item.to_dict() for item in step_results],
                    reason=f"Step {step.id} could not be answered: {rendered_query}",
                )
            step_results.append(result)
            answers_by_id[step.id] = result.answer
            memory_used = memory_used or result.source == "memory_store"
            if step.id == plan.final_answer_from:
                break

            step_type = _infer_question_answer_type(rendered_query)
            if (
                plan.answer_type
                and step_type is not None
                and _answer_types_match(plan.answer_type, step_type)
            ):
                plan = DecompositionPlan(
                    question=plan.question,
                    steps=plan.steps,
                    final_answer_from=step.id,
                    answer_type=plan.answer_type,
                    planner=f"{plan.planner}+pruned",
                )
                break

        final_answer = answers_by_id.get(plan.final_answer_from, "")
        if not final_answer:
            return DecompositionAnswer(
                prompt=question,
                answer=base_answer,
                mode="decomposition_failed",
                matched=memory_used,
                memory_used=memory_used,
                plan=plan.to_dict(),
                steps=[item.to_dict() for item in step_results],
                reason=f"Final answer step was not found: {plan.final_answer_from}",
            )

        mode = "planned_memory_supported" if memory_used else "planned_without_memory"
        return DecompositionAnswer(
            prompt=question,
            answer=final_answer,
            mode=mode,
            matched=memory_used,
            memory_used=memory_used,
            plan=plan.to_dict(),
            steps=[item.to_dict() for item in step_results],
        )

    @staticmethod
    def _render_query(query: str, answers_by_id: dict[str, str]) -> str:
        def replace(match: re.Match[str]) -> str:
            return answers_by_id.get(match.group(1), match.group(0))

        return PLACEHOLDER_RE.sub(replace, query)

    def _execute_step(self, step: DecompositionStep, rendered_query: str) -> StepResult:
        for source in step.source_priority:
            if source == "memory_store":
                trigger = self.memory_store.evaluate_trigger(rendered_query)
                if trigger.edit:
                    candidate = HybridMemoryRetriever._candidate_from_edit(
                        trigger.edit,
                        score=trigger.confidence,
                        reason=trigger.reason,
                        can_answer_directly=True,
                    )
                    if self._candidate_answer_type_matches(rendered_query, candidate):
                        return StepResult(
                            id=step.id,
                            query=step.query,
                            rendered_query=rendered_query,
                            answer=trigger.edit.target_output,
                            source="memory_store",
                            matched_memory_id=trigger.edit.id,
                            confidence=trigger.confidence,
                            reason=trigger.reason,
                        )
                candidate = self._retrieve_memory_candidate(rendered_query)
                if candidate:
                    return StepResult(
                        id=step.id,
                        query=step.query,
                        rendered_query=rendered_query,
                        answer=candidate.target_output,
                        source="memory_store",
                        matched_memory_id=candidate.edit_id,
                        confidence=candidate.score,
                        reason=candidate.reason,
                    )
            elif source == "support_store":
                answer = self.support_store.retrieve(rendered_query)
                if answer:
                    return StepResult(
                        id=step.id,
                        query=step.query,
                        rendered_query=rendered_query,
                        answer=answer,
                        source="support_store",
                    )
            elif source == "base_model" and self.base_model:
                answer = self.base_model(rendered_query)
                if answer:
                    return StepResult(
                        id=step.id,
                        query=step.query,
                        rendered_query=rendered_query,
                        answer=answer,
                        source="base_model",
                    )
        return StepResult(
            id=step.id,
            query=step.query,
            rendered_query=rendered_query,
            answer="",
            source="none",
            reason="No source returned an answer.",
        )

    def _retrieve_memory_candidate(self, rendered_query: str) -> MemoryCandidate | None:
        for candidate in self.memory_retriever.search(rendered_query, limit=3):
            if candidate.score < self.min_memory_score:
                continue
            if candidate.subject and _normalize_question(
                candidate.subject
            ) not in _normalize_question(rendered_query):
                continue
            if not self._candidate_answer_type_matches(rendered_query, candidate):
                continue
            return candidate
        return None

    @staticmethod
    def _candidate_answer_type_matches(query: str, candidate: MemoryCandidate) -> bool:
        expected = _infer_question_answer_type(query)
        prompt_answer_type = _infer_question_answer_type(candidate.prompt)
        candidate_answer_type = prompt_answer_type or candidate.answer_type
        if candidate_answer_type == "text":
            candidate_answer_type = None
        return _answer_types_match(expected, candidate_answer_type)


class DynamicEvidenceExecutor(MemoryFirstPlanExecutor):
    """Executes one step at a time while feeding observed evidence back to a planner."""

    def __init__(
        self,
        memory_store: MemoryEditStore,
        *,
        support_store: SupportKnowledgeStore | None = None,
        base_model: Callable[[str], str] | None = None,
        min_memory_score: float = 0.45,
        action_stages: DynamicActionStageRegistry | None = None,
    ) -> None:
        super().__init__(
            memory_store,
            support_store=support_store,
            base_model=base_model,
            min_memory_score=min_memory_score,
        )
        self._action_stages = action_stages or DynamicActionStageRegistry.defaults()

    def answer(
        self,
        question: str,
        planner: DynamicPlanner,
        base_answer: str = "",
        *,
        max_steps: int = 4,
    ) -> DecompositionAnswer:
        state = DynamicEvidenceState(
            question=question,
            target_answer_type=_infer_question_answer_type(question),
            base_answer=base_answer,
            planner_name=planner.name,
        )
        for _ in range(max_steps):
            context = self._build_context(
                state.question,
                state.target_answer_type,
                state.step_results,
            )
            action = planner.next_action(context)
            state.record_action(action)
            state.record_dependencies(self._action_memory_dependencies(action, context))
            completed = self._action_stages.for_action(action).execute(
                self, state, action, context
            )
            if completed is not None:
                return completed
        return self._failure_from_state(
            state, f"Dynamic planner reached max_steps={max_steps}."
        )

    def _handle_answer_action(
        self,
        state: DynamicEvidenceState,
        action: DynamicEvidenceAction,
        context: dict[str, object],
    ) -> DecompositionAnswer:
        final_answer = self._resolve_memory_answer(action, context) or action.answer
        final_step_id = action.answer_from
        if final_step_id:
            final_answer = state.answers_by_id.get(final_step_id, final_answer)
        if not final_answer:
            return self._failure_from_state(
                state,
                "Planner chose answer but no answer text or answer_from value was available.",
            )
        return self._success_from_state(
            state,
            final_answer,
            final_step_id or "direct_answer",
            action.reason,
        )

    def _handle_ask_action(
        self,
        state: DynamicEvidenceState,
        action: DynamicEvidenceAction,
        context: dict[str, object],
    ) -> DecompositionAnswer | None:
        if not action.query:
            return self._failure_from_state(
                state,
                action.reason or "Planner did not produce a next question.",
            )
        step = DecompositionStep(id=state.next_step_id(), query=action.query)
        rendered_query = self._render_query(step.query, state.answers_by_id)
        result = self._execute_step(step, rendered_query)
        if not result.answer:
            recovery = self._recover_with_memory_candidate(context, state.step_results)
            if not recovery:
                return self._failure_from_state(
                    state,
                    f"Step {step.id} could not be answered: {rendered_query}",
                )
            recovery_result, dependency = recovery
            state.record_step(recovery_result)
            if dependency:
                state.record_dependencies([dependency])
            state.actions.append(
                {
                    "action": "observe_memory",
                    "query": recovery_result.query,
                    "answer_from": f"memory:{recovery_result.matched_memory_id}",
                    "answer": recovery_result.answer,
                    "answer_type": (
                        dependency.get("answer_type") if dependency else None
                    ),
                    "reason": "The planner's direct question was unsupported, so the executor injected the strongest relevant memory candidate as evidence.",
                }
            )
            return None
        state.record_step(result)
        step_answer_type = action.answer_type or _infer_question_answer_type(
            rendered_query
        )
        if (
            state.memory_used
            and state.target_answer_type
            and step_answer_type
            and _answer_types_match(state.target_answer_type, step_answer_type)
        ):
            return self._success_from_state(
                state,
                result.answer,
                result.id,
                f"Step {result.id} matched target answer type {state.target_answer_type}.",
            )
        return None

    def _success_from_state(
        self,
        state: DynamicEvidenceState,
        answer: str,
        final_answer_from: str,
        reason: str | None,
    ) -> DecompositionAnswer:
        return DecompositionAnswer(
            prompt=state.question,
            answer=answer,
            mode=(
                "dynamic_memory_supported"
                if state.memory_used
                else "dynamic_without_memory"
            ),
            matched=state.memory_used,
            memory_used=state.memory_used,
            plan=self._dynamic_plan_dict(
                state.question,
                state.target_answer_type,
                state.planner_name,
                state.step_results,
                final_answer_from,
                state.actions,
                state.memory_dependencies,
            ),
            steps=[item.to_dict() for item in state.step_results],
            reason=reason,
        )

    def _failure_from_state(
        self, state: DynamicEvidenceState, reason: str
    ) -> DecompositionAnswer:
        return DecompositionAnswer(
            prompt=state.question,
            answer=state.base_answer,
            mode="dynamic_failed",
            matched=state.memory_used,
            memory_used=state.memory_used,
            plan=self._dynamic_plan_dict(
                state.question,
                state.target_answer_type,
                state.planner_name,
                state.step_results,
                state.step_results[-1].id if state.step_results else "",
                state.actions,
                state.memory_dependencies,
            ),
            steps=[item.to_dict() for item in state.step_results],
            reason=reason,
        )

    def _build_context(
        self,
        question: str,
        target_answer_type: str | None,
        step_results: list[StepResult],
    ) -> dict[str, object]:
        evidence = [item.to_dict() for item in step_results]
        search_text = " ".join(
            [
                question,
                *(item.answer for item in step_results),
                *(item.rendered_query for item in step_results),
            ]
        )
        candidates = self.memory_retriever.search(search_text, limit=8)
        return {
            "question": question,
            "target_answer_type": target_answer_type,
            "evidence": evidence,
            "memory_candidates": [item.to_prompt_dict() for item in candidates],
            "rules": [
                "Decide using the current evidence and memory candidates.",
                "Ask only one next single-hop question when more evidence is needed.",
                "Answer only when evidence satisfies the requested slot/relation, not merely a broad type.",
                "If an evidence step already answers the user question, return action=answer with answer_from set to that step id.",
                "If a memory candidate value is the needed intermediate entity, use that value in the next single-hop question.",
                "If a memory candidate directly answers the requested slot, return action=answer with answer_from='memory:<id>'.",
                "Do not skip a relevant memory candidate and ask a broad direct question. First use the memory candidate as evidence, then ask the next needed single-hop question.",
                "If a memory candidate maps an object/product/person to an intermediate entity, use that entity in the next question instead of asking for the final answer directly.",
            ],
        }

    def _recover_with_memory_candidate(
        self,
        context: dict[str, object],
        step_results: list[StepResult],
    ) -> tuple[StepResult, dict[str, object]] | None:
        candidates = context.get("memory_candidates", [])
        if not isinstance(candidates, list):
            return None
        used_ids = {
            item.matched_memory_id for item in step_results if item.matched_memory_id
        }
        evidence_text = str(context.get("question") or "")
        for item in context.get("evidence", []):
            if isinstance(item, dict):
                evidence_text += (
                    " "
                    + str(item.get("answer") or "")
                    + " "
                    + str(item.get("rendered_query") or "")
                )
        evidence_key = _normalize_question(evidence_text)
        for item in candidates:
            if not isinstance(item, dict):
                continue
            candidate_id = str(item.get("id") or "")
            question = str(item.get("question") or "")
            answer = str(item.get("answer") or "")
            if (
                not candidate_id
                or not question
                or not answer
                or candidate_id in used_ids
            ):
                continue
            try:
                score = float(item.get("score") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            if score < self.min_memory_score:
                continue
            subject = str(item.get("subject") or "")
            if subject and _normalize_question(subject) not in evidence_key:
                continue
            dependency = self._dependency_from_memory_candidate(item)
            return (
                StepResult(
                    id=f"s{len(step_results) + 1}",
                    query=question,
                    rendered_query=question,
                    answer=answer,
                    source="memory_store",
                    matched_memory_id=candidate_id,
                    confidence=score,
                    reason="dynamic_memory_recovery",
                ),
                dependency,
            )
        return None

    @staticmethod
    def _action_memory_dependencies(
        action: DynamicEvidenceAction,
        context: dict[str, object],
    ) -> list[dict[str, object]]:
        candidates = context.get("memory_candidates", [])
        if not isinstance(candidates, list):
            return []
        action_text = _normalize_question(
            " ".join(
                [action.query, action.answer, action.answer_from, action.reason or ""]
            )
        )
        dependencies: list[dict[str, object]] = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            candidate_id = str(item.get("id") or "")
            target_output = str(item.get("answer") or "")
            if not candidate_id or not target_output:
                continue
            target_key = _normalize_question(target_output)
            answer_from_key = action.answer_from.strip()
            if (
                (target_key and target_key in action_text)
                or answer_from_key == candidate_id
                or answer_from_key == f"memory:{candidate_id}"
            ):
                dependencies.append(
                    DynamicEvidenceExecutor._dependency_from_memory_candidate(item)
                )
        return dependencies

    @staticmethod
    def _dependency_from_memory_candidate(item: dict[str, object]) -> dict[str, object]:
        return {
            "id": item.get("id"),
            "question": item.get("question"),
            "answer": item.get("answer"),
            "subject": item.get("subject"),
            "relation": item.get("relation"),
            "answer_type": item.get("answer_type"),
            "score": item.get("score"),
        }

    @staticmethod
    def _resolve_memory_answer(
        action: DynamicEvidenceAction, context: dict[str, object]
    ) -> str:
        answer_from = action.answer_from.strip()
        if not answer_from:
            return ""
        memory_id = answer_from.removeprefix("memory:")
        candidates = context.get("memory_candidates", [])
        if not isinstance(candidates, list):
            return ""
        for item in candidates:
            if not isinstance(item, dict):
                continue
            if str(item.get("id") or "") == memory_id:
                return str(item.get("answer") or "")
        return ""

    @staticmethod
    def _dynamic_plan_dict(
        question: str,
        answer_type: str | None,
        planner_name: str,
        step_results: list[StepResult],
        final_answer_from: str,
        actions: list[dict[str, object]],
        memory_dependencies: list[dict[str, object]],
    ) -> dict[str, object]:
        return {
            "question": question,
            "answer_type": answer_type,
            "planner": planner_name,
            "dynamic": True,
            "steps": [
                DecompositionStep(id=item.id, query=item.query).to_dict()
                for item in step_results
            ],
            "final_answer_from": final_answer_from,
            "actions": actions,
            "memory_dependencies": memory_dependencies,
        }


def _extract_json_object(content: str) -> dict[str, object]:
    """Best-effort parse of an LLM reply into a plan dict.

    Robust to small models that wrap JSON in prose/fences, or emit a bare array
    of steps instead of the object. A bare list is treated as ``{"steps": [...]}``;
    an unparseable reply yields ``{}`` (caller then produces no plan / falls back).
    """

    content = (content or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?", "", content).strip()
        content = re.sub(r"```$", "", content).strip()
    data: object = None
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start, end = content.find(open_ch), content.rfind(close_ch)
            if start >= 0 and end > start:
                try:
                    data = json.loads(content[start : end + 1])
                    break
                except json.JSONDecodeError:
                    continue
    if isinstance(data, list):
        return {"steps": data}
    if isinstance(data, dict):
        return data
    return {}


def _dynamic_planner_system_prompt() -> str:
    return (
        "You are a dynamic evidence-aware planner. Return only valid JSON. "
        "Do not use prior knowledge to answer. Use only the provided evidence and memory candidates to decide the next action. "
        "At each turn choose exactly one action: ask, answer, or give_up. "
        "Ask one single-hop question when more evidence is needed. "
        "Answer only when the evidence satisfies the exact requested slot/relation, not merely a broad answer type. "
        "If an existing evidence step already answers the user question, answer using answer_from."
    )


def _dynamic_planner_user_prompt(context: dict[str, object]) -> str:
    payload = {
        **context,
        "required_output_json": {
            "action": "ask|answer|give_up",
            "query": "required only for ask",
            "answer_from": "step id when answering from evidence",
            "answer": "literal answer only if answer_from is not available",
            "answer_type": "person|city|country|date|organization|language|sport|text|null",
            "reason": "short reason",
        },
        "examples": [
            {
                "bad": "If evidence says notable_work -> Magnum P.I. and the question asks language, do not answer Magnum P.I.; ask for the language of Magnum P.I.",
            },
            {
                "good": "If evidence says Sweden head of government -> Gro Harlem Brundtland and the question asks who, answer from that evidence step.",
            },
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def _planner_system_prompt() -> str:
    return (
        "You are a decomposition planner. Return only valid JSON. "
        "Do not answer the user question. Break it into the ordered single-hop questions "
        "needed to answer it, so that the final step asks exactly what the original question asks. "
        "Use memory candidates when relevant, especially for updated facts. "
        "The executor will answer each step using Memory Store first, then external/support knowledge. "
        "Each step must have id and query. Later steps reference earlier answers with placeholders like {{s1.answer}}."
    )


def _planner_user_prompt(question: str, candidates: list[MemoryCandidate]) -> str:
    return json.dumps(
        {
            "question": question,
            "memory_candidates": [item.to_prompt_dict() for item in candidates],
            "required_output_json": {
                "answer_type": "person|city|country|date|organization|text|null",
                "steps": [{"id": "s1", "query": "single-hop question"}],
                "final_answer_from": "step id",
            },
            "rules": [
                "A memory candidate usually answers only one hop of the question (for example a citizenship, a creator, or a location); treat it as an intermediate step, not the final answer.",
                "Keep adding steps until the last step asks exactly what the original question asks, then set final_answer_from to that last step.",
                "Return a single step only when that one fact is itself the complete answer to the original question.",
                "Reference an earlier answer in a later step with its placeholder, such as {{s1.answer}}.",
                "If no memory candidate is relevant, return an empty steps list.",
            ],
        },
        ensure_ascii=False,
    )
