"""Pluggable semantic matching for BRAINWASH retrieval.

The v1 retrieval path decided "does this question match this memory?" and "what
answer type does this question expect?" with hand-written English token
dictionaries (``TOKEN_ALIASES``/``SUPPORT_STOPWORDS`` in
``brainwash.decomposition`` and ``_query_signals`` in
``brainwash.algorithms.memory_edit``). That approach only generalizes to the
relations someone happened to enumerate, and it discards non-ASCII text such as
Korean questions because the tokenizer is ``[A-Za-z0-9]+``.

This module adds a pluggable ``SemanticMatcher`` with two responsibilities:

* ``answer_type(question)`` -> the expected answer category (``"person"``,
  ``"city"`` ...), replacing the hardcoded rule chains.
* ``similarity(query, candidates)`` -> a relevance score per candidate,
  replacing raw token-overlap (Jaccard).

Three backends are provided:

* :class:`LexicalMatcher` - zero dependencies, always available. It intentionally
  returns ``None``/``0.0`` conservatively so callers fall back to their existing
  built-in logic. This keeps default behavior (and the test suite) unchanged.
* :class:`EmbeddingMatcher` - a local multilingual sentence-embedding model
  (``sentence-transformers``). Language- and theme-agnostic, runs on CPU, no API.
* :class:`LlmMatcher` - delegates to a text-completion callable (the existing
  ``api.oauth_cli_client`` / ``api.llm_client`` ``complete`` functions, or any
  injected ``complete_func``). This is the right fit for a CLI/OAuth setup that
  exposes text generation but no embedding endpoint.

Selection is opt-in via :func:`get_matcher` / the ``BRAINWASH_MATCHER`` env var.
When no matcher is active, callers keep their original lexical behavior, so
nothing here changes results unless a backend is explicitly enabled.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Callable, Protocol, Sequence, runtime_checkable

# The label vocabulary the rest of the pipeline understands. Backends should map
# their judgment onto one of these, or ``None`` when unsure.
ANSWER_TYPES = (
    "person",
    "organization",
    "city",
    "country",
    "continent",
    "language",
    "sport",
    "date",
    "number",
    "other",
)

_WORD_RE = re.compile(r"\w+", re.UNICODE)


@runtime_checkable
class SemanticMatcher(Protocol):
    """Strategy for semantic answer-typing and relevance scoring."""

    def answer_type(self, question: str) -> str | None:
        """Return the expected answer category, or ``None`` if undecided."""

    def similarity(self, query: str, candidates: Sequence[str]) -> list[float]:
        """Return a relevance score in ``[0, 1]`` for each candidate."""


def _unicode_tokens(value: str) -> set[str]:
    """Whitespace/word tokens that, unlike ``[A-Za-z0-9]+``, keep Korean etc."""

    return {tok.casefold() for tok in _WORD_RE.findall(value) if len(tok) > 1}


class LexicalMatcher:
    """Dependency-free fallback.

    ``answer_type`` returns ``None`` (defer to the caller's built-in rules) and
    ``similarity`` is a Unicode-aware Jaccard so at least Korean/mixed scripts
    are not silently dropped to zero the way the ASCII tokenizer did.
    """

    name = "lexical"

    def answer_type(self, question: str) -> str | None:
        return None

    def similarity(self, query: str, candidates: Sequence[str]) -> list[float]:
        query_tokens = _unicode_tokens(query)
        scores: list[float] = []
        for candidate in candidates:
            cand_tokens = _unicode_tokens(candidate)
            if not query_tokens or not cand_tokens:
                scores.append(0.0)
                continue
            inter = len(query_tokens & cand_tokens)
            union = len(query_tokens | cand_tokens)
            scores.append(inter / union if union else 0.0)
        return scores


class EmbeddingMatcher:
    """Local multilingual sentence embeddings (mean-pooled transformer).

    The model is loaded lazily on first use so importing this module never pulls
    in the optional dependency. ``similarity`` is plain cosine and is the reliable
    signal. ``answer_type`` returns ``None``: zero-shot typing against short label
    prototypes proved unreliable (entities in the question dominate the vector,
    e.g. "head of state of the United Kingdom" scores closest to "country"), so we
    do no answer-type gating rather than gate on a bad guess.
    """

    name = "embedding"

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.environ.get(
            "BRAINWASH_EMBED_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._vec_cache: dict[str, list[float]] = {}

    def _ensure_model(self):
        # Uses transformers+torch directly (mean pooling) rather than the
        # sentence-transformers wrapper, whose import chain segfaults on some
        # transformers versions. The underlying model files are identical.
        if self._model is None:
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - depends on env
                raise RuntimeError(
                    "EmbeddingMatcher needs transformers+torch: "
                    'pip install -e ".[semantic]"'
                ) from exc
            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model.eval()
        return self._model

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        self._ensure_model()
        torch = self._torch
        batch = self._tokenizer(
            list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        with torch.no_grad():
            output = self._model(**batch)
        mask = batch["attention_mask"].unsqueeze(-1).float()
        summed = (output.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        mean = summed / counts  # mean pooling over non-padding tokens
        mean = mean / mean.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
        return [list(map(float, row)) for row in mean.tolist()]

    def _embed_cached(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed, reusing cached vectors. Memory prompts are embedded once and
        reused across queries — per-query cost drops to (misses) forward passes,
        typically just the new query itself."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._vec_cache]
        if missing:
            for text, vec in zip(missing, self._embed(missing)):
                self._vec_cache[text] = vec
        return [self._vec_cache[t] for t in texts]

    def answer_type(self, question: str) -> str | None:
        # Sentence embeddings are strong at similarity but weak at zero-shot
        # classification here; return None (no gating) rather than a bad guess.
        return None

    def similarity(self, query: str, candidates: Sequence[str]) -> list[float]:
        if not candidates:
            return []
        vectors = self._embed_cached([query, *candidates])
        q_vec = vectors[0]
        return [max(0.0, _cosine(q_vec, cand)) for cand in vectors[1:]]


class LlmMatcher:
    """Semantic matching via a text-completion model.

    ``complete_func(prompt, system=...) -> str`` is the seam. Pass the existing
    ``api.oauth_cli_client.complete`` (partially applied with a provider) or any
    stub. Results are cached in-process so repeated questions cost nothing, and
    ``similarity`` scores every candidate in a single call to bound API usage.
    """

    name = "llm"

    def __init__(self, complete_func: Callable[..., str]) -> None:
        self._complete = complete_func
        self._type_cache: dict[str, str | None] = {}
        self._sim_cache: dict[tuple[str, tuple[str, ...]], list[float]] = {}

    def answer_type(self, question: str) -> str | None:
        key = question.strip()
        if key in self._type_cache:
            return self._type_cache[key]
        system = (
            "You classify what kind of answer a question expects. "
            "Reply with exactly one lowercase label from this list and nothing else: "
            + ", ".join(ANSWER_TYPES)
            + ". Judge by meaning, not surface words (e.g. a team name that "
            'contains "City" does not make the answer a city).'
        )
        try:
            raw = self._complete(f"Question: {question}\nLabel:", system=system)
        except Exception:  # pragma: no cover - network/CLI failure -> defer
            self._type_cache[key] = None
            return None
        label = _first_label(raw)
        result = label if label in ANSWER_TYPES and label != "other" else None
        self._type_cache[key] = result
        return result

    def similarity(self, query: str, candidates: Sequence[str]) -> list[float]:
        cands = tuple(candidates)
        if not cands:
            return []
        key = (query.strip(), cands)
        if key in self._sim_cache:
            return self._sim_cache[key]
        listing = "\n".join(f"{i}. {c}" for i, c in enumerate(cands))
        system = (
            "You score how well each candidate question/fact answers the same "
            "thing the target question asks. Meaning matters, not wording or "
            "language. Return ONLY a JSON array of floats in [0,1], one per "
            "candidate, in order."
        )
        prompt = f"Target question: {query}\nCandidates:\n{listing}\nScores:"
        try:
            raw = self._complete(prompt, system=system)
            scores = _parse_score_array(raw, len(cands))
        except Exception:  # pragma: no cover - network/CLI failure -> defer
            scores = [0.0] * len(cands)
        self._sim_cache[key] = scores
        return scores


# --- selection -------------------------------------------------------------

_ACTIVE: SemanticMatcher | None = None


def set_matcher(matcher: SemanticMatcher | None) -> None:
    """Install (or clear, with ``None``) the process-wide active matcher."""

    global _ACTIVE
    _ACTIVE = matcher


def get_matcher() -> SemanticMatcher | None:
    """Return the active matcher.

    Resolution order:

    1. A matcher installed via :func:`set_matcher`.
    2. ``BRAINWASH_MATCHER`` env var: ``lexical`` | ``embedding`` | ``llm`` |
       ``off``/unset.
    3. ``None`` (callers keep their built-in lexical behavior).
    """

    if _ACTIVE is not None:
        return _ACTIVE
    choice = os.environ.get("BRAINWASH_MATCHER", "").strip().lower()
    if choice in {"off", "none"}:
        return None
    if choice == "lexical":
        return LexicalMatcher()
    if choice == "embedding":
        return _env_matcher("embedding", EmbeddingMatcher)
    if choice == "llm":
        return _env_matcher("llm", _make_llm_matcher)
    # "auto": prefer the local embedding model when it can be imported, so a
    # deployment can enable semantic matching with one env var. Unset/other ->
    # None: callers do no answer-type gating rather than falling back to any
    # hardcoded dictionary. (Not auto-on by default so the test suite and offline
    # runs stay deterministic and never import a heavy optional dependency.)
    if choice == "auto" and _embedding_available():
        return _env_matcher("embedding", EmbeddingMatcher)
    return None


# Env-selected matchers are cached so the (expensive) embedding model loads once
# per process instead of on every get_matcher() call.
_ENV_CACHE: dict[str, SemanticMatcher | None] = {}


def _env_matcher(key: str, factory) -> SemanticMatcher | None:
    if key not in _ENV_CACHE:
        _ENV_CACHE[key] = factory()
    return _ENV_CACHE[key]


def _embedding_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("transformers") is not None


def _make_llm_matcher() -> "LlmMatcher | None":
    provider = os.environ.get("BRAINWASH_LLM_PROVIDER", "claude")
    complete_func = _default_complete_func(provider)
    if complete_func is None:
        return None
    return LlmMatcher(complete_func)


def _default_complete_func(provider: str) -> Callable[..., str] | None:
    """Bind the project's OAuth-CLI completion client to ``complete_func``."""

    try:  # pragma: no cover - depends on api package being importable
        from api.oauth_cli_client import complete
    except Exception:
        try:
            from api.llm_client import complete  # type: ignore
        except Exception:
            return None

    def _complete(prompt: str, *, system: str = "") -> str:
        return complete(provider, prompt, system=system)

    return _complete


# --- helpers ---------------------------------------------------------------


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _first_label(raw: str) -> str:
    """First known answer-type label anywhere in the reply.

    The CLI backends wrap the label in prose ("The answer type is a person."),
    so match the earliest occurrence of a real label rather than the first word.
    """

    text = (raw or "").lower()
    best_label, best_pos = "", len(text) + 1
    for label in ANSWER_TYPES:
        match = re.search(rf"\b{re.escape(label)}\b", text)
        if match and match.start() < best_pos:
            best_label, best_pos = label, match.start()
    return best_label


def _clamp01(values: Sequence[float], expected: int) -> list[float]:
    out = [min(1.0, max(0.0, float(v))) for v in list(values)[:expected]]
    out.extend([0.0] * (expected - len(out)))
    return out


def _parse_score_array(raw: str, expected: int) -> list[float]:
    """Parse per-candidate scores from a possibly prose-wrapped reply.

    Handles three shapes the CLI/API backends produce, in priority order:
    a JSON array ``[0.9, 0.1]``; a numbered list ``0. 0.9`` / ``1) 0.1`` (where
    the leading integer is a candidate index, NOT a score); or, as a last resort,
    any floats in order.
    """

    text = raw or ""
    match = re.search(r"\[[^\[\]]*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            values = [float(v) for v in parsed]
            if values:
                return _clamp01(values, expected)
        except (ValueError, TypeError):
            pass

    # "0. 0.87" / "1) 0.2" -> index: score  (skip the index, keep the score)
    pairs = re.findall(r"(?m)^\s*(\d+)\s*[.):]\s*(-?\d*\.?\d+)", text)
    if pairs:
        by_index = {int(idx): min(1.0, max(0.0, float(val))) for idx, val in pairs}
        return [by_index.get(i, 0.0) for i in range(expected)]

    return _clamp01([float(v) for v in re.findall(r"-?\d*\.?\d+", text)], expected)
