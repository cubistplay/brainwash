from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence, runtime_checkable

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
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_WORD_RE = re.compile(r"\w+", re.UNICODE)


@runtime_checkable
class SemanticMatcher(Protocol):

    def answer_type(self, question: str) -> str | None:
        pass

    def similarity(self, query: str, candidates: Sequence[str]) -> list[float]:
        pass


def _unicode_tokens(value: str) -> set[str]:

    return {tok.casefold() for tok in _WORD_RE.findall(value) if len(tok) > 1}


class LexicalMatcher:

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

    name = "embedding"

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.environ.get(
            "BRAINWASH_EMBED_MODEL", DEFAULT_EMBEDDING_MODEL
        )
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._vec_cache: dict[str, list[float]] = {}

    def _ensure_model(self):

        if self._model is None:
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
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
            list(texts),
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = self._model(**batch)
        mask = batch["attention_mask"].unsqueeze(-1).float()
        summed = (output.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        mean = summed / counts
        mean = mean / mean.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
        return [list(map(float, row)) for row in mean.tolist()]

    def _embed_cached(self, texts: Sequence[str]) -> list[list[float]]:

        missing = [t for t in dict.fromkeys(texts) if t not in self._vec_cache]
        if missing:
            for text, vec in zip(missing, self._embed(missing)):
                self._vec_cache[text] = vec
        return [self._vec_cache[t] for t in texts]

    def answer_type(self, question: str) -> str | None:

        return None

    def similarity(self, query: str, candidates: Sequence[str]) -> list[float]:
        if not candidates:
            return []
        vectors = self._embed_cached([query, *candidates])
        q_vec = vectors[0]
        return [max(0.0, _cosine(q_vec, cand)) for cand in vectors[1:]]


class LlmMatcher:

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
        except Exception:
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
        except Exception:
            scores = [0.0] * len(cands)
        self._sim_cache[key] = scores
        return scores


_ACTIVE: SemanticMatcher | None = None


@dataclass(frozen=True)
class MatcherSettings:

    choice: str
    embedding_model: str
    llm_provider: str

    @classmethod
    def from_environment(cls) -> "MatcherSettings":
        return cls(
            choice=os.environ.get("BRAINWASH_MATCHER", "").strip().lower(),
            embedding_model=os.environ.get(
                "BRAINWASH_EMBED_MODEL", DEFAULT_EMBEDDING_MODEL
            ),
            llm_provider=os.environ.get("BRAINWASH_LLM_PROVIDER", "claude"),
        )

    def resolve(self) -> SemanticMatcher | None:

        if self.choice in {"", "off", "none"}:
            return None
        if self.choice == "lexical":
            return _env_matcher(("lexical", ""), LexicalMatcher)
        if self.choice == "embedding":
            return _env_matcher(
                ("embedding", self.embedding_model),
                lambda: EmbeddingMatcher(self.embedding_model),
            )
        if self.choice == "llm":
            return _env_matcher(
                ("llm", self.llm_provider),
                lambda: _make_llm_matcher(self.llm_provider),
            )
        if self.choice == "auto" and _embedding_available():
            return _env_matcher(
                ("embedding", self.embedding_model),
                lambda: EmbeddingMatcher(self.embedding_model),
            )
        return None


def set_matcher(matcher: SemanticMatcher | None) -> None:

    global _ACTIVE
    _ACTIVE = matcher


def get_matcher() -> SemanticMatcher | None:

    if _ACTIVE is not None:
        return _ACTIVE
    return MatcherSettings.from_environment().resolve()


_ENV_CACHE: dict[tuple[str, str], SemanticMatcher | None] = {}


def _env_matcher(key: tuple[str, str], factory) -> SemanticMatcher | None:
    if key not in _ENV_CACHE:
        _ENV_CACHE[key] = factory()
    return _ENV_CACHE[key]


def _embedding_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("transformers") is not None


def _make_llm_matcher(provider: str) -> "LlmMatcher | None":
    complete_func = _default_complete_func(provider)
    if complete_func is None:
        return None
    return LlmMatcher(complete_func)


def _default_complete_func(provider: str) -> Callable[..., str] | None:

    try:
        from api.oauth_cli_client import complete
    except Exception:
        try:
            from api.llm_client import complete
        except Exception:
            return None

    def _complete(prompt: str, *, system: str = "") -> str:
        return complete(provider, prompt, system=system)

    return _complete


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _first_label(raw: str) -> str:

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

    pairs = re.findall(r"(?m)^\s*(\d+)\s*[.):]\s*(-?\d*\.?\d+)", text)
    if pairs:
        by_index = {int(idx): min(1.0, max(0.0, float(val))) for idx, val in pairs}
        return [by_index.get(i, 0.0) for i in range(expected)]

    return _clamp01([float(v) for v in re.findall(r"-?\d*\.?\d+", text)], expected)
