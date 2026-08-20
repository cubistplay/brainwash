"""Deterministic, offline semantic-matcher double for tests.

Production code no longer ships hardcoded relation/answer-type dictionaries; that
knowledge is the matcher's job (a real multilingual embedding or LLM backend).
The unit tests must stay deterministic and network-free, so this ``KeywordMatcher``
stands in for a *competent* semantic model: it maps questions to answer types and
scores similarity using a compact synonym table. The hardcoding lives here, in the
test double that simulates the model - not in the shipped pipeline.

Enable it in a test module with::

    from tests.matcher_stub import use_keyword_matcher
    setUpModule, tearDownModule = use_keyword_matcher()
"""

from __future__ import annotations

import re

from brainwash.semantic import set_matcher

TOKEN_RE = re.compile(r"\w+", re.UNICODE)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "of", "to", "for", "by",
    "at", "on", "from", "with", "that", "or", "what", "which", "who", "where",
    "when", "does", "do", "did", "current", "name", "kind", "person", "position",
    "hold", "holds",
}

# Relation/word synonyms a real semantic model would recognize. Kept in the test
# double on purpose: it emulates the model's knowledge, it is not shipped.
ALIASES = {
    "birthplace": "birth", "born": "birth", "birth": "birth",
    "founded": "location", "headquarters": "location", "headquarter": "location",
    "headquartered": "location", "based": "location", "place": "location",
    "located": "location", "location": "location",
    "occupation": "occupation", "profession": "occupation", "professional": "occupation",
    "work": "occupation", "job": "occupation", "living": "occupation",
    "citizen": "citizenship", "citizenship": "citizenship", "nationality": "citizenship",
    "nation": "country", "countries": "country",
    "continent": "continent", "continents": "continent",
    "languages": "language",
    "spoken": "speak", "speak": "speak", "speaks": "speak", "written": "speak",
    "write": "speak", "writes": "speak", "signed": "speak", "sign": "speak",
    "communicate": "speak", "communicates": "speak",
    "chief": "head", "highest": "head", "office": "state",
    "created": "creator", "creator": "creator",
    "developed": "developer", "developer": "developer", "developers": "developer",
    "producer": "producer", "produced": "producer", "produces": "producer",
    "production": "producer", "manufacturer": "producer", "manufactured": "producer",
    "manufacture": "producer", "company": "producer", "made": "producer",
    "played": "associated", "plays": "associated", "play": "associated",
    "associated": "associated", "coach": "coach", "coached": "coach",
}


def _tokens(value: str) -> set[str]:
    out = set()
    for tok in TOKEN_RE.findall(value.casefold()):
        if len(tok) <= 1 or tok in STOPWORDS:
            continue
        out.add(ALIASES.get(tok, tok))
    return out


class KeywordMatcher:
    """A SemanticMatcher-compatible stand-in for a competent semantic model."""

    name = "keyword-stub"

    def answer_type(self, question: str) -> str | None:
        tokens = _tokens(question)
        lowered = question.casefold().strip()
        explicit_city_phrase = (
            lowered.startswith("what city ")
            or lowered.startswith("which city ")
            or lowered.startswith("in what city ")
            or lowered.startswith("in which city ")
        )
        asks_city = (
            explicit_city_phrase
            or lowered.startswith("where ")
            or "seat of government" in lowered
            or "birth" in tokens
        )
        asks_location_without_country = (
            "location" in tokens and "country" not in tokens and "citizenship" not in tokens
        )
        if explicit_city_phrase:
            return "city"
        if "continent" in tokens:
            return "continent"
        if asks_city or asks_location_without_country:
            return "city"
        if "language" in tokens or "speak" in tokens:
            return "language"
        if (
            "head of state" in lowered
            or "chief of state" in lowered
            or "head of government" in lowered
            or ("head of" in lowered and "government" in lowered)
            or tokens & {"creator", "coach", "president", "head"}
        ):
            return "person"
        if "country" in tokens or "citizenship" in tokens:
            return "country"
        if "sport" in tokens:
            return "sport"
        if tokens & {"producer", "developer"}:
            return "organization"
        if lowered.startswith("who "):
            return "person"
        return None

    def similarity(self, query, candidates):
        query_tokens = _tokens(query)
        scores = []
        for candidate in candidates:
            cand_tokens = _tokens(candidate)
            if not query_tokens or not cand_tokens:
                scores.append(0.0)
                continue
            inter = len(query_tokens & cand_tokens)
            union = len(query_tokens | cand_tokens)
            scores.append(inter / union if union else 0.0)
        return scores


def use_keyword_matcher():
    """Return ``(setUpModule, tearDownModule)`` that install the stub matcher."""

    def setUpModule():
        set_matcher(KeywordMatcher())

    def tearDownModule():
        set_matcher(None)

    return setUpModule, tearDownModule
