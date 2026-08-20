# BRAINWASH Pipeline

BRAINWASH is a minimal, extensible pipeline for deciding how to correct an LLM:

- Factual edits below the training threshold: `memory_store`
- Large/domain corrections: SFT implemented as a `qlora_sft` adapter
- Behavior correction: `simpo` preference tuning when chosen/rejected data exists

The first version is intentionally practical: it can route correction data, prepare runnable artifacts, build validation sets, and smoke-test memory edits without requiring a GPU.

For factual Memory Store updates, the runtime contract is verified memory patching:
context injection is tried first, then the generated answer is checked against `target_output` and `bad_output`.
If verification fails, the runtime falls back to the stored memory answer. The generated artifacts include
`runtime_contract.json` to make this explicit.
Memory retrieval is also gated by `MemoryEditStore.evaluate_trigger(prompt)`, which logs confidence, subject,
relation, answer type, query signals, and any block reason before memory is used.

## Quick Start

```powershell
python -m brainwash demo --out runs/demo
python -m brainwash route --input data/examples/corrections.jsonl
python -m brainwash prepare --input data/examples/corrections.jsonl --out runs/demo
python -m brainwash eval --run runs/demo
```

## Correction JSONL Format

Each line is one correction request:

```json
{"id":"fact-001","kind":"fact","prompt":"Where is Acme HQ?","bad_output":"Boston","target_output":"Seoul","paraphrases":["What city is Acme based in?"],"locality_prompts":["Where is Microsoft HQ?"]}
```

For behavior correction, provide preference pairs:

```json
{"id":"beh-001","kind":"behavior","prompt":"Give a terse code review.","chosen":"Two risks stand out...","rejected":"Looks fine lol."}
```

## Routing Policy

The default router is deliberately conservative:

- `1..299` factual edits -> Memory Store, retrieval, verification, conflict check, and promotion report
- `>= 300` factual/domain edits -> SFT, implemented with a QLoRA adapter
- `< 100` behavior/style/safety examples -> data preparation, not Memory Store
- `>= 100` behavior chosen/rejected pairs -> SimPO
- `>= 100` behavior examples without clean pairs -> SFT, implemented with a QLoRA adapter

ROME and MEMIT exports remain available as experimental overrides, but they are not the default v1 route.

Naming note: `qlora_sft` is the internal algorithm id for supervised fine-tuning where the training is implemented with QLoRA. SFT is the learning objective; QLoRA is the efficient adapter-training method.

Route outputs include `display_name`, `training_objective`, and `implementation` so this distinction stays explicit in manifests.

Prepared memory artifacts include:

- `memory_ledger.jsonl`: appendable source of truth for Memory Store records
- `active_memory.jsonl`: active materialized snapshot
- `memory_conflicts.json`: active key conflicts
- `memory_index.json`: exact/pattern lookup cache
- `promotion_report.json`: clusters that may be ready for training

The planned v1 database schema is documented in `docs/memory_schema.md`, with executable SQLite DDL in `brainwash/memory/schema.sql`.

## Semantic Matching (answer-typing and retrieval)

Retrieval and evaluation originally leaned on hand-written English dictionaries -
`TOKEN_ALIASES`/`SUPPORT_STOPWORDS` and keyword answer-type rules
(`decomposition`, `memory_edit`, `benchmarks`), a `CITY_TO_COUNTRY` map plus
headquarters-only regexes (`reasoning`), relation-extraction regexes (`ledger`),
and a headquarters follow-up rewriter (`conversation`). Those only generalized to
the relations someone enumerated and discarded non-ASCII text (Korean questions
tokenized to nothing). **All of that domain hardcoding has been removed.** Answer
typing and relevance now come from a pluggable matcher; multi-hop reasoning is
handled by the general `decomposition` executor (the special-case `reasoning`
module was deleted, its world knowledge now supplied as data, not a baked-in
dict). Matching is pluggable via `brainwash/semantic.py`, with three backends:

- `embedding`: a local multilingual sentence-embedding model. Language- and
  theme-agnostic, CPU-only, no API. Install with `pip install -e ".[semantic]"`.
- `llm`: delegates to the existing `api/` CLI clients (Claude/Codex OAuth login).
  Best fit when you have text generation but no embedding endpoint. It answer-
  types and reranks via prompts, caches results in-process, and scores all
  candidates in a single call to bound API usage.
- `lexical`: a dependency-free, Unicode-aware similarity fallback. It carries no
  domain knowledge - `answer_type` returns `None` - so it never guesses relations
  from a keyword list.

Select a backend with an environment variable:

```powershell
$env:BRAINWASH_MATCHER = "llm"       # "embedding" | "llm" | "lexical" | "auto" | "off"
$env:BRAINWASH_LLM_PROVIDER = "claude"   # llm backend: "claude" (default) or "codex"
$env:BRAINWASH_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

`auto` uses the local embedding model when it is installed. When no matcher is
active (the unset default), the pipeline does **no** answer-type gating rather
than falling back to a hardcoded guess - enable a backend for production use.
This keeps offline runs and the test suite deterministic and dependency-free.

Programmatically, install a matcher (including a stub in tests) with
`brainwash.semantic.set_matcher(...)`; see `tests/matcher_stub.py` for a
deterministic offline double used to test the wiring. To keep cost bounded, the
lexical/BM25 pass acts as a cheap prefilter and only the top-k candidates are
semantically reranked (never demoting an exact match). Answer-type compatibility
is still enforced when a backend is active, so a city-valued memory never answers
a country question.

## Training Scripts

`prepare` writes training scripts into the run directory when training is needed. These scripts use optional dependencies:

```powershell
pip install -e ".[train]"
```

Then inspect the generated `manifest.json` for the recommended command.

## Qwen Smoke Test

For a small factual correction, you can prepare a Qwen 1B-class smoke test:

```powershell
python scripts/qwen_small_fact_smoke.py --skip-model
```

To load the model, install model dependencies first:

```powershell
python -m pip install transformers accelerate safetensors
powershell -ExecutionPolicy Bypass -File scripts\run_quiet_qwen.ps1
```

Use the quiet runner for local model checks. It creates a temporary low-power Windows power scheme,
limits CPU threads and affinity, lowers process priority, runs a small prompt sample, then restores the
original power scheme. Use `-FullPrompts` only when you intentionally want the full, louder check.

## Synthetic Update Conflict Smoke Test

Use this fast test to check hard-conflict factual updates without loading a local model:

```powershell
python scripts/update_conflict_smoke.py --out runs/update_conflict_smoke
```

The examples are intentionally false counterfactuals. The test simulates a model that keeps returning the old answer,
then verifies that `strict_fallback` returns the updated memory answer while locality prompts remain untouched.

For the broader mini benchmark suite covering synthetic conflicts, CounterFact/KnowEdit-style single-hop updates,
MQuAKE-style connected questions, and RippleEdits-style related fact checks:

```powershell
python scripts/benchmark_suite_smoke.py --out runs/benchmark_suite_smoke
```

`Memory Store` is the user-facing name for the durable correction store plus the runtime retrieval and verification path. The old `memory_ledger` file name remains an artifact name for the appendable source-of-truth log.

## Tiny Real Training Smoke Test

Use this CPU-only smoke test to verify that the SFT and SimPO objectives actually update model weights before running a larger Qwen/LoRA job:

```powershell
python scripts/train_sft_simpo_smoke.py --out runs/training_smoke --cpu-threads 1
```

This trains a tiny causal LM from scratch and writes:

- `runs/training_smoke/training_smoke_report.json`
- `runs/training_smoke/training_smoke_report.md`
- `reports/training_smoke_report.md`

It is an objective/data-path check, not a quality claim about a production-sized model.

## Update DB Operation

`Update DB` is the operational database for update requests, routing decisions, Memory Store records, eval cases, retrieval logs, and training candidates.
`Memory Store` is only the factual/knowledge retrieval layer inside that database. Behavior/style/safety requests are stored as training candidates, not as Memory Store entries.

Create pipeline artifacts and ingest them into SQLite in one step:

```powershell
python -m brainwash prepare --input data/examples/update_conflicts.jsonl --out runs/update_db_prepare_smoke --db runs/update_db_prepare_smoke/update.db
```

Ingest an existing run or raw correction file:

```powershell
python -m brainwash update-db ingest --db runs/update_db_smoke/update.db --input data/examples/update_conflicts.jsonl --algorithm memory_store
python -m brainwash update-db ingest --db runs/update_db_smoke/update.db --run runs/qwen_small_fact
```

Query the active Memory Store:

```powershell
python -m brainwash update-db query --db runs/update_db_prepare_smoke/update.db --prompt "Where is Microsoft headquartered?"
```

Retrieval order is exact prompt, alias, prompt pattern, then FTS/BM25 fallback. The answer-type guard blocks unsafe matches such as using a city-valued memory to answer a country question.

Dataset candidates for the next validation pass are summarized in `docs/dataset_candidates.md`.
