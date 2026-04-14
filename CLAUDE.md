# Sieve — Two-Stage NLP Classifier for Financial Text Data

## Overview

Sieve identifies mentions of a specific payment product (SwiftPay) in unstructured financial text data. The classifier uses a two-stage hybrid approach:

1. **Keyword rule engine** (built and validated) — fast, exportable to a cloud data warehouse via POSIX regex
2. **LLM adjudicator** (to be built) — handles ambiguous cases the rules can't classify confidently

This is a personal experimental project exploring hybrid rules-plus-LLM architectures for high-volume text classification. Target population: ~2MM text records.

## Current State

- Keyword pipeline is complete and producing 80% recall on held-out test set
- Final regex patterns validated and exportable to Snowflake-compatible SQL using `REGEXP_LIKE` with dollar-quoted literals
- Test precision/recall confirmed on 30% holdout
- Next deliverable: async LLM adjudication pipeline for ambiguous cases

## Architecture

### Stage 1: Keyword Pipeline (DONE)

Located in `sieve_pipeline.py`. Six stages:

1. **Log-odds with Dirichlet prior** — discovers discriminative terms (Monroe, Colaresi & Quinn 2008)
2. **Co-occurrence safety check** — prunes inclusion/exclusion pairs that collide too often
3. **Vectorized rule generation** — boolean rules + proximity rules with sparse matrix matching
4. **Target-driven rule selection** — four modes: `targets`, `maximize_precision`, `maximize_recall`, `frontier`
5. **Held-out test evaluation** — measures generalization
6. **Snowflake POSIX regex export** — emits dollar-quoted SQL ready for use in a Snowflake worksheet or pipeline

Key implementation details:
- All rule evaluation uses a precomputed binary doc-term matrix from `CountVectorizer` for speed
- Proximity rules pre-tokenize once and prune candidates by exclusion + anchor presence before doing per-doc Python loops
- Stage 4 greedy search caps `max_rules` at 8 in tuned configurations for speed (was originally 15)
- Candidate rule pool capped at top 60 by score before Stage 4 to keep greedy search tractable

### Stage 2: LLM Adjudication (TO BUILD)

Designed to process the ~600K ambiguous records (estimated 30% of 2MM) through Azure OpenAI for binary classification. Requirements below.

## LLM Pipeline Requirements

### Functional requirements

- **Bucketing**: Apply keyword rules to all 2MM records first. Split into:
  - High-confidence positive: matches strongest rules (precision >0.95). Tag directly, skip LLM.
  - High-confidence negative: no inclusion match AND strong exclusion match. Tag directly, skip LLM.
  - Ambiguous middle: everything else. Send to LLM.
- **Validation**: Before finalizing buckets, sample 500 records from each high-confidence bucket and compare LLM agreement. Tighten thresholds if agreement <95%.

### Technical requirements

- **Async batch processing** with `asyncio` + `httpx` (not the sync OpenAI SDK)
- **Batching**: 20 records per LLM call, structured JSON output
- **Rate limiting**: Token bucket limiter respecting both RPM and TPM, set to 80% of actual quota
- **Concurrency**: Bounded by `asyncio.Semaphore`, default 50 concurrent in-flight requests
- **Checkpointing**: Append-only Parquet writes every 100 batches (~2000 records). On restart, scan existing file and skip processed IDs.
- **Caching**: SHA-256 hash of normalized text as cache key. Check cache before sending to LLM. Local SQLite or pickle file for persistence across runs.
- **Spot-check accuracy**: Every 10K records processed, sample 50 and log running accuracy against gold labels.
- **Graceful degradation**: Three-layer error handling (JSON format, classification logic, API errors). Failed records get retried with exponential backoff (max 3 retries) then logged for manual review.

### Azure OpenAI specifics

- Model: `gpt-4o-mini` (validated as accurate enough for this task in preliminary testing)
- Deployment: TBD — get RPM and TPM quota before tuning
- Use `AsyncAzureOpenAI` from the `openai` Python SDK
- Response format: `{"type": "json_object"}` with strict schema
- Timeout: 30 seconds per request

### Prompt structure
You will classify financial text records as SwiftPay-related or not.
For each record, respond with the ID and a single token: YES or NO.
Records:
[1] customer initiated funds transfer via swiftpay
[2] dispute filed for credit card charge
...
[20] inquiry about wire transfer fees
Respond in JSON: {"1": "YES", "2": "NO", ..., "20": "NO"}

## Key Files

- `sieve_pipeline.py` — keyword rule mining and Snowflake regex export (DONE)
- `sieve_rules.json` — final rule artifact with regex patterns and metrics
- `labeled_data.csv` — training data (`text`, `is_swiftpay` columns)
- `llm_adjudicator.py` — TO BUILD
- `bucketing.py` — TO BUILD: applies keyword rules to 2MM corpus and splits into buckets
- `cache.db` — TO CREATE: SQLite cache of LLM responses keyed by text hash
- `checkpoints/` — TO CREATE: Parquet files for resumable processing

## Constraints and Gotchas

### Snowflake regex
- Always use dollar-quoted string literals (`$$...$$`) for regex patterns. Single-quoted literals require double-escaping every backslash.
- The proximity rules in regex use `.{0,N}` character-window approximations of token-window matching. Default is 6 chars per token; tune if validation precision drifts.

### Rate limits
- Azure OpenAI quotas are enforced per-deployment, not per-key. Check actual quota in Azure portal.
- 429 responses trigger exponential backoff. Set RateLimiter to 80% of quota to avoid hitting hard limits.
- Token estimation for limiter: roughly `len(text) // 3 + 500` for batch overhead.

### Data quality
- ~28% of original positive labels were unrecoverable from text (no SwiftPay content in the record). This caps achievable recall regardless of method. Don't expect >85% recall from any approach.
- Source text varies in length, phrasing, and formatting. Expect inconsistent vocabulary, occasional truncation, and ~5% noise.

### Cost control
- Estimated cost for full 2MM run: ~$30 with GPT-4o-mini, batch size 20
- Add a `--dry-run` flag that processes the first 1000 records and reports projected total cost before launching the full job
- Add a `--max-cost` env var that aborts processing if cumulative cost exceeds threshold

## Conventions

- All async code uses `asyncio` (not threading or multiprocessing)
- Logging via Python `logging` module at INFO level by default; DEBUG for batch-level detail
- Type hints on all public functions
- Functions over classes where reasonable; classes only for stateful objects (RateLimiter, Cache, Checkpointer)
- All file paths configurable via constants at top of file or env vars
- No hardcoded credentials — read from environment via `os.environ`

## Testing

- Unit tests for: rate limiter behavior, batch parsing, cache hit/miss, checkpoint resume
- Integration test: run on 1000-record sample with mocked LLM responses, verify all records get processed and checkpointed correctly
- End-to-end test: run on 1000 real records via Azure OpenAI, verify accuracy against held-out gold labels

## Background: Why Keyword + LLM Hybrid

Pure keyword rules hit a recall ceiling around 80% because some SwiftPay mentions use vocabulary that doesn't generalize (rare phrasings, formatting variations, terminology drift across data sources). Pure LLM at 2MM scale would be expensive and slow.

The hybrid approach lets the cheap rule engine handle the 70% of records that are clearly positive or clearly negative, and reserves expensive LLM calls for the 30% middle ground where rules are uncertain. This pattern is designed to reduce LLM volume by 3-5x while maintaining accuracy on the high-confidence buckets, assuming buckets are validated first.