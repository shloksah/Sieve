# Sieve — Project Brief

## Overview

Two-stage NLP classifier for financial text data. Identifies mentions of SwiftPay in ~2MM unstructured records using a hybrid keyword rules + LLM approach.

## Done

### Stage 1: Keyword Pipeline (modularized)

Complete 6-stage pipeline, split into modules for readability:

| File | Stage | What it does |
|------|-------|-------------|
| `utils.py` | — | Exceptions, `clean_input_data`, `tokenize`, helpers |
| `logodds.py` | Stage 1 | Log-odds Dirichlet prior, unigram filtering |
| `cooccurrence.py` | Stage 2 | Co-occurrence safety check, safe keyword recommendations |
| `rules.py` | Stage 3 | `KeywordRule` dataclass, rule generation, boolean/proximity evaluation |
| `optimization.py` | Stage 4 | 4 optimization modes + greedy search |
| `export.py` | Stage 6 | Snowflake regex export, validation, SQL emission |
| `pipeline.py` | All | Orchestrator (`run_pipeline`, `plot_frontier`, `__main__`) |

Entry point: `python pipeline.py`

> `sieve_pipeline.py` is the original monolith — safe to delete once modular version is validated.

## What's Left — 4 Steps

### Step 1: Data & Validation

- [ ] Get `labeled_data.csv` into the Sieve folder
- [ ] Run `sieve_pipeline.py` end-to-end, confirm it produces `sieve_rules.json`
- [ ] Verify test precision/recall numbers match expectations (~80% recall)

### Step 2: Bucketing Engine (`bucketing.py`)

- [ ] Load `sieve_rules.json` and apply keyword rules to the full 2MM corpus
- [ ] Split into 3 buckets:
  - High-confidence positive: matches strongest rules (precision >0.95) — tag directly, skip LLM
  - High-confidence negative: no inclusion match + strong exclusion match — tag directly, skip LLM
  - Ambiguous: everything else — send to LLM
- [ ] Validation: sample 500 from each high-confidence bucket, check LLM agreement ≥95%
- [ ] Output: bucketed Parquet files with bucket labels

### Step 3: LLM Adjudicator (`llm_adjudicator.py`)

**Infrastructure classes:**

- [ ] `RateLimiter` — token bucket respecting RPM/TPM at 80% of quota
- [ ] `Cache` — SQLite-backed (`cache.db`), SHA-256 hash of normalized text as key
- [ ] `Checkpointer` — append-only Parquet writes every 100 batches (~2000 records), resume by scanning processed IDs

**Core processing:**

- [ ] Async batch processing with `AsyncAzureOpenAI`
- [ ] 20 records per LLM call, structured JSON output
- [ ] `asyncio.Semaphore(50)` concurrency control
- [ ] 3-layer error handling: JSON parse → classification logic → API errors
- [ ] Exponential backoff (max 3 retries), failed records logged for manual review

**Cost controls:**

- [ ] `--dry-run` flag: process first 1000 records, report projected total cost
- [ ] `--max-cost` env var: abort if cumulative cost exceeds threshold

**Monitoring:**

- [ ] Accuracy spot-check every 10K records (sample 50 vs gold labels)
- [ ] Logging at INFO (run-level) and DEBUG (batch-level)
- [ ] Failed-record manifest for manual review

### Step 4: Testing

- [ ] Unit tests: rate limiter behavior, batch parsing, cache hit/miss, checkpoint resume
- [ ] Integration test: 1000 records with mocked LLM responses, verify all records processed and checkpointed
- [ ] End-to-end test: 1000 real records via Azure OpenAI, verify accuracy against gold labels
