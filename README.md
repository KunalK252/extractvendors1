# extractvendors1

Vendor/product extraction pipeline for analyst-client call transcripts.

Given ~300K diarized call transcripts/year, this pipeline extracts every
technology vendor/product substantively (or incidentally) discussed on each
call, resolves each one to an existing ~10,000-row SQL Server master data
table (or queues/auto-provisions it if it's new), and captures
context-grounded ASR-error correction, relevance, evidence quotes, and
sentiment -- all in a single LLM pass per call. It runs as a nightly batch
job against the OpenAI Batch API, with a Streamlit app for the human review
queues it produces.

## How it works

```
load_transcripts()            pipeline/preprocess.py   (🔴 PLUGIN #4)
        |
normalize speakers, drop filler turns, prepend metadata header
        |
flag calls > 60K tokens (never truncate)
        |
Batch API extraction (gpt-4.1, temperature=0,        pipeline/batch_extract.py
strict JSON schema, no chunking)
        |
validate shape + verify quotes verbatim              pipeline/validate.py
(hallucination guard -> evidence_failed queue)
        |
three-tier resolution against master table           pipeline/resolve.py
  Tier 1: normalized exact alias match
  Tier 2: RapidFuzz + brute-force embedding cosine
  Tier 3: gpt-4.1-mini adjudication over candidates
        |
unresolved -> Tavily search + gpt-4.1-mini judge      pipeline/verify_unknown.py
  verified+high -> auto-provision "provisional" master row
  everything else that isn't a dropped incidental -> new_entity review queue
        |
write to SQL Server, keyed by pipeline_run_id         pipeline/db.py
        |
human review of the 4 queues                          review_app/app.py (Streamlit)
```

Orchestrated end-to-end by `pipeline/run_nightly.py`.

## Project structure

```
config.py                   All thresholds, model names, env-derived settings.
prompts/
  extraction_system.txt      Full-transcript extraction system prompt.
  adjudication.txt            Tier-3 resolution adjudication prompt.
  tavily_judge.txt              Unknown-entity Tavily-result judge prompt.
schemas/
  extraction_schema.json     Strict JSON schema for the extraction response_format.
sql/
  schema.sql                  DDL for all pipeline-owned tables + master-table ALTER block.
pipeline/
  preprocess.py                Transcript loading + normalization.
  batch_extract.py              OpenAI Batch API submission/polling/parsing.
  validate.py                    Schema validation + verbatim quote verification.
  embeddings.py                   text-embedding-3-small + brute-force cosine.
  resolve.py                       Three-tier resolution logic.
  verify_unknown.py                 Tavily search + judge flow.
  seed_aliases.py                    One-time alias-table bulk seed script.
  db.py                                All SQL Server access; MASTER_TABLE/MASTER_COLS mapping.
  run_nightly.py                        Orchestrator entry point.
review_app/
  app.py                        Streamlit review queue UI.
tests/                          Unit tests (quote verification, preprocessing, resolution).
sample_transcripts/              Example input file(s) matching load_transcripts()'s expected format.
```

## Setup

1. **Python environment**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   # then edit .env with real values -- see the plugin table below
   ```

3. **Database**
   - Run `sql/schema.sql` once against your SQL Server database to create the
     pipeline's own tables (`vendor_extraction` schema by default).
   - Apply the commented `ALTER TABLE` block at the bottom of `sql/schema.sql`
     to your *existing* master vendor/product table if it's missing any of
     the columns the pipeline needs (`status`, `embedding`, `website`,
     `description`, `created_by`, `merged_into_id`).
   - Update `MASTER_TABLE` / `MASTER_COLS` in `pipeline/db.py` to point at
     your real table and column names.
   - Run `python -m pipeline.seed_aliases` once to bulk-seed
     `master_entity_alias` (after wiring in your real alias source -- see
     plugin #8).

4. **Run the nightly pipeline**
   ```bash
   python -m pipeline.run_nightly
   ```

5. **Run the review app**
   ```bash
   streamlit run review_app/app.py
   ```
   Do not expose this directly to the internet -- see plugin #6.

6. **Run tests**
   ```bash
   python -m pytest
   ```

## 🔴 PLUGIN points

Every location that needs your organization's real details is marked with a
`🔴 PLUGIN` comment (`grep -rn "🔴 PLUGIN"` to find them all). Do not deploy
to production before addressing every row below.

| # | Location | What to supply |
|---|----------|-----------------|
| 1 | `.env` (from `.env.example`) | Real `OPENAI_API_KEY`, `TAVILY_API_KEY`, `SQL_SERVER_CONNECTION_STRING`, `TRANSCRIPT_DIR`, and `PIPELINE_SCHEMA` for your environment. |
| 2 | `pipeline/db.py` — `MASTER_TABLE` / `MASTER_COLS` | The real name and column names of your existing ~10,000-row master vendor/product table. This is the **only** place that mapping lives; every other module goes through `db.py`'s helper functions. |
| 3 | `sql/schema.sql` — commented `ALTER TABLE` block | Run (adapted to your real table/column names) against your master table if it's missing `status`, `embedding`, `website`, `description`, `created_by`, or `merged_into_id`. |
| 4 | `pipeline/preprocess.py` — `load_transcripts()` | Replace the one-JSON-per-file placeholder loader with a loader against your real transcript store, and map `coverage_area` / `scheduled_topic` / `client_industry` from your real reference data. |
| 5 | `config.py` — `COVERAGE_AREA_TAVILY_KEYWORDS` | Your organization's real analyst coverage-area taxonomy mapped to generic Tavily search keywords. |
| 6 | `review_app/app.py` — `get_reviewer_identity()` | Wire up the real SSO/reverse-proxy header (or auth mechanism) that identifies the logged-in reviewer. Streamlit has no built-in auth -- deploy behind SSO/a reverse proxy. |
| 7 | `config.py` — `TIER3_MEDIUM_CONFIDENCE_SAMPLE_RATE`; `pipeline/resolve.py` (`resolve_name`, tier-3 medium-confidence branch) | Decide (and implement) how a sampled medium-confidence Tier-3 match should actually surface to reviewers -- e.g. extend `review_queue.reason` with a new value, or log to a separate audit table. Currently only a `sampled_for_review` flag is set. |
| 8 | `pipeline/seed_aliases.py` — `iter_seed_aliases()` | Your organization's real pre-existing alias/alternate-name data, for the one-time bulk seed of `master_entity_alias`. |

## Tuning before full volume

The thresholds in `config.py` (`FUZZY_CANDIDATE_MIN`/`FUZZY_AUTOACCEPT_MIN`,
`EMBED_CANDIDATE_MIN`/`EMBED_AUTOACCEPT_MIN`, and the associated margins,
plus `TIER3_MEDIUM_CONFIDENCE_SAMPLE_RATE`) are reasonable starting points,
**not** calibrated values. Before running this against full nightly volume
(~300K calls/year), build a gold-set of manually-labeled calls covering
known aliases, near-name traps, and true new-vendor cases, run the pipeline
against it, and tune every threshold against that gold set's precision/
recall before trusting the auto-accept paths (Tier-2 auto-accept, Tier-3
high-confidence, and the Tavily auto-provisioning path) unsupervised.

## Design notes

- **No chunking.** Each call is extracted in a single Batch API request
  with the full transcript (metadata header + body) as one user message --
  calls comfortably fit gpt-4.1's context window. Calls exceeding
  `MAX_TRANSCRIPT_TOKENS` (60K) are flagged for separate handling rather
  than truncated or chunked.
- **ASR correction is context-gated, not confidence-in-a-vacuum.** The
  extraction prompt explicitly forbids correcting a name merely because
  it's unfamiliar -- unfamiliarity is common for real, smaller, or newer
  vendors. Every correction decision (including decisions *not* to correct)
  is logged to `correction_log`.
- **Evidence grounding is deterministic, not another LLM call.**
  `pipeline/validate.py` checks quotes against the transcript with plain
  string normalization (whitespace, case, smart quotes) -- no model is
  asked to judge its own quotes.
- **Security invariant for Tavily.** `pipeline/verify_unknown.py` only ever
  sends an entity name plus a generic coverage-area keyword to Tavily;
  `_build_query()` is the single choke point that constructs the outbound
  query and rejects anything that looks like it might carry more than a
  short name (e.g. transcript-length strings, embedded newlines).
- **No vector DB.** At ~10,000 master rows, embeddings are stored as JSON
  text in a SQL Server column and loaded into memory as one NumPy matrix
  for brute-force cosine similarity at resolution time. A nightly delta job
  only re-embeds rows with a `NULL` embedding column.
