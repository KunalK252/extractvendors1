"""
Central configuration for the vendor/product extraction pipeline.

Every tunable threshold, model name, and environment-derived setting lives
here so the rest of the codebase never hardcodes a magic number. Values
pulled from the environment are loaded via python-dotenv from a `.env` file
(see `.env.example`). Nothing in this file should require code changes to
retune for a gold-set calibration pass -- edit the constants below instead.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SCHEMAS_DIR = PROJECT_ROOT / "schemas"

# ---------------------------------------------------------------------------
# Environment-derived secrets / endpoints
# 🔴 PLUGIN (1): populate these in your real `.env`. See `.env.example`.
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

# SQL Server connection string (pyodbc-style ODBC connection string).
# 🔴 PLUGIN (1): replace with your real SQL Server connection details.
SQL_SERVER_CONNECTION_STRING = os.environ.get("SQL_SERVER_CONNECTION_STRING", "")

# Schema name the pipeline's own tables (call_entity, review_queue, etc.)
# are created under. Does NOT have to match the schema the master table
# lives in -- see MASTER_TABLE in pipeline/db.py for that mapping.
# 🔴 PLUGIN (1): confirm/replace the schema name for your SQL Server instance.
PIPELINE_SCHEMA = os.environ.get("PIPELINE_SCHEMA", "vendor_extraction")

# Directory `pipeline.preprocess.load_transcripts()` reads one-JSON-per-call
# files from. This is a placeholder data source -- see the 🔴 PLUGIN note on
# `load_transcripts()` in pipeline/preprocess.py.
# 🔴 PLUGIN (1): point at your real transcript store (or replace the loader).
TRANSCRIPT_DIR = Path(os.environ.get("TRANSCRIPT_DIR", "./sample_transcripts"))

# Where batch job artifacts (input JSONL, output JSONL, run manifests) are
# written for audit/debugging. Not committed to git (see .gitignore).
RUNS_DIR = Path(os.environ.get("RUNS_DIR", "./runs"))

# ---------------------------------------------------------------------------
# OpenAI models
# ---------------------------------------------------------------------------
MODEL_EXTRACTION = "gpt-4.1"          # full-transcript extraction, via Batch API
MODEL_ADJUDICATION = "gpt-4.1-mini"   # Tier-3 resolution + Tavily judge calls
MODEL_EMBEDDING = "text-embedding-3-small"

EXTRACTION_TEMPERATURE = 0
ADJUDICATION_TEMPERATURE = 0

# ---------------------------------------------------------------------------
# Token budget
# ---------------------------------------------------------------------------
# Calls fit easily in a gpt-4.1 context window at normal length; this is a
# safety valve, not a chunking trigger. Over-budget calls are FLAGGED for
# manual/alternate handling, never silently truncated.
MAX_TRANSCRIPT_TOKENS = 60_000
TIKTOKEN_ENCODING = "o200k_base"

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
# Turns with fewer than this many whitespace-separated tokens, after
# lowercasing, that match the filler-word list are dropped entirely.
FILLER_TOKEN_MAX_LEN = 3
FILLER_WORDS = {
    "mm-hmm", "mhm", "mm hmm", "uh-huh", "uhhuh", "yeah", "yep", "yup",
    "ok", "okay", "right", "sure", "got it", "i see", "gotcha", "hm",
    "hmm", "uh", "um",
}

# ---------------------------------------------------------------------------
# Entity resolution thresholds
# ---------------------------------------------------------------------------
# --- Tier 2: fuzzy string matching (RapidFuzz token_sort_ratio, 0-100) ---
FUZZY_CANDIDATE_MIN = 90
FUZZY_AUTOACCEPT_MIN = 97
FUZZY_AUTOACCEPT_MARGIN = 5  # winner must beat runner-up by this many points

# --- Tier 2: embedding cosine similarity (brute-force NumPy, no vector DB) ---
EMBED_CANDIDATE_MIN = 0.80
EMBED_AUTOACCEPT_MIN = 0.92
EMBED_AUTOACCEPT_MARGIN = 0.05

# --- Tier 3: LLM adjudication ---
TIER3_MAX_CANDIDATES = 6

# 🔴 PLUGIN (7): optionally route a sample of medium-confidence Tier-3
# accepts to human review instead of auto-accepting all of them. Set to 0.0
# to disable sampling entirely (auto-accept all medium-confidence matches).
TIER3_MEDIUM_CONFIDENCE_SAMPLE_RATE = 0.10

# ---------------------------------------------------------------------------
# Tavily unknown-entity verification flow
# ---------------------------------------------------------------------------
TAVILY_SEARCH_QUERY_TEMPLATE = '"{name}" company OR software product {coverage_keyword}'
TAVILY_MAX_RESULTS = 5

# Coverage area -> generic Tavily search keyword. Used only to narrow web
# search relevance; NEVER contains client-identifying or transcript content.
# 🔴 PLUGIN (5): populate with your organization's real analyst coverage
# taxonomy (e.g. from the same reference table `coverage_area` is drawn
# from in your transcript metadata).
COVERAGE_AREA_TAVILY_KEYWORDS = {
    "cloud infrastructure": "cloud computing",
    "cybersecurity": "cybersecurity",
    "data & analytics": "data analytics software",
    "enterprise applications": "enterprise software",
    "networking": "enterprise networking",
    "devops": "software development tools",
    "ai/ml": "artificial intelligence software",
    "default": "enterprise technology",
}

# SECURITY INVARIANT: only entity names and the generic keywords above may
# ever be sent to Tavily. Enforced in pipeline/verify_unknown.py -- do not
# pass transcript text, client names, or call metadata into search queries.

# ---------------------------------------------------------------------------
# Batch API polling
# ---------------------------------------------------------------------------
BATCH_POLL_INTERVAL_SECONDS = 30
BATCH_COMPLETION_WINDOW = "24h"

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "ltd", "limited", "llc",
    "llp", "co", "company", "technologies", "technology", "tech", "group",
    "holdings", "systems", "solutions", "software", "sa", "ag", "gmbh",
    "plc", "srl", "bv", "nv",
}

ASPECT_ENUM = [
    "Evaluation & Contracting",
    "Integration & Deployment",
    "Service & Support",
    "Product Capabilities",
    "Pricing",
    "Roadmap",
    "Others",
]

RELEVANCE_ENUM = ["core", "supporting", "incidental"]
CORRECTION_CONFIDENCE_ENUM = ["none", "low", "medium", "high"]
ENTITY_TYPE_ENUM = ["vendor", "product"]
SENTIMENT_ENUM = ["positive", "negative", "mixed", "neutral"]
ASPECT_POLARITY_ENUM = ["positive", "negative", "mixed"]

MAX_QUOTE_WORDS = 40
MIN_MENTIONS_PER_ENTITY = 1
MAX_MENTIONS_PER_ENTITY = 3
