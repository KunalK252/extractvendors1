"""
Central configuration for the Emerging Topic Detection pipeline (v0.5).

Everything that governs the strict clustering / signal-math behaviour lives here
so the numbers are auditable in one place. Values marked with ``##KK`` require
your input before a production run.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List

# ---------------------------------------------------------------------------
# Core architecture constants
# ---------------------------------------------------------------------------
ROLLING_WINDOW_DAYS: int = 90          # T-90 .. T-0 temporal window
N_TIME_BINS: int = 12                  # ~weekly bins across the 90-day window
BASELINE_WEEKS: int = 11               # mean/std baseline = the 11 weeks prior to "current"

# Roles the pipeline partitions on. Data is processed in isolation per role.
ROLES: List[str] = ["CIO", "CFO"]

# Data source channels. Clustering runs INDEPENDENTLY per channel (late fusion).
CHANNELS: List[str] = [
    "Inquiries",
    "Gartner.com Search",
    "Blogs & News",
    "Social",
]

# Step 2.3 — Intent weighting matrix applied to the normalised (z-scored) volume.
# Higher weight == higher-intent, lower-noise channel.
INTENT_WEIGHTS: Dict[str, float] = {
    "Inquiries": 1.0,
    "Gartner.com Search": 0.6,
    "Blogs & News": 0.3,
    "Social": 0.1,
}

# ---------------------------------------------------------------------------
# Step 1 — Embedding / UMAP / HDBSCAN / representation configuration
# ---------------------------------------------------------------------------
# Embedding model. bge-m3 is a strong multilingual retrieval encoder; the arctic
# model is a fine alternative. Either is downloaded on first use (~2GB), so this
# only matters when BERTopic mode is enabled.
##KK Set EMBEDDING_MODEL to the encoder you want to host. First run downloads weights.
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
# Alternative: "Snowflake/arctic-embed-l-v2.0"

UMAP_PARAMS: Dict[str, object] = {
    "n_neighbors": 10,
    "n_components": 5,
    "min_dist": 0.0,
    "metric": "cosine",
    "random_state": 42,  # reproducible weekly batch
}

HDBSCAN_PARAMS: Dict[str, object] = {
    "min_cluster_size": 10,
    "min_samples": 5,
    "cluster_selection_method": "leaf",
    "metric": "euclidean",
    "prediction_data": True,
}

VECTORIZER_NGRAM_RANGE = (1, 3)        # CountVectorizer(ngram_range=(1, 3))
MMR_DIVERSITY: float = 0.3             # Maximal Marginal Relevance diversity

# Cross-channel topic mapping: two channel-topics are "the same topic" when the
# cosine similarity of their centroids clears this bar.
CROSS_CHANNEL_SIM_THRESHOLD: float = 0.55

# ---------------------------------------------------------------------------
# Step 2 — Trigger thresholds
# ---------------------------------------------------------------------------
# A topic is only "emerging" while it is still small. Above the ceiling it is
# considered mainstream and is not surfaced as a fresh signal.
# Expressed as a fraction of the role's total document volume in the current week.
MAINSTREAM_CEILING_FRACTION: float = 0.30

# EMA smoothing factor for the historical baseline of the Global Signal Score.
EMA_ALPHA: float = 0.3

# Spike must exceed +200% (i.e. 3x) of the historical EMA to trigger.
SPIKE_RATIO_THRESHOLD: float = 2.0     # (current - ema) / ema > 2.0  ->  >200%

# Minimum current-week Global Signal Score to be considered at all (guards the
# case where the EMA baseline is ~0 and any blip would divide to infinity).
MIN_SIGNAL_FLOOR: float = 1.0

# ---------------------------------------------------------------------------
# Step 3 — LLM synthesis
# ---------------------------------------------------------------------------
TOP_DOCS_FOR_BRIEF: int = 10           # most representative docs routed to the LLM
##KK Provide an Anthropic API key (env ANTHROPIC_API_KEY) to enable live LLM briefs.
LLM_MODEL: str = os.getenv("LLM_MODEL", "claude-sonnet-4-5")
LLM_MAX_TOKENS: int = 1024

# ---------------------------------------------------------------------------
# Step 4 — Ledger
# ---------------------------------------------------------------------------
##KK Point LEDGER_DB_PATH at durable storage in production (default is repo-local).
LEDGER_DB_PATH: str = os.getenv(
    "LEDGER_DB_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "triage_ledger.db"),
)

VALID_STATUSES: List[str] = ["Unreviewed", "Tracking", "Graduated", "Dismissed"]
DEFAULT_STATUS: str = "Unreviewed"

# check_trajectory() collapse/sustain logic
TRAJECTORY_MIN_AGE_DAYS: int = 7       # only evaluate items older than 1 week
SUSTAINED_RATIO: float = 0.7           # subsequent volume >= 70% of peak -> Sustained
FADED_RATIO: float = 0.3               # subsequent volume <= 30% of peak -> Faded


# ---------------------------------------------------------------------------
# Gartner brand palette (used by the Streamlit UI)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GartnerColors:
    navy: str = "#002856"          # Gartner deep blue (primary)
    blue: str = "#00A2E0"          # Gartner bright blue (accent)
    kelly: str = "#7AB800"         # Gartner green (positive / sustained)
    red: str = "#E5326E"           # Gartner magenta-red (negative / faded)
    slate: str = "#5B6770"         # neutral grey text
    light: str = "#F2F4F6"         # light background
    gold: str = "#F2A900"          # highlight / warning
    text: str = "#0B1F33"          # near-black body text

    @property
    def status_colors(self) -> Dict[str, str]:
        return {
            "Unreviewed": self.gold,
            "Tracking": self.blue,
            "Graduated": self.kelly,
            "Dismissed": self.slate,
        }


GARTNER = GartnerColors()
