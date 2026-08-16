"""
Ingestion + synthetic data generation.

In production, ``load_corpus`` would read from your warehouse / lake. For local
development and for the Streamlit demo we ship a deterministic synthetic
generator that plants a few genuinely *emerging* topics (small but accelerating)
alongside steady mainstream chatter, partitioned by Role and Channel over the
90-day rolling window.

Schema of the returned DataFrame (one row == one document):
    doc_id, role, channel, timestamp, text, seed_topic
``seed_topic`` is ground-truth used only by the "lite" pipeline path and for the
demo; the real BERTopic path never looks at it.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import List, Optional

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Topic templates. Each topic has a role affinity, a set of phrasings per
# channel, and a temporal "shape": mainstream (flat/high), emerging (late spike)
# or noise (low/flat). This lets the synthetic corpus exercise the trigger math.
# ---------------------------------------------------------------------------
_TOPIC_LIBRARY = {
    # --- CIO topics ---
    "Agentic AI governance": {
        "role": "CIO",
        "shape": "emerging",
        "phrasings": {
            "Inquiries": [
                "How do we set guardrails for autonomous AI agents making changes in production?",
                "We need a governance framework for agentic AI acting on our systems.",
                "What controls stop an AI agent from taking unapproved actions?",
                "Board is asking about accountability when agents act autonomously.",
            ],
            "Gartner.com Search": [
                "agentic ai governance framework",
                "autonomous agent guardrails enterprise",
                "ai agent accountability controls",
            ],
            "Blogs & News": [
                "Enterprises scramble to govern autonomous AI agents before they act.",
                "The rise of agentic AI is outpacing corporate governance.",
            ],
            "Social": [
                "Nobody has figured out agentic AI governance yet lol",
                "who owns it when the agent breaks prod? #agenticAI",
            ],
        },
    },
    "Post-quantum cryptography migration": {
        "role": "CIO",
        "shape": "emerging",
        "phrasings": {
            "Inquiries": [
                "What is the migration path to post-quantum cryptography for our PKI?",
                "How urgent is quantum-safe encryption given harvest-now-decrypt-later?",
                "Which NIST PQC algorithms should we standardise on?",
            ],
            "Gartner.com Search": [
                "post quantum cryptography migration",
                "quantum safe encryption roadmap",
                "nist pqc standards enterprise",
            ],
            "Blogs & News": [
                "Harvest-now-decrypt-later pushes CIOs toward post-quantum crypto.",
            ],
            "Social": [
                "PQC migration is going to be a nightmare tbh",
            ],
        },
    },
    "Cloud cost optimization": {
        "role": "CIO",
        "shape": "mainstream",
        "phrasings": {
            "Inquiries": [
                "How do we reduce our runaway cloud spend across AWS and Azure?",
                "What FinOps practices cut cloud costs without hurting performance?",
                "Our cloud bill keeps growing, how do we optimise commitments?",
            ],
            "Gartner.com Search": [
                "cloud cost optimization finops",
                "reduce aws azure spend",
            ],
            "Blogs & News": [
                "FinOps matures as cloud cost optimization tops CIO agendas.",
            ],
            "Social": [
                "our cloud bill is insane, finops when",
            ],
        },
    },
    "Legacy ERP modernization": {
        "role": "CIO",
        "shape": "noise",
        "phrasings": {
            "Inquiries": [
                "Should we re-platform our legacy ERP or wrap it with APIs?",
                "What is the risk of a big-bang ERP modernization?",
            ],
            "Gartner.com Search": ["legacy erp modernization strategy"],
            "Blogs & News": ["ERP modernization remains a slow burn for most CIOs."],
            "Social": ["ERP migrations never go to plan"],
        },
    },
    # --- CFO topics ---
    "Real-time cashflow forecasting AI": {
        "role": "CFO",
        "shape": "emerging",
        "phrasings": {
            "Inquiries": [
                "Can AI give us real-time cashflow forecasting across entities?",
                "How accurate are ML-driven liquidity forecasts versus our models?",
                "We want predictive cashflow forecasting to manage working capital.",
            ],
            "Gartner.com Search": [
                "ai real time cashflow forecasting",
                "machine learning liquidity forecast",
            ],
            "Blogs & News": [
                "CFOs turn to AI for real-time cashflow forecasting amid volatility.",
            ],
            "Social": [
                "real-time cash forecasting with AI is finally usable",
            ],
        },
    },
    "CSRD sustainability reporting": {
        "role": "CFO",
        "shape": "emerging",
        "phrasings": {
            "Inquiries": [
                "How do we operationalise CSRD sustainability reporting requirements?",
                "What controls do we need for auditable ESG disclosure under CSRD?",
                "Finance is now on the hook for CSRD data assurance, where do we start?",
            ],
            "Gartner.com Search": [
                "csrd sustainability reporting compliance",
                "esg disclosure assurance finance",
            ],
            "Blogs & News": [
                "CSRD drags sustainability reporting squarely onto the CFO's desk.",
            ],
            "Social": [
                "CSRD reporting is eating my whole quarter",
            ],
        },
    },
    "Tariff and trade cost exposure": {
        "role": "CFO",
        "shape": "mainstream",
        "phrasings": {
            "Inquiries": [
                "How do we model margin exposure to new import tariffs?",
                "What scenario planning covers shifting trade costs?",
                "Tariffs are squeezing gross margin, how do peers respond?",
            ],
            "Gartner.com Search": [
                "tariff margin exposure modelling",
                "trade cost scenario planning",
            ],
            "Blogs & News": ["Tariff volatility keeps CFOs rewriting their forecasts."],
            "Social": ["tariffs wrecking our margins again"],
        },
    },
    "Audit fee inflation": {
        "role": "CFO",
        "shape": "noise",
        "phrasings": {
            "Inquiries": [
                "Why are external audit fees rising so sharply this year?",
                "How do we benchmark audit fees against peers?",
            ],
            "Gartner.com Search": ["audit fee benchmark inflation"],
            "Blogs & News": ["Audit fees creep up as complexity grows."],
            "Social": ["audit fees up again, cool cool"],
        },
    },
}


def _weekly_volume(shape: str, week_idx: int, n_weeks: int, rng: random.Random) -> int:
    """Return a per-channel document count for a topic in a given week (0 = oldest).

    Shapes are tuned so the trigger math has a clean separation:
    - mainstream: consistently HIGH volume, flat (no acceleration) -> sits ABOVE the
      mainstream ceiling and z-scores to ~0, so it never triggers.
    - emerging:  LOW, flat baseline for the first 11 weeks, then a single sharp spike
      in the final (current) week -> stays BELOW the ceiling in absolute terms while
      the z-score / EMA spike fires. The flat baseline keeps the historical EMA near
      zero so the spike ratio clears +200%.
    - noise:     low and flat throughout -> never accelerates, never triggers.
    """
    if shape == "mainstream":
        return max(0, int(rng.gauss(22, 3)))
    if shape == "noise":
        return max(0, int(rng.gauss(2, 0.8)))
    if shape == "emerging":
        if week_idx < n_weeks - 1:
            return max(0, int(rng.gauss(2, 0.8)))
        # final (current) week: a sharp, single-week spike
        return max(0, int(rng.gauss(7, 1.2)))
    return 0


def generate_synthetic_corpus(
    end_date: Optional[datetime] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic 90-day, multi-role, multi-channel corpus."""
    rng = random.Random(seed)
    end_date = end_date or datetime(2026, 8, 16)
    start_date = end_date - timedelta(days=config.ROLLING_WINDOW_DAYS)
    n_weeks = config.N_TIME_BINS

    rows: List[dict] = []
    doc_id = 0
    for topic_name, meta in _TOPIC_LIBRARY.items():
        role = meta["role"]
        shape = meta["shape"]
        for week_idx in range(n_weeks):
            week_start = start_date + timedelta(days=7 * week_idx)
            for channel in config.CHANNELS:
                phrasings = meta["phrasings"].get(channel, [])
                if not phrasings:
                    continue
                # channel volume scaled by a per-channel multiplier (search/social are noisier/higher count)
                base = _weekly_volume(shape, week_idx, n_weeks, rng)
                channel_mult = {
                    "Inquiries": 0.7,
                    "Gartner.com Search": 1.0,
                    "Blogs & News": 0.6,
                    "Social": 1.1,
                }[channel]
                count = max(0, int(round(base * channel_mult)))
                for _ in range(count):
                    text = rng.choice(phrasings)
                    # jitter within the week
                    ts = week_start + timedelta(
                        days=rng.uniform(0, 6.9), hours=rng.uniform(0, 23)
                    )
                    rows.append(
                        {
                            "doc_id": f"D{doc_id:06d}",
                            "role": role,
                            "channel": channel,
                            "timestamp": ts,
                            "text": text,
                            "seed_topic": topic_name,
                        }
                    )
                    doc_id += 1

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


def load_corpus(
    source: Optional[str] = None,
    end_date: Optional[datetime] = None,
) -> pd.DataFrame:
    """Ingestion entry point.

    ##KK Replace this body with your warehouse query (e.g. read inquiries,
    ##KK gartner.com search logs, news, and social exports) returning columns:
    ##KK   doc_id, role, channel, timestamp, text
    For now it returns the synthetic corpus so the rest of the pipeline runs.
    """
    if source is None:
        return generate_synthetic_corpus(end_date=end_date)
    # e.g. CSV fallback
    df = pd.read_csv(source, parse_dates=["timestamp"])
    required = {"doc_id", "role", "channel", "timestamp", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Corpus missing required columns: {missing}")
    if "seed_topic" not in df.columns:
        df["seed_topic"] = None
    return df


def assign_time_bins(df: pd.DataFrame, end_date: Optional[datetime] = None) -> pd.DataFrame:
    """Add a 0..N_TIME_BINS-1 weekly bin index (0 = oldest) to the corpus."""
    end_date = end_date or df["timestamp"].max()
    start_date = pd.Timestamp(end_date) - pd.Timedelta(days=config.ROLLING_WINDOW_DAYS)
    df = df.copy()
    days = (df["timestamp"] - start_date).dt.total_seconds() / 86400.0
    df["week_bin"] = np.clip((days // 7).astype(int), 0, config.N_TIME_BINS - 1)
    return df
