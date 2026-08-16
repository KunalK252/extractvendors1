"""
Step 2 — Signal Math & Acceleration Triggers.

Pipeline of this module:

1. Build a per-(role, topic, channel, week) volume time series from the clustering
   output (dynamic-topic-modelling-over-time, 12 weekly bins).
2. Channel-normalise each week with a z-score against the trailing 11-week baseline
   for that channel+topic:   Z = (x - mu) / sigma.
3. Intent-weight the per-channel z-scores into a single Global_Signal_Score.
4. Trigger a topic ONLY IF it is still below the Mainstream Ceiling AND its
   Global_Signal_Score spikes >200% above its historical EMA.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from .clustering import ChannelClustering, FusedTopic


# ---------------------------------------------------------------------------
# 2.1 Time slicing -> per (role, topic, channel, week) volume
# ---------------------------------------------------------------------------
def build_topic_time_series(
    df_binned: pd.DataFrame,
    clusterings: Dict[Tuple[str, str], ChannelClustering],
    fused_by_role: Dict[str, List[FusedTopic]],
) -> pd.DataFrame:
    """Return tidy volume series: columns role, global_id, label, channel, week_bin, volume.

    Emits a dense grid (0..N_TIME_BINS-1) per (topic, channel) so downstream z-score
    and EMA logic always sees the full window, with absent weeks as volume 0.
    """
    # doc_id -> week_bin lookup
    week_of = dict(zip(df_binned["doc_id"], df_binned["week_bin"]))

    records: List[dict] = []
    for role, fused_topics in fused_by_role.items():
        for ft in fused_topics:
            # accumulate counts[channel][week] for this fused topic
            for channel, local_tid in ft.members:
                cl = clusterings.get((role, channel))
                if cl is None:
                    continue
                member_doc_ids = [d for d, t in cl.labels.items() if t == local_tid]
                counts = np.zeros(config.N_TIME_BINS, dtype=int)
                for d in member_doc_ids:
                    wb = week_of.get(d)
                    if wb is not None:
                        counts[int(wb)] += 1
                for wb in range(config.N_TIME_BINS):
                    records.append(
                        {
                            "role": role,
                            "global_id": ft.global_id,
                            "label": ft.label,
                            "channel": channel,
                            "week_bin": wb,
                            "volume": int(counts[wb]),
                        }
                    )
    if not records:
        return pd.DataFrame(
            columns=["role", "global_id", "label", "channel", "week_bin", "volume"]
        )
    ts = pd.DataFrame.from_records(records)
    # a topic may have multiple local ids in one channel (rare) -> sum them
    ts = (
        ts.groupby(["role", "global_id", "label", "channel", "week_bin"], as_index=False)["volume"]
        .sum()
    )
    return ts


# ---------------------------------------------------------------------------
# 2.2 Channel normalisation (z-score vs trailing baseline)
# ---------------------------------------------------------------------------
def zscore_against_baseline(
    volumes: np.ndarray, current_idx: int, baseline_weeks: int = config.BASELINE_WEEKS
) -> float:
    """Z = (x_c,j - mu_c,j) / sigma_c,j.

    Baseline mu/sigma computed over the ``baseline_weeks`` weeks preceding
    ``current_idx``. If sigma is ~0 (flat baseline), returns a large-but-finite
    score when the current week is above the mean, else 0.
    """
    start = max(0, current_idx - baseline_weeks)
    baseline = volumes[start:current_idx]
    x = volumes[current_idx]
    if len(baseline) == 0:
        return 0.0
    mu = float(np.mean(baseline))
    sigma = float(np.std(baseline))
    if sigma < 1e-9:
        # flat baseline: any positive deviation is a strong (capped) signal
        return 0.0 if x <= mu else min((x - mu), 10.0)
    return (x - mu) / sigma


def add_channel_zscores(ts: pd.DataFrame) -> pd.DataFrame:
    """Add a ``zscore`` column: the current-week z-score for each channel+topic row.

    We compute the z-score of each week treating that week as "current" against
    the preceding baseline, giving a full z-score trajectory for charting.
    """
    ts = ts.sort_values(["role", "global_id", "channel", "week_bin"]).copy()
    zvals: List[float] = []
    for _, grp in ts.groupby(["role", "global_id", "channel"]):
        vols = grp["volume"].to_numpy()
        for i in range(len(vols)):
            zvals.append(zscore_against_baseline(vols, i))
    ts["zscore"] = zvals
    return ts


# ---------------------------------------------------------------------------
# 2.3 Intent weighting -> Global_Signal_Score
# ---------------------------------------------------------------------------
def compute_global_signal_score(
    ts_z: pd.DataFrame, weights: Dict[str, float] = config.INTENT_WEIGHTS
) -> pd.DataFrame:
    """Collapse per-channel z-scores into one Global_Signal_Score per topic+week.

    Global_Signal_Score = sum_c ( weight_c * max(zscore_c, 0) )
    (only positive z-scores contribute — a channel cooling off should not mask a
    spike elsewhere.)
    """
    ts_z = ts_z.copy()
    ts_z["weight"] = ts_z["channel"].map(weights).fillna(0.0)
    ts_z["weighted_z"] = ts_z["weight"] * ts_z["zscore"].clip(lower=0)

    gss = (
        ts_z.groupby(["role", "global_id", "label", "week_bin"], as_index=False)
        .agg(
            global_signal_score=("weighted_z", "sum"),
            total_volume=("volume", "sum"),
        )
    )
    return gss.sort_values(["role", "global_id", "week_bin"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2.4 Trigger logic (EMA baseline + mainstream ceiling)
# ---------------------------------------------------------------------------
def ema(series: np.ndarray, alpha: float = config.EMA_ALPHA) -> np.ndarray:
    """Exponential moving average, same length as input (out[0] == series[0])."""
    out = np.zeros_like(series, dtype=float)
    if len(series) == 0:
        return out
    out[0] = series[0]
    for i in range(1, len(series)):
        out[i] = alpha * series[i] + (1 - alpha) * out[i - 1]
    return out


@dataclass
class TriggerResult:
    role: str
    global_id: str
    label: str
    triggered: bool
    current_week: int
    current_signal: float
    historical_ema: float
    spike_ratio: float           # (current - ema) / ema
    current_volume: int
    mainstream_ceiling: float
    reason: str
    gss_series: List[float] = field(default_factory=list)
    zscore_series_by_channel: Dict[str, List[float]] = field(default_factory=dict)


def evaluate_triggers(
    gss: pd.DataFrame,
    ts_z: pd.DataFrame,
    role_week_totals: Dict[Tuple[str, int], int],
) -> List[TriggerResult]:
    """Apply the trigger rule to every topic; return a TriggerResult per topic.

    Flag ONLY IF:
      * current-week total volume < Mainstream Ceiling (share of role's weekly volume), AND
      * Global_Signal_Score spike > 200% vs its historical EMA (excluding current week).
    """
    results: List[TriggerResult] = []
    current_week = config.N_TIME_BINS - 1

    for (role, global_id, label), grp in gss.groupby(["role", "global_id", "label"]):
        grp = grp.sort_values("week_bin")
        signal = grp["global_signal_score"].to_numpy()
        volumes = grp["total_volume"].to_numpy()

        cur_signal = float(signal[-1])
        cur_volume = int(volumes[-1])

        # historical EMA over all weeks EXCEPT the current one
        hist = signal[:-1]
        hist_ema = float(ema(hist)[-1]) if len(hist) else 0.0

        # spike ratio vs EMA; guard tiny baselines with MIN_SIGNAL_FLOOR
        denom = max(hist_ema, config.MIN_SIGNAL_FLOOR)
        spike_ratio = (cur_signal - hist_ema) / denom if denom > 0 else 0.0

        # mainstream ceiling: fraction of the role's total current-week volume
        role_total = role_week_totals.get((role, current_week), 0)
        ceiling = config.MAINSTREAM_CEILING_FRACTION * role_total
        below_ceiling = cur_volume < ceiling if ceiling > 0 else True

        spikes = spike_ratio > config.SPIKE_RATIO_THRESHOLD
        has_floor = cur_signal >= config.MIN_SIGNAL_FLOOR
        triggered = bool(below_ceiling and spikes and has_floor)

        if triggered:
            reason = (
                f"Signal {cur_signal:.2f} is {spike_ratio*100:.0f}% above EMA {hist_ema:.2f} "
                f"while volume {cur_volume} < ceiling {ceiling:.1f}."
            )
        elif not below_ceiling:
            reason = f"Above mainstream ceiling (volume {cur_volume} >= {ceiling:.1f})."
        elif not spikes:
            reason = f"Spike {spike_ratio*100:.0f}% <= 200% threshold."
        else:
            reason = f"Signal {cur_signal:.2f} below floor {config.MIN_SIGNAL_FLOOR}."

        # per-channel z-score trajectories for charting
        z_by_ch: Dict[str, List[float]] = {}
        sub = ts_z[(ts_z["role"] == role) & (ts_z["global_id"] == global_id)]
        for ch, cgrp in sub.groupby("channel"):
            z_by_ch[ch] = cgrp.sort_values("week_bin")["zscore"].tolist()

        results.append(
            TriggerResult(
                role=role,
                global_id=global_id,
                label=label,
                triggered=triggered,
                current_week=current_week,
                current_signal=cur_signal,
                historical_ema=hist_ema,
                spike_ratio=spike_ratio,
                current_volume=cur_volume,
                mainstream_ceiling=ceiling,
                reason=reason,
                gss_series=signal.tolist(),
                zscore_series_by_channel=z_by_ch,
            )
        )
    return results


def role_week_volume_totals(df_binned: pd.DataFrame) -> Dict[Tuple[str, int], int]:
    """Total document volume per (role, week_bin) — denominator for the ceiling."""
    agg = df_binned.groupby(["role", "week_bin"]).size()
    return {(r, int(w)): int(c) for (r, w), c in agg.items()}
