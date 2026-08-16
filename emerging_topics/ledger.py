"""
Step 4 — Stateful Triage Ledger.

A persistent SQLite "Inbox" of triggered topics that the Streamlit dashboard reads
and writes. Also stores each run's volume/z-score trajectory so ``check_trajectory``
can judge whether an older Unreviewed signal Sustained or Faded.

Tables:
  ledger        one row per triggered topic (the triage inbox item)
  trajectory    per (topic, run_date, week_bin) volume + gss samples, appended each run
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from . import config


# ---------------------------------------------------------------------------
# Connection / schema
# ---------------------------------------------------------------------------
@contextmanager
def _connect(db_path: Optional[str] = None):
    ##KK LEDGER_DB_PATH controls where the ledger lives (default: repo data/ dir).
    path = db_path or config.LEDGER_DB_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ledger (
                Topic_ID          TEXT PRIMARY KEY,
                Role              TEXT NOT NULL,
                Detection_Date    TEXT NOT NULL,
                LLM_Signal_Brief  TEXT NOT NULL,          -- JSON payload
                Status            TEXT NOT NULL DEFAULT 'Unreviewed',
                Current_Signal    REAL,
                Peak_Volume       INTEGER,
                Updated_At        TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trajectory (
                Topic_ID   TEXT NOT NULL,
                Run_Date   TEXT NOT NULL,
                week_bin   INTEGER NOT NULL,
                volume     INTEGER NOT NULL,
                gss        REAL,
                zscore     REAL,
                PRIMARY KEY (Topic_ID, Run_Date, week_bin)
            )
            """
        )


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------
def upsert_topic(
    topic_id: str,
    role: str,
    signal_brief: Dict[str, str],
    detection_date: Optional[str] = None,
    current_signal: float = 0.0,
    peak_volume: int = 0,
    status: Optional[str] = None,
    db_path: Optional[str] = None,
) -> None:
    """Insert a newly triggered topic, or refresh signal metrics if it already exists.

    An existing topic keeps its analyst-set Status (does not get reset to Unreviewed).
    """
    detection_date = detection_date or datetime.utcnow().date().isoformat()
    now = datetime.utcnow().isoformat()
    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT Status FROM ledger WHERE Topic_ID = ?", (topic_id,)
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO ledger
                    (Topic_ID, Role, Detection_Date, LLM_Signal_Brief, Status,
                     Current_Signal, Peak_Volume, Updated_At)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    topic_id,
                    role,
                    detection_date,
                    json.dumps(signal_brief),
                    status or config.DEFAULT_STATUS,
                    float(current_signal),
                    int(peak_volume),
                    now,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE ledger
                   SET LLM_Signal_Brief = ?, Current_Signal = ?,
                       Peak_Volume = MAX(Peak_Volume, ?), Updated_At = ?
                 WHERE Topic_ID = ?
                """,
                (json.dumps(signal_brief), float(current_signal), int(peak_volume), now, topic_id),
            )


def record_trajectory(
    topic_id: str,
    week_volumes: List[int],
    gss_series: Optional[List[float]] = None,
    zscore_series: Optional[List[float]] = None,
    run_date: Optional[str] = None,
    db_path: Optional[str] = None,
) -> None:
    """Append this run's per-week samples for a topic (idempotent per run_date)."""
    run_date = run_date or datetime.utcnow().date().isoformat()
    gss_series = gss_series or [None] * len(week_volumes)
    zscore_series = zscore_series or [None] * len(week_volumes)
    with _connect(db_path) as conn:
        for wb, vol in enumerate(week_volumes):
            conn.execute(
                """
                INSERT OR REPLACE INTO trajectory
                    (Topic_ID, Run_Date, week_bin, volume, gss, zscore)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    topic_id,
                    run_date,
                    wb,
                    int(vol),
                    float(gss_series[wb]) if wb < len(gss_series) and gss_series[wb] is not None else None,
                    float(zscore_series[wb]) if wb < len(zscore_series) and zscore_series[wb] is not None else None,
                ),
            )


def update_status(topic_id: str, status: str, db_path: Optional[str] = None) -> None:
    """Analyst action from the dashboard: move a topic between triage states."""
    if status not in config.VALID_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Valid: {config.VALID_STATUSES}")
    now = datetime.utcnow().isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE ledger SET Status = ?, Updated_At = ? WHERE Topic_ID = ?",
            (status, now, topic_id),
        )


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------
def fetch_topics(
    role: Optional[str] = None,
    status: Optional[str] = None,
    db_path: Optional[str] = None,
) -> List[dict]:
    """Return ledger rows (optionally filtered), with the brief parsed to a dict."""
    query = "SELECT * FROM ledger WHERE 1=1"
    params: List = []
    if role and role != "All":
        query += " AND Role = ?"
        params.append(role)
    if status and status != "All":
        query += " AND Status = ?"
        params.append(status)
    query += " ORDER BY Current_Signal DESC, Detection_Date DESC"
    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["Signal_Brief"] = json.loads(d["LLM_Signal_Brief"])
        except Exception:
            d["Signal_Brief"] = {}
        out.append(d)
    return out


def fetch_trajectory(topic_id: str, db_path: Optional[str] = None) -> List[dict]:
    """Return all recorded trajectory samples for a topic, ordered by run then week."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM trajectory WHERE Topic_ID = ? ORDER BY Run_Date, week_bin",
            (topic_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_roles(db_path: Optional[str] = None) -> List[str]:
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT DISTINCT Role FROM ledger ORDER BY Role").fetchall()
    return [r["Role"] for r in rows]


def latest_run_date(db_path: Optional[str] = None) -> Optional[datetime]:
    """Most recent trajectory run date recorded, or None if there is no data."""
    with _connect(db_path) as conn:
        row = conn.execute("SELECT MAX(Run_Date) AS d FROM trajectory").fetchone()
    if row is None or row["d"] is None:
        return None
    try:
        return datetime.fromisoformat(row["d"])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# check_trajectory() — did an older Unreviewed signal Sustain or Fade?
# ---------------------------------------------------------------------------
def check_trajectory(
    topic_id: str,
    as_of: Optional[datetime] = None,
    db_path: Optional[str] = None,
) -> Optional[str]:
    """Return a trajectory badge for an item older than one week, else ``None``.

    Logic: compare the topic's *peak* weekly volume (at/around detection) against
    the volume seen in *subsequent* runs.
      * subsequent volume stays >= SUSTAINED_RATIO * peak  -> "Sustained"
      * subsequent volume collapses to <= FADED_RATIO * peak (toward baseline) -> "Faded"
      * in between -> "Sustained" if still elevated, else "Faded".
    Returns None if the item is younger than TRAJECTORY_MIN_AGE_DAYS or has no
    follow-up data yet.
    """
    as_of = as_of or datetime.utcnow()
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT Detection_Date, Peak_Volume FROM ledger WHERE Topic_ID = ?",
            (topic_id,),
        ).fetchone()
        if row is None:
            return None
        detection = datetime.fromisoformat(row["Detection_Date"])
        peak = row["Peak_Volume"] or 0

        # only evaluate items older than a week
        if (as_of - detection) < timedelta(days=config.TRAJECTORY_MIN_AGE_DAYS):
            return None

        traj_rows = conn.execute(
            "SELECT Run_Date, week_bin, volume FROM trajectory WHERE Topic_ID = ? ORDER BY Run_Date",
            (topic_id,),
        ).fetchall()

    if not traj_rows:
        return None

    detection_date = detection.date().isoformat()
    # Subsequent runs are those recorded strictly after the detection date.
    subsequent = [r for r in traj_rows if r["Run_Date"] > detection_date]
    if not subsequent:
        # No new run yet; fall back to comparing the latest week vs the peak
        # within the single recorded run.
        latest_run = max(r["Run_Date"] for r in traj_rows)
        latest = [r["volume"] for r in traj_rows if r["Run_Date"] == latest_run]
        recent_volume = max(latest[-2:]) if latest else 0
    else:
        latest_run = max(r["Run_Date"] for r in subsequent)
        latest = [r["volume"] for r in subsequent if r["Run_Date"] == latest_run]
        # current level = the most recent weeks of the latest run
        recent_volume = max(latest[-2:]) if latest else 0

    if peak <= 0:
        return None
    ratio = recent_volume / peak
    if ratio >= config.SUSTAINED_RATIO:
        return "Sustained"
    if ratio <= config.FADED_RATIO:
        return "Faded"
    # ambiguous middle band: lean on whether it's closer to peak or baseline
    return "Sustained" if ratio >= 0.5 else "Faded"
