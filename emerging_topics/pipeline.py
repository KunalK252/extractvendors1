"""
Pipeline orchestrator — wires Steps 1-4 into the weekly batch job.

    load -> bin -> cluster per channel -> fuse topics across channels ->
    build time series -> z-score -> intent-weight -> trigger -> LLM brief ->
    write ledger.

Run it directly:
    python -m emerging_topics.pipeline            # lite mode (no heavy ML deps)
    python -m emerging_topics.pipeline --bertopic # strict BERTopic mode
    python -m emerging_topics.pipeline --simulate-followup  # add a later run for trajectory
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd

from . import config, data, clustering, signal_math, llm_synthesis, ledger


def run_pipeline(
    end_date: Optional[datetime] = None,
    use_bertopic: bool = False,
    use_llm: bool = True,
    source: Optional[str] = None,
    db_path: Optional[str] = None,
    run_date: Optional[str] = None,
    verbose: bool = True,
) -> List[signal_math.TriggerResult]:
    """Execute one weekly batch run and persist triggered topics to the ledger."""
    end_date = end_date or datetime(2026, 8, 16)
    run_date = run_date or end_date.date().isoformat()

    def log(msg: str):
        if verbose:
            print(msg)

    # ---- Ingest + time-bin -------------------------------------------------
    df = data.load_corpus(source=source, end_date=end_date)
    df = data.assign_time_bins(df, end_date=end_date)
    log(f"[ingest] {len(df)} docs across {df['role'].nunique()} roles / {df['channel'].nunique()} channels")

    # ---- Step 1: cluster per channel (late fusion) + cross-channel mapping --
    clusterings = clustering.cluster_all_channels(df, use_bertopic=use_bertopic)
    fused_by_role = clustering.map_topics_across_channels(clusterings)
    n_fused = sum(len(v) for v in fused_by_role.values())
    log(f"[cluster] {len(clusterings)} channel-clusterings -> {n_fused} fused topics")

    # ---- Step 2: signal math ----------------------------------------------
    ts = signal_math.build_topic_time_series(df, clusterings, fused_by_role)
    ts_z = signal_math.add_channel_zscores(ts)
    gss = signal_math.compute_global_signal_score(ts_z)
    role_totals = signal_math.role_week_volume_totals(df)
    triggers = signal_math.evaluate_triggers(gss, ts_z, role_totals)
    fired = [t for t in triggers if t.triggered]
    log(f"[signal]  {len(triggers)} topics evaluated -> {len(fired)} triggered")

    # ---- Steps 3 & 4: brief + ledger for each triggered topic --------------
    ledger.init_db(db_path)
    for tr in triggers:
        # weekly volume series for this topic (summed across channels)
        vol_by_week = (
            ts[ts["global_id"] == tr.global_id].groupby("week_bin")["volume"].sum()
        )
        week_volumes = [int(vol_by_week.get(w, 0)) for w in range(config.N_TIME_BINS)]
        peak_volume = max(week_volumes) if week_volumes else 0
        # representative z-score series (max across channels per week) for charting
        z_series = _max_zscore_series(tr)

        # Always record trajectory so faded/sustained can be judged later,
        # even for topics that did not trigger this run.
        ledger.record_trajectory(
            tr.global_id, week_volumes, tr.gss_series, z_series,
            run_date=run_date, db_path=db_path,
        )

        if not tr.triggered:
            continue

        # Step 3 — LLM signal brief from the top representative docs
        rep_docs = _representative_docs_for_topic(df, clusterings, fused_by_role, tr)
        brief = llm_synthesis.generate_signal_brief(
            tr.role, tr.label, rep_docs, use_llm=use_llm
        )
        # Step 4 — write/refresh the inbox item
        ledger.upsert_topic(
            topic_id=tr.global_id,
            role=tr.role,
            signal_brief=brief,
            detection_date=run_date,
            current_signal=tr.current_signal,
            peak_volume=peak_volume,
            db_path=db_path,
        )
        log(f"  [trigger] {tr.global_id}  signal={tr.current_signal:.2f}  "
            f"spike={tr.spike_ratio*100:.0f}%  -> {brief['Proposed_Topic_Name']}")

    return triggers


def _max_zscore_series(tr: signal_math.TriggerResult) -> List[float]:
    n = config.N_TIME_BINS
    series = [0.0] * n
    for ch, zs in tr.zscore_series_by_channel.items():
        for i, z in enumerate(zs[:n]):
            series[i] = max(series[i], z)
    return series


def _representative_docs_for_topic(
    df: pd.DataFrame,
    clusterings,
    fused_by_role,
    tr: signal_math.TriggerResult,
) -> List[str]:
    """Collect the top representative documents for a fused topic across its channels."""
    fused = next(
        (f for f in fused_by_role.get(tr.role, []) if f.global_id == tr.global_id), None
    )
    if fused is None:
        return []
    doc_ids: List[str] = []
    for channel, local_tid in fused.members:
        cl = clusterings.get((tr.role, channel))
        if cl is None:
            continue
        doc_ids.extend(cl.representative_docs.get(local_tid, [])[:5])
    text_of = dict(zip(df["doc_id"], df["text"]))
    docs = [text_of[d] for d in doc_ids if d in text_of]
    # de-duplicate while preserving order, cap at TOP_DOCS_FOR_BRIEF
    seen, uniq = set(), []
    for d in docs:
        if d not in seen:
            seen.add(d)
            uniq.append(d)
    return uniq[: config.TOP_DOCS_FOR_BRIEF]


def simulate_followup_run(
    weeks_later: int = 2,
    fade_topics: Optional[List[str]] = None,
    db_path: Optional[str] = None,
) -> None:
    """Append a later run's trajectory so check_trajectory() has follow-up data.

    Demo helper: for each ledger topic, record a new run dated ``weeks_later``
    weeks after detection. Topics named in ``fade_topics`` collapse to baseline
    (-> Faded); the rest stay elevated (-> Sustained).
    """
    ledger.init_db(db_path)
    topics = ledger.fetch_topics(db_path=db_path)
    for t in topics:
        tid = t["Topic_ID"]
        detection = datetime.fromisoformat(t["Detection_Date"])
        new_run = (detection + timedelta(weeks=weeks_later)).date().isoformat()
        traj = ledger.fetch_trajectory(tid, db_path=db_path)
        if not traj:
            continue
        last_run = max(r["Run_Date"] for r in traj)
        base = [r["volume"] for r in traj if r["Run_Date"] == last_run]
        peak = t["Peak_Volume"] or (max(base) if base else 0)
        faded = fade_topics is not None and any(f in tid for f in fade_topics)
        if faded:
            new_volumes = [max(0, int(peak * 0.15)) for _ in range(config.N_TIME_BINS)]
        else:
            # sustained/growing: hold near peak with the last weeks highest
            new_volumes = [int(peak * 0.6)] * (config.N_TIME_BINS - 2) + [int(peak * 0.95), peak]
        ledger.record_trajectory(tid, new_volumes, run_date=new_run, db_path=db_path)


def main():
    ap = argparse.ArgumentParser(description="Emerging Topic Detection weekly batch")
    ap.add_argument("--bertopic", action="store_true", help="use strict BERTopic path")
    ap.add_argument("--no-llm", action="store_true", help="skip live LLM (offline brief)")
    ap.add_argument("--simulate-followup", action="store_true",
                    help="also append a later run so trajectory badges populate")
    ap.add_argument("--db", default=None, help="override ledger DB path")
    args = ap.parse_args()

    triggers = run_pipeline(
        use_bertopic=args.bertopic,
        use_llm=not args.no_llm,
        db_path=args.db,
    )
    if args.simulate_followup:
        # fade the post-quantum topic to demonstrate a 🔴 Faded badge
        simulate_followup_run(fade_topics=["Post-quantum", "post_quantum", "quantum"], db_path=args.db)
        print("[followup] appended a later run for trajectory badges")

    fired = [t for t in triggers if t.triggered]
    print(f"\nDone. {len(fired)} topic(s) written to the triage ledger "
          f"({config.LEDGER_DB_PATH}).")


if __name__ == "__main__":
    main()
