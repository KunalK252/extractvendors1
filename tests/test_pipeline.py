"""
Smoke + correctness tests for the Emerging Topic Detection pipeline.

Run:  python -m pytest tests/ -q     (or)     python tests/test_pipeline.py
"""
import os
import sys
import tempfile
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emerging_topics import config, data, clustering, signal_math, ledger, llm_synthesis


def test_zscore_math():
    # baseline mean=2, then a spike of 12 -> large positive z
    vols = np.array([2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 12])
    z = signal_math.zscore_against_baseline(vols, current_idx=11)
    assert z > 3.0, z
    # flat baseline, no change -> 0
    assert signal_math.zscore_against_baseline(np.array([5, 5, 5, 5]), 3) == 0.0


def test_intent_weighting_sums_channels():
    assert config.INTENT_WEIGHTS["Inquiries"] == 1.0
    assert config.INTENT_WEIGHTS["Social"] == 0.1


def test_end_to_end_lite_triggers_emerging_only():
    df = data.load_corpus(end_date=datetime(2026, 8, 16))
    df = data.assign_time_bins(df, end_date=datetime(2026, 8, 16))
    cl = clustering.cluster_all_channels(df, use_bertopic=False)
    fused = clustering.map_topics_across_channels(cl)
    # 4 topics per role after cross-channel fusion
    assert all(len(v) == 4 for v in fused.values()), {k: len(v) for k, v in fused.items()}

    ts = signal_math.build_topic_time_series(df, cl, fused)
    ts_z = signal_math.add_channel_zscores(ts)
    gss = signal_math.compute_global_signal_score(ts_z)
    totals = signal_math.role_week_volume_totals(df)
    trs = signal_math.evaluate_triggers(gss, ts_z, totals)

    fired = {t.global_id for t in trs if t.triggered}
    # the four planted emerging topics should fire; mainstream/noise should not
    assert any("Agentic_AI" in g for g in fired)
    assert any("cashflow" in g for g in fired)
    assert not any("Cloud_cost" in g for g in fired)       # mainstream
    assert not any("Audit_fee" in g for g in fired)        # noise
    assert len(fired) == 4, fired


def test_ledger_roundtrip_and_trajectory():
    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "t.db")
        ledger.init_db(db)
        brief = llm_synthesis.generate_signal_brief(
            "CIO", "Test topic", ["a representative document about the test topic"], use_llm=False
        )
        for k in llm_synthesis.REQUIRED_KEYS:
            assert brief[k], k
        ledger.upsert_topic("T1", "CIO", brief, detection_date="2026-01-01",
                            current_signal=9.0, peak_volume=20, db_path=db)
        ledger.record_trajectory("T1", [2]*10 + [18, 20], run_date="2026-01-01", db_path=db)
        # a later run collapses to baseline -> Faded
        ledger.record_trajectory("T1", [2]*12, run_date="2026-01-15", db_path=db)

        ledger.update_status("T1", "Tracking", db_path=db)
        rows = ledger.fetch_topics(status="Tracking", db_path=db)
        assert len(rows) == 1 and rows[0]["Topic_ID"] == "T1"

        badge = ledger.check_trajectory("T1", as_of=datetime(2026, 1, 20), db_path=db)
        assert badge == "Faded", badge


if __name__ == "__main__":
    test_zscore_math()
    test_intent_weighting_sums_channels()
    test_end_to_end_lite_triggers_emerging_only()
    test_ledger_roundtrip_and_trajectory()
    print("All tests passed ✅")
