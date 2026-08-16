"""
Step 5 — Streamlit Triage Dashboard (Analyst UI).

Interactive triage board for analysts. Reads from and writes to the persistent
SQLite ledger produced by the pipeline (Step 4). Gartner-branded styling.

Run:
    streamlit run app.py

If the ledger is empty, seed it first with:
    python -m emerging_topics.pipeline --no-llm --simulate-followup
(or click "Run pipeline (demo)" in the sidebar).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from emerging_topics import config, ledger
from emerging_topics.config import GARTNER

st.set_page_config(
    page_title="Emerging Topic Triage",
    page_icon="📡",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Gartner-branded CSS
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
      .stApp {{ background-color: {GARTNER.light}; }}
      .gtnr-header {{
          background: linear-gradient(90deg, {GARTNER.navy} 0%, #013a73 100%);
          padding: 1.1rem 1.4rem; border-radius: 10px; margin-bottom: 1rem;
          color: white;
      }}
      .gtnr-header h1 {{ color: white; margin: 0; font-size: 1.6rem; }}
      .gtnr-header p  {{ color: #cfe3f5; margin: .2rem 0 0 0; font-size: .9rem; }}
      .signal-card {{
          background: white; border-radius: 10px; padding: 1.1rem 1.3rem;
          border-left: 6px solid {GARTNER.blue};
          box-shadow: 0 1px 4px rgba(0,40,86,.10); margin-bottom: .6rem;
      }}
      .signal-card h3 {{ color: {GARTNER.navy}; margin: 0 0 .3rem 0; }}
      .field-label {{ color: {GARTNER.slate}; font-size: .72rem; font-weight: 700;
                      text-transform: uppercase; letter-spacing: .04em; margin-top:.5rem;}}
      .field-value {{ color: {GARTNER.text}; font-size: .92rem; }}
      .quote {{ border-left: 3px solid {GARTNER.gold}; padding-left: .7rem;
                font-style: italic; color: {GARTNER.slate}; }}
      .metric-pill {{ display:inline-block; background:{GARTNER.navy}; color:white;
                      padding:.15rem .6rem; border-radius:12px; font-size:.75rem;
                      margin-right:.4rem; }}
      .badge-sustained {{ color: {GARTNER.kelly}; font-weight: 700; }}
      .badge-faded {{ color: {GARTNER.red}; font-weight: 700; }}
      div.stButton > button {{ border-radius: 8px; font-weight: 600; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="gtnr-header">
      <h1>📡 Emerging Topic Triage</h1>
      <p>Unsupervised, multi-channel signal detection &middot; 90-day rolling window &middot; v0.5</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Ensure DB exists so first load never errors.
ledger.init_db()


# ---------------------------------------------------------------------------
# Sidebar — filters + demo controls
# ---------------------------------------------------------------------------
def _as_of() -> datetime:
    """Reference "now" for trajectory-age checks.

    In the demo the seeded detection date is the same day the batch ran, so real
    wall-clock "now" would leave every item < 1 week old (badges never show). We
    advance the reference clock to just past the latest recorded trajectory run so
    the 🟢 Sustained / 🔴 Faded badges surface. In production, return
    ``datetime.utcnow()`` here instead.
    """
    latest = ledger.latest_run_date()
    if latest is not None:
        return latest + timedelta(days=1)
    return datetime.utcnow()


with st.sidebar:
    st.markdown(f"### <span style='color:{GARTNER.navy}'>Filters</span>", unsafe_allow_html=True)

    all_roles = ["All"] + (ledger.get_roles() or config.ROLES)
    sel_role = st.selectbox("Target Role", all_roles, index=0)
    sel_status = st.selectbox("Status", ["All"] + config.VALID_STATUSES, index=0)

    st.divider()
    st.markdown(f"### <span style='color:{GARTNER.navy}'>Pipeline</span>", unsafe_allow_html=True)
    st.caption("Populate / refresh the ledger with the demo batch job.")
    if st.button("▶️  Run pipeline (demo)", use_container_width=True):
        with st.spinner("Running weekly batch (lite mode)…"):
            from emerging_topics import pipeline

            pipeline.run_pipeline(use_bertopic=False, use_llm=False, verbose=False)
            pipeline.simulate_followup_run(
                fade_topics=["Post-quantum", "post_quantum", "quantum"]
            )
        st.success("Ledger refreshed.")
        st.rerun()

    st.divider()
    st.caption(
        "Trigger rule: volume below the Mainstream Ceiling **and** Global Signal "
        "Score spiking >200% over its historical EMA."
    )


# ---------------------------------------------------------------------------
# Data-viz helpers
# ---------------------------------------------------------------------------
def zscore_chart(topic_id: str) -> go.Figure:
    """90-day z-score trajectory for a topic (latest recorded run)."""
    traj = ledger.fetch_trajectory(topic_id)
    fig = go.Figure()
    if traj:
        df = pd.DataFrame(traj)
        latest_run = df["Run_Date"].max()
        cur = df[df["Run_Date"] == latest_run].sort_values("week_bin")
        weeks = [f"W{int(w)+1}" for w in cur["week_bin"]]
        yvals = cur["zscore"].fillna(0).tolist() if cur["zscore"].notna().any() else cur["volume"].tolist()
        fig.add_trace(
            go.Scatter(
                x=weeks, y=yvals, mode="lines+markers",
                line=dict(color=GARTNER.blue, width=3),
                marker=dict(color=GARTNER.navy, size=7),
                name="Z-score",
                fill="tozeroy", fillcolor="rgba(0,162,224,0.12)",
            )
        )
    fig.update_layout(
        height=220, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="white", plot_bgcolor="white",
        yaxis_title="Z-score", xaxis_title="90-day window (weekly bins)",
        font=dict(color=GARTNER.text),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#e8edf1", zeroline=True, zerolinecolor="#c8d2da")
    return fig


def render_badge(topic_id: str):
    badge = ledger.check_trajectory(topic_id, as_of=_as_of())
    if badge == "Sustained":
        st.markdown(f"<span class='badge-sustained'>🟢 Sustained</span>", unsafe_allow_html=True)
    elif badge == "Faded":
        st.markdown(f"<span class='badge-faded'>🔴 Faded</span>", unsafe_allow_html=True)
    else:
        st.caption("⏳ Trajectory pending (< 1 week old)")


def render_signal_card(topic: dict):
    brief = topic.get("Signal_Brief", {}) or {}
    tid = topic["Topic_ID"]
    name = brief.get("Proposed_Topic_Name", tid)

    with st.container():
        st.markdown(f"<div class='signal-card'>", unsafe_allow_html=True)
        top = st.columns([3, 1])
        with top[0]:
            st.markdown(f"<h3>{name}</h3>", unsafe_allow_html=True)
            st.markdown(
                f"<span class='metric-pill'>Role: {topic['Role']}</span>"
                f"<span class='metric-pill'>Signal: {topic.get('Current_Signal', 0):.1f}</span>"
                f"<span class='metric-pill'>Detected: {topic['Detection_Date']}</span>",
                unsafe_allow_html=True,
            )
        with top[1]:
            render_badge(tid)

        left, right = st.columns([3, 2])
        with left:
            st.markdown("<div class='field-label'>Business Problem</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='field-value'>{brief.get('Business_Problem','—')}</div>", unsafe_allow_html=True)
            st.markdown("<div class='field-label'>Evidence Summary</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='field-value'>{brief.get('Evidence_Summary','—')}</div>", unsafe_allow_html=True)
            st.markdown("<div class='field-label'>Representative Quote</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='quote'>“{brief.get('Representative_Quote','—')}”</div>", unsafe_allow_html=True)
        with right:
            st.markdown("<div class='field-label'>90-day Z-score trajectory</div>", unsafe_allow_html=True)
            st.plotly_chart(zscore_chart(tid), use_container_width=True, key=f"chart_{tid}")

        # State-management actions
        st.markdown("<div class='field-label'>Analyst action</div>", unsafe_allow_html=True)
        b1, b2, b3, _ = st.columns([1, 1, 1.3, 3])
        if b1.button("📌 Track", key=f"track_{tid}", use_container_width=True):
            ledger.update_status(tid, "Tracking"); st.rerun()
        if b2.button("🎓 Graduate", key=f"grad_{tid}", use_container_width=True):
            ledger.update_status(tid, "Graduated"); st.rerun()
        if b3.button("🗑️ Dismiss (Noise)", key=f"dismiss_{tid}", use_container_width=True):
            ledger.update_status(tid, "Dismissed"); st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main body — tabs
# ---------------------------------------------------------------------------
tab_inbox, tab_all, tab_about = st.tabs(["📥 Inbox (Unreviewed)", "🗂️ All Topics (Kanban)", "ℹ️ About"])

all_topics = ledger.fetch_topics(role=sel_role, status=sel_status)

with tab_inbox:
    st.subheader("Inbox — topics awaiting triage")
    inbox = [t for t in ledger.fetch_topics(role=sel_role) if t["Status"] == "Unreviewed"]
    if not inbox:
        st.info("No unreviewed topics. Run the pipeline from the sidebar, or adjust filters.")
    else:
        st.caption(f"{len(inbox)} topic(s) in the queue, highest signal first.")
        for t in inbox:
            render_signal_card(t)

with tab_all:
    st.subheader("Triage board")
    topics = ledger.fetch_topics(role=sel_role, status=sel_status)
    if not topics:
        st.info("No topics match the current filters.")
    else:
        # Kanban-style columns by status
        cols = st.columns(len(config.VALID_STATUSES))
        by_status = {s: [t for t in topics if t["Status"] == s] for s in config.VALID_STATUSES}
        status_colors = GARTNER.status_colors
        for col, status in zip(cols, config.VALID_STATUSES):
            with col:
                st.markdown(
                    f"<div style='background:{status_colors[status]};color:white;"
                    f"padding:.4rem .6rem;border-radius:8px;font-weight:700;text-align:center'>"
                    f"{status} ({len(by_status[status])})</div>",
                    unsafe_allow_html=True,
                )
                for t in by_status[status]:
                    brief = t.get("Signal_Brief", {}) or {}
                    with st.expander(brief.get("Proposed_Topic_Name", t["Topic_ID"])):
                        st.markdown(f"**Role:** {t['Role']}  \n**Signal:** {t.get('Current_Signal',0):.1f}")
                        render_badge(t["Topic_ID"])
                        st.markdown(f"**Problem:** {brief.get('Business_Problem','—')}")
                        st.markdown(f"**Evidence:** {brief.get('Evidence_Summary','—')}")
                        st.markdown(f"> _{brief.get('Representative_Quote','—')}_")
                        st.plotly_chart(zscore_chart(t["Topic_ID"]), use_container_width=True,
                                        key=f"kanban_chart_{t['Topic_ID']}")
                        c1, c2, c3 = st.columns(3)
                        if c1.button("Track", key=f"k_track_{t['Topic_ID']}"):
                            ledger.update_status(t["Topic_ID"], "Tracking"); st.rerun()
                        if c2.button("Graduate", key=f"k_grad_{t['Topic_ID']}"):
                            ledger.update_status(t["Topic_ID"], "Graduated"); st.rerun()
                        if c3.button("Dismiss", key=f"k_dismiss_{t['Topic_ID']}"):
                            ledger.update_status(t["Topic_ID"], "Dismissed"); st.rerun()

with tab_about:
    st.markdown(
        f"""
        ### How this board works
        This dashboard reads the **stateful triage ledger** written by the weekly
        Emerging Topic Detection batch job.

        **Pipeline (Steps 1–4):**
        1. **Late-fusion clustering** — BERTopic runs *independently per channel*
           (Inquiries, Gartner.com Search, Blogs & News, Social); cluster centroids
           are matched across channels by cosine similarity.
        2. **Signal math** — 12 weekly bins → per-channel **z-scores** vs the trailing
           11-week baseline → intent-weighted **Global Signal Score**
           (Inquiries=1.0, Search=0.6, Blogs=0.3, Social=0.1).
        3. **Trigger** — flagged only if volume is **below the Mainstream Ceiling**
           and the signal spikes **>200%** over its historical EMA.
        4. **LLM Signal Brief** — the top-10 representative docs are synthesised into a
           structured brief.

        **Trajectory badges** come from `check_trajectory()`, evaluated on items older
        than one week: 🟢 **Sustained** (volume held high) or 🔴 **Faded** (collapsed to baseline).

        **Actions** (`Track` / `Graduate` / `Dismiss`) write straight back to the ledger's
        `Status` column.
        """
    )
    st.caption(f"Ledger: {config.LEDGER_DB_PATH}")
