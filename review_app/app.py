"""
Streamlit human-review app for the four review_queue reasons:
new_entity, provisional_confirm, resolution_conflict, evidence_failed.

Run with: `streamlit run review_app/app.py`

🔴 PLUGIN (6): Streamlit has no built-in authentication. This app assumes it
is deployed behind SSO / a reverse proxy that injects a header identifying
the logged-in reviewer (e.g. `X-Forwarded-User`, `X-Auth-Request-Email`, or
your provider's equivalent). `get_reviewer_identity()` below is the single
place that reads that header -- wire it up to your real auth layer before
deploying this outside local development. Do NOT expose this app directly
to the internet without such a proxy in front of it.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run review_app/app.py` to import the top-level `config`
# and `pipeline` packages regardless of the current working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from pipeline import db
from pipeline.resolve import normalize_name

QUEUES = ["new_entity", "provisional_confirm", "resolution_conflict", "evidence_failed"]
QUEUE_LABELS = {
    "new_entity": "New entities",
    "provisional_confirm": "Provisional confirmations",
    "resolution_conflict": "Resolution conflicts",
    "evidence_failed": "Evidence failed",
}


# ---------------------------------------------------------------------------
# 🔴 PLUGIN (6): reviewer identity from SSO header.
# ---------------------------------------------------------------------------
def get_reviewer_identity() -> str:
    header_name = "X-Forwarded-User"  # 🔴 PLUGIN: replace with your proxy's real header name
    try:
        headers = st.context.headers  # Streamlit >= 1.37
        if headers and headers.get(header_name):
            return headers[header_name]
    except Exception:
        pass
    # Local development fallback ONLY -- never rely on this in production.
    return st.sidebar.text_input("Reviewer identity (dev fallback only -- deploy behind SSO)", value="dev-reviewer")


def render_quotes(mentions: list[dict], title: str = "Quotes") -> None:
    st.markdown(f"**{title}**")
    for m in mentions:
        verified = m.get("quote_verified")
        badge = "✅ verified" if verified else "⚠️ NOT verified"
        st.markdown(f"> \"{m['quote']}\" — *{m['speaker']}* ({badge})")


def render_candidates(candidates_evidence: dict) -> None:
    verdict = candidates_evidence.get("judge_verdict")
    if verdict:
        st.markdown("**Tavily judge verdict**")
        st.json(verdict)
    results = candidates_evidence.get("search_results")
    if results:
        st.markdown("**Tavily search results**")
        for r in results:
            st.markdown(f"- [{r.get('title', r.get('url'))}]({r.get('url')}) — {r.get('snippet', '')[:200]}")
    if "primary_entity_id" in candidates_evidence:
        st.markdown("**Resolution conflict detail**")
        st.json(candidates_evidence)


def main() -> None:
    st.set_page_config(page_title="Vendor Extraction Review", layout="wide")
    st.title("Vendor / Product Extraction — Review Queue")

    reviewer = get_reviewer_identity()
    st.sidebar.markdown(f"**Signed in as:** `{reviewer}`")

    with db.get_connection() as conn:
        counts = {q: len(db.fetch_review_queue(conn, q)) for q in QUEUES}

    queue = st.sidebar.radio(
        "Queue",
        QUEUES,
        format_func=lambda q: f"{QUEUE_LABELS[q]} ({counts[q]})",
    )

    with db.get_connection() as conn:
        items = db.fetch_review_queue(conn, queue)

    if not items:
        st.info("No open items in this queue. 🎉")
        return

    labels = {it["review_queue_id"]: f"#{it['review_queue_id']} — call_entity {it['call_entity_id']}" for it in items}
    selected_id = st.selectbox("Item", options=list(labels.keys()), format_func=lambda i: labels[i])
    item = next(it for it in items if it["review_queue_id"] == selected_id)

    with db.get_connection() as conn:
        call_entity = db.fetch_call_entity(conn, item["call_entity_id"]) if item["call_entity_id"] else None

    if call_entity is None:
        st.warning("Underlying call_entity row not found.")
        return

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Entity")
        st.markdown(f"**Surface form:** {call_entity['surface_form']}")
        st.markdown(f"**Corrected form:** {call_entity['corrected_name']} "
                    f"(confidence: `{call_entity['correction_confidence']}`)")
        st.markdown(f"**Correction rationale:** {call_entity['correction_rationale']}")
        st.markdown(f"**Type:** {call_entity['entity_type']}  |  **Parent vendor:** {call_entity['parent_vendor'] or '—'}")
        st.markdown(f"**Relevance:** `{call_entity['relevance']}` — {call_entity['relevance_rationale']}")
        st.markdown(f"**Context summary:** {call_entity['context_summary']}")
        st.markdown(f"**Overall sentiment:** `{call_entity['sentiment_overall']}`")

        mentions = item["evidence"].get("mentions") if item["reason"] == "evidence_failed" else None
        if mentions is None:
            with db.get_connection() as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT quote, speaker, quote_verified FROM vendor_extraction.call_entity_mention WHERE call_entity_id = ?",
                    call_entity["call_entity_id"],
                )
                mentions = [{"quote": r[0], "speaker": r[1], "quote_verified": bool(r[2])} for r in cur.fetchall()]
        render_quotes(mentions)

    with right:
        st.subheader("Evidence")
        render_candidates(item["evidence"])

    st.divider()
    st.subheader("Action")
    st.caption("Every action below is recorded with reviewer identity, timestamp, and the action taken.")

    action_cols = st.columns(5)

    with action_cols[0]:
        with st.form(f"approve_{item['review_queue_id']}"):
            st.markdown("**Approve as new entity**")
            name = st.text_input("Canonical name", value=call_entity["corrected_name"])
            entity_type = st.selectbox("Type", ["vendor", "product"],
                                        index=0 if call_entity["entity_type"] == "vendor" else 1)
            if st.form_submit_button("Approve"):
                with db.get_connection() as conn:
                    new_id = db.create_approved_master_entity(
                        conn, name=name, entity_type=entity_type, created_by=f"reviewer:{reviewer}",
                        description=call_entity["context_summary"],
                    )
                    db.register_alias(conn, new_id, call_entity["surface_form"],
                                       normalize_name(call_entity["surface_form"]), source="reviewer")
                    db.update_call_entity_resolution(conn, call_entity["call_entity_id"], new_id, "review",
                                                      "high", name, f"approved by reviewer {reviewer}")
                    db.resolve_review_queue_item(conn, item["review_queue_id"], reviewer, "approve_new",
                                                  f"created master entity {new_id}")
                st.success(f"Created master entity {new_id} and resolved this item.")
                st.rerun()

    with action_cols[1]:
        if st.button("Promote provisional", key=f"promote_{item['review_queue_id']}"):
            with db.get_connection() as conn:
                if call_entity["entity_id"] is not None:
                    db.promote_provisional_entity(conn, call_entity["entity_id"])
                db.resolve_review_queue_item(conn, item["review_queue_id"], reviewer, "promote_provisional")
            st.success("Promoted provisional entity to approved.")
            st.rerun()

    with action_cols[2]:
        st.markdown("**Merge into existing**")
        search_query = st.text_input("Search master entities", key=f"merge_search_{item['review_queue_id']}")
        if search_query:
            with db.get_connection() as conn:
                candidates = db.search_master_entities(conn, search_query)
            if candidates:
                pick = st.selectbox(
                    "Match", options=[c["id"] for c in candidates],
                    format_func=lambda cid: next(f"{c['name']} ({c['type']})" for c in candidates if c["id"] == cid),
                    key=f"merge_pick_{item['review_queue_id']}",
                )
                if st.button("Merge", key=f"merge_btn_{item['review_queue_id']}"):
                    with db.get_connection() as conn:
                        db.register_alias(conn, pick, call_entity["surface_form"],
                                           normalize_name(call_entity["surface_form"]), source="reviewer")
                        if call_entity["entity_id"] and call_entity["entity_id"] != pick:
                            db.merge_master_entities(conn, call_entity["entity_id"], pick)
                        db.update_call_entity_resolution(conn, call_entity["call_entity_id"], pick, "review",
                                                          "high", call_entity["surface_form"],
                                                          f"merged by reviewer {reviewer}")
                        db.resolve_review_queue_item(conn, item["review_queue_id"], reviewer, "merge",
                                                      f"merged into master entity {pick}")
                    st.success(f"Merged into master entity {pick}.")
                    st.rerun()
            else:
                st.caption("No matches yet.")

    with action_cols[3]:
        with st.form(f"reject_{item['review_queue_id']}"):
            st.markdown("**Reject**")
            reason = st.text_input("Reason", value="not a real vendor/product / ASR noise")
            if st.form_submit_button("Reject"):
                with db.get_connection() as conn:
                    db.add_rejection(conn, normalize_name(call_entity["surface_form"]),
                                      call_entity["surface_form"], reason, rejected_by=reviewer)
                    db.resolve_review_queue_item(conn, item["review_queue_id"], reviewer, "reject", reason)
                st.success("Rejected and added to rejection_list.")
                st.rerun()

    with action_cols[4]:
        if st.button("Defer", key=f"defer_{item['review_queue_id']}"):
            with db.get_connection() as conn:
                db.resolve_review_queue_item(conn, item["review_queue_id"], reviewer, "defer", status="open")
            st.info("Deferred — item remains in the queue.")
            st.rerun()


if __name__ == "__main__":
    main()
