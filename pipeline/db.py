"""
Data-access layer for the extraction pipeline: the existing master
vendor/product table, the pipeline's own tables (sql/schema.sql), and the
Streamlit review app all go through this module.

🔴 PLUGIN (2): MASTER_TABLE / MASTER_COLS below is the ONE place that maps
this codebase's concept of "the master table" onto your real, existing SQL
Server table and its real column names. Every other module reads/writes the
master table exclusively through the helper functions in this file -- none
of them hardcode a table or column name -- so retargeting the pipeline at
your real schema means editing only the two constants below.
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
import pyodbc

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 🔴 PLUGIN (2): master table mapping.
# ---------------------------------------------------------------------------
# Replace MASTER_TABLE with the real fully-qualified table name, and every
# value in MASTER_COLS with the real column name in your master table. Keys
# are the logical field names the rest of the pipeline uses; do not rename
# the keys.
MASTER_TABLE = "dbo.vendor_master"

MASTER_COLS = {
    "id": "vendor_id",
    "name": "vendor_name",
    "type": "vendor_type",              # 'vendor' | 'product'
    "parent_vendor_id": "parent_vendor_id",
    "status": "status",                 # 'approved' | 'provisional' | 'deprecated' | 'merged'
    "description": "description",
    "website": "website",
    "embedding": "embedding_json",       # NVARCHAR(MAX), JSON float array
    "created_by": "created_by",
    "merged_into_id": "merged_into_id",
}

PIPELINE_SCHEMA = config.PIPELINE_SCHEMA


def _t(name: str) -> str:
    """Qualify a pipeline-owned table name with the configured schema."""
    return f"{PIPELINE_SCHEMA}.{name}"


# ---------------------------------------------------------------------------
# Connection handling
# ---------------------------------------------------------------------------
@contextmanager
def get_connection():
    """Yield a pyodbc connection built from config.SQL_SERVER_CONNECTION_STRING.

    🔴 PLUGIN (1): SQL_SERVER_CONNECTION_STRING must be a valid pyodbc/ODBC
    connection string for your environment (driver, server, database, auth).
    """
    conn = pyodbc.connect(config.SQL_SERVER_CONNECTION_STRING, autocommit=False)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Master table reads
# ---------------------------------------------------------------------------
@dataclass
class MasterRow:
    id: int
    name: str
    type: str
    parent_vendor_id: Optional[int]
    status: str
    description: Optional[str]
    website: Optional[str]
    embedding: Optional[list[float]]


def fetch_master_rows(conn, only_active: bool = True) -> list[MasterRow]:
    """Load all master rows needed for in-memory resolution (alias index,
    fuzzy matching, embedding matrix). At ~10K rows this comfortably fits in
    memory; there is no pagination.
    """
    c = MASTER_COLS
    where = f"WHERE {c['status']} <> 'deprecated'" if only_active else ""
    sql = f"""
        SELECT {c['id']}, {c['name']}, {c['type']}, {c['parent_vendor_id']},
               {c['status']}, {c['description']}, {c['website']}, {c['embedding']}
        FROM {MASTER_TABLE}
        {where}
    """
    rows = []
    cur = conn.cursor()
    cur.execute(sql)
    for r in cur.fetchall():
        embedding = json.loads(r[7]) if r[7] else None
        rows.append(
            MasterRow(
                id=r[0], name=r[1], type=r[2], parent_vendor_id=r[3],
                status=r[4], description=r[5], website=r[6], embedding=embedding,
            )
        )
    return rows


def fetch_rows_with_null_embedding(conn) -> list[tuple[int, str]]:
    """(id, name) pairs for master rows the nightly embedding delta job
    still needs to embed."""
    c = MASTER_COLS
    sql = f"SELECT {c['id']}, {c['name']} FROM {MASTER_TABLE} WHERE {c['embedding']} IS NULL"
    cur = conn.cursor()
    cur.execute(sql)
    return [(r[0], r[1]) for r in cur.fetchall()]


def update_master_embedding(conn, master_id: int, embedding: list[float]) -> None:
    c = MASTER_COLS
    sql = f"UPDATE {MASTER_TABLE} SET {c['embedding']} = ? WHERE {c['id']} = ?"
    conn.cursor().execute(sql, json.dumps(embedding), master_id)


def build_embedding_matrix(rows: Iterable[MasterRow]) -> tuple[list[int], np.ndarray]:
    """Brute-force cosine similarity needs a dense matrix in memory -- no
    vector DB, per spec, at this scale (~10K rows)."""
    ids: list[int] = []
    vectors: list[list[float]] = []
    for row in rows:
        if row.embedding is not None:
            ids.append(row.id)
            vectors.append(row.embedding)
    if not vectors:
        return ids, np.zeros((0, 0))
    matrix = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = matrix / norms
    return ids, normalized


# ---------------------------------------------------------------------------
# Alias index (Tier 1)
# ---------------------------------------------------------------------------
def fetch_alias_index(conn) -> dict[str, int]:
    """normalized alias/name -> master_entity_id, combining master canonical
    names and the master_entity_alias table. Master canonical names win on
    conflict (a canonical name should never be shadowed by a looser alias)."""
    from pipeline.resolve import normalize_name  # local import avoids cycle

    index: dict[str, int] = {}

    cur = conn.cursor()
    cur.execute(f"SELECT alias_normalized, master_entity_id FROM {_t('master_entity_alias')}")
    for alias_normalized, master_entity_id in cur.fetchall():
        index.setdefault(alias_normalized, master_entity_id)

    c = MASTER_COLS
    cur.execute(f"SELECT {c['id']}, {c['name']} FROM {MASTER_TABLE} WHERE {c['status']} <> 'deprecated'")
    for master_id, name in cur.fetchall():
        index[normalize_name(name)] = master_id  # canonical name always wins

    return index


def register_alias(conn, master_entity_id: int, alias: str, alias_normalized: str, source: str) -> None:
    sql = f"""
        MERGE {_t('master_entity_alias')} AS target
        USING (SELECT ? AS master_entity_id, ? AS alias_normalized) AS src
        ON target.master_entity_id = src.master_entity_id AND target.alias_normalized = src.alias_normalized
        WHEN NOT MATCHED THEN
            INSERT (master_entity_id, alias, alias_normalized, source)
            VALUES (?, ?, ?, ?);
    """
    conn.cursor().execute(sql, master_entity_id, alias_normalized, master_entity_id, alias, alias_normalized, source)


# ---------------------------------------------------------------------------
# Master entity creation (Tavily auto-verified flow + Streamlit reviewer actions)
# ---------------------------------------------------------------------------
def create_master_entity(
    conn,
    name: str,
    entity_type: str,
    status: str,
    parent_vendor_id: Optional[int] = None,
    website: Optional[str] = None,
    description: Optional[str] = None,
    created_by: str = "pipeline",
) -> int:
    c = MASTER_COLS
    sql = f"""
        INSERT INTO {MASTER_TABLE}
            ({c['name']}, {c['type']}, {c['parent_vendor_id']}, {c['status']},
             {c['website']}, {c['description']}, {c['created_by']})
        OUTPUT INSERTED.{c['id']}
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    cur = conn.cursor()
    cur.execute(sql, name, entity_type, parent_vendor_id, status, website, description, created_by)
    new_id = cur.fetchone()[0]
    return int(new_id)


def create_provisional_master_entity(
    conn,
    name: str,
    entity_type: str,
    parent_vendor_id: Optional[int],
    website: Optional[str],
    description: Optional[str],
    created_by: str = "pipeline:tavily_auto",
) -> int:
    return create_master_entity(conn, name, entity_type, "provisional",
                                 parent_vendor_id, website, description, created_by)


def create_approved_master_entity(
    conn,
    name: str,
    entity_type: str,
    created_by: str,
    parent_vendor_id: Optional[int] = None,
    website: Optional[str] = None,
    description: Optional[str] = None,
) -> int:
    return create_master_entity(conn, name, entity_type, "approved",
                                 parent_vendor_id, website, description, created_by)


def search_master_entities(conn, query: str, limit: int = 15) -> list[dict[str, Any]]:
    """Search-as-you-type support for the Streamlit 'Merge into existing'
    action: matches against canonical names and registered aliases."""
    c = MASTER_COLS
    like = f"%{query}%"
    sql = f"""
        SELECT DISTINCT m.{c['id']} AS id, m.{c['name']} AS name, m.{c['type']} AS type
        FROM {MASTER_TABLE} m
        LEFT JOIN {_t('master_entity_alias')} a ON a.master_entity_id = m.{c['id']}
        WHERE m.{c['status']} <> 'deprecated' AND (m.{c['name']} LIKE ? OR a.alias LIKE ?)
        ORDER BY m.{c['name']}
    """
    cur = conn.cursor()
    cur.execute(f"SELECT TOP {int(limit)} id, name, type FROM ({sql}) AS sub", like, like)
    return [{"id": r[0], "name": r[1], "type": r[2]} for r in cur.fetchall()]


def promote_provisional_entity(conn, master_id: int) -> None:
    c = MASTER_COLS
    conn.cursor().execute(
        f"UPDATE {MASTER_TABLE} SET {c['status']} = 'approved' WHERE {c['id']} = ?", master_id
    )


def merge_master_entities(conn, losing_id: int, winning_id: int) -> None:
    c = MASTER_COLS
    conn.cursor().execute(
        f"UPDATE {MASTER_TABLE} SET {c['status']} = 'merged', {c['merged_into_id']} = ? WHERE {c['id']} = ?",
        winning_id, losing_id,
    )


# ---------------------------------------------------------------------------
# rejection_list
# ---------------------------------------------------------------------------
def is_rejected(conn, name_normalized: str) -> bool:
    cur = conn.cursor()
    cur.execute(f"SELECT 1 FROM {_t('rejection_list')} WHERE name_normalized = ?", name_normalized)
    return cur.fetchone() is not None


def add_rejection(conn, name_normalized: str, original_name: str, reason: str, rejected_by: str = "pipeline") -> None:
    sql = f"""
        MERGE {_t('rejection_list')} AS target
        USING (SELECT ? AS name_normalized) AS src
        ON target.name_normalized = src.name_normalized
        WHEN NOT MATCHED THEN
            INSERT (name_normalized, original_name, reason, rejected_by)
            VALUES (?, ?, ?, ?);
    """
    conn.cursor().execute(sql, name_normalized, name_normalized, original_name, reason, rejected_by)


# ---------------------------------------------------------------------------
# pipeline_run
# ---------------------------------------------------------------------------
def start_pipeline_run(conn) -> str:
    cur = conn.cursor()
    cur.execute(f"INSERT INTO {_t('pipeline_run')} DEFAULT VALUES; SELECT @@IDENTITY;")
    # pipeline_run_id is a server-generated UNIQUEIDENTIFIER (NEWID()); fetch it back.
    cur.execute(f"SELECT TOP 1 pipeline_run_id FROM {_t('pipeline_run')} ORDER BY started_at DESC")
    return str(cur.fetchone()[0])


def finish_pipeline_run(conn, pipeline_run_id: str, status: str, counters: dict[str, int], notes: str = "") -> None:
    set_clauses = ", ".join(f"{k} = ?" for k in counters)
    sql = f"""
        UPDATE {_t('pipeline_run')}
        SET status = ?, completed_at = SYSUTCDATETIME(), notes = ?, {set_clauses}
        WHERE pipeline_run_id = ?
    """
    conn.cursor().execute(sql, status, notes, *counters.values(), pipeline_run_id)


# ---------------------------------------------------------------------------
# correction_log
# ---------------------------------------------------------------------------
def insert_correction_log(conn, pipeline_run_id: str, call_id: str, surface_form: str,
                            corrected_name: str, correction_confidence: str, correction_rationale: str) -> None:
    sql = f"""
        INSERT INTO {_t('correction_log')}
            (pipeline_run_id, call_id, surface_form, corrected_name, correction_confidence, correction_rationale)
        VALUES (?, ?, ?, ?, ?, ?)
    """
    conn.cursor().execute(sql, pipeline_run_id, call_id, surface_form, corrected_name,
                           correction_confidence, correction_rationale)


# ---------------------------------------------------------------------------
# call_entity / call_entity_mention / call_entity_aspect
# ---------------------------------------------------------------------------
def insert_call_entity(conn, pipeline_run_id: str, call_id: str, entity: dict[str, Any]) -> int:
    sql = f"""
        INSERT INTO {_t('call_entity')}
            (pipeline_run_id, call_id, surface_form, corrected_name, correction_confidence,
             correction_rationale, entity_type, parent_vendor, relevance, relevance_rationale,
             sentiment_overall, context_summary, entity_id, resolution_tier, resolution_confidence,
             resolution_key_used, resolution_notes, evidence_verified)
        OUTPUT INSERTED.call_entity_id
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    cur = conn.cursor()
    cur.execute(
        sql,
        pipeline_run_id, call_id,
        entity["surface_form"], entity["corrected_name"], entity["correction_confidence"],
        entity["correction_rationale"], entity["entity_type"], entity.get("parent_vendor"),
        entity["relevance"], entity["relevance_rationale"], entity["sentiment_overall"],
        entity["context_summary"], entity.get("entity_id"), entity.get("resolution_tier", "unresolved"),
        entity.get("resolution_confidence"), entity.get("resolution_key_used"),
        entity.get("resolution_notes"), int(bool(entity.get("evidence_verified", False))),
    )
    return int(cur.fetchone()[0])


def insert_call_entity_mentions(conn, call_entity_id: int, mentions: list[dict[str, Any]]) -> None:
    sql = f"""
        INSERT INTO {_t('call_entity_mention')} (call_entity_id, quote, speaker, quote_verified)
        VALUES (?, ?, ?, ?)
    """
    cur = conn.cursor()
    for m in mentions:
        cur.execute(sql, call_entity_id, m["quote"], m["speaker"], int(bool(m.get("quote_verified", False))))


def insert_call_entity_aspects(conn, call_entity_id: int, aspects: list[dict[str, Any]]) -> None:
    sql = f"""
        INSERT INTO {_t('call_entity_aspect')} (call_entity_id, aspect, polarity, quote, quote_verified)
        VALUES (?, ?, ?, ?, ?)
    """
    cur = conn.cursor()
    for a in aspects:
        cur.execute(sql, call_entity_id, a["aspect"], a["polarity"], a["quote"],
                    int(bool(a.get("quote_verified", False))))


# ---------------------------------------------------------------------------
# review_queue
# ---------------------------------------------------------------------------
def insert_review_queue_item(conn, pipeline_run_id: str, call_entity_id: Optional[int],
                               reason: str, evidence: dict[str, Any]) -> int:
    sql = f"""
        INSERT INTO {_t('review_queue')} (pipeline_run_id, call_entity_id, reason, evidence)
        OUTPUT INSERTED.review_queue_id
        VALUES (?, ?, ?, ?)
    """
    cur = conn.cursor()
    cur.execute(sql, pipeline_run_id, call_entity_id, reason, json.dumps(evidence))
    return int(cur.fetchone()[0])


def fetch_review_queue(conn, reason: str, status: str = "open") -> list[dict[str, Any]]:
    sql = f"""
        SELECT review_queue_id, call_entity_id, reason, evidence, status, reviewer, action, created_at
        FROM {_t('review_queue')}
        WHERE reason = ? AND status = ?
        ORDER BY created_at ASC
    """
    cur = conn.cursor()
    cur.execute(sql, reason, status)
    cols = ["review_queue_id", "call_entity_id", "reason", "evidence", "status", "reviewer", "action", "created_at"]
    results = []
    for row in cur.fetchall():
        d = dict(zip(cols, row))
        d["evidence"] = json.loads(d["evidence"]) if d["evidence"] else {}
        results.append(d)
    return results


def resolve_review_queue_item(conn, review_queue_id: int, reviewer: str, action: str,
                                action_notes: str = "", status: str = "resolved") -> None:
    """`status` defaults to 'resolved'; pass status='open' for the "Defer"
    action so the item stays in its queue but the audit trail (reviewer,
    action, timestamp) still records who deferred it and when."""
    resolved_at_clause = "resolved_at = SYSUTCDATETIME()" if status == "resolved" else "resolved_at = resolved_at"
    sql = f"""
        UPDATE {_t('review_queue')}
        SET status = ?, reviewer = ?, action = ?, action_notes = ?, {resolved_at_clause}
        WHERE review_queue_id = ?
    """
    conn.cursor().execute(sql, status, reviewer, action, action_notes, review_queue_id)


def update_call_entity_resolution(
    conn,
    call_entity_id: int,
    entity_id: Optional[int],
    resolution_tier: str,
    resolution_confidence: Optional[str],
    resolution_key_used: Optional[str],
    resolution_notes: Optional[str],
) -> None:
    """Used after the Tavily unknown-entity flow resolves (or drops) an
    entity that was unresolved after Tiers 1-3, to backfill the call_entity
    row created earlier in the run."""
    sql = f"""
        UPDATE {_t('call_entity')}
        SET entity_id = ?, resolution_tier = ?, resolution_confidence = ?,
            resolution_key_used = ?, resolution_notes = ?
        WHERE call_entity_id = ?
    """
    conn.cursor().execute(sql, entity_id, resolution_tier, resolution_confidence,
                           resolution_key_used, resolution_notes, call_entity_id)


def fetch_call_entity(conn, call_entity_id: int) -> Optional[dict[str, Any]]:
    cur = conn.cursor()
    cur.execute(f"SELECT * FROM {_t('call_entity')} WHERE call_entity_id = ?", call_entity_id)
    row = cur.fetchone()
    if row is None:
        return None
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, row))
