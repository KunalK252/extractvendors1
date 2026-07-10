"""
Embedding generation and brute-force cosine similarity for Tier-2 entity
resolution.

At ~10,000 master rows there is no vector DB: embeddings are generated with
text-embedding-3-small, stored as JSON text in a SQL Server column
(MASTER_COLS['embedding']), and loaded into memory as a single NumPy matrix
for brute-force cosine similarity at resolution time. A nightly delta job
(`embed_master_delta`) only re-embeds rows where that column is NULL --
new/updated master rows -- rather than re-embedding all 10K rows every run.
"""
from __future__ import annotations

import logging

import numpy as np
from openai import OpenAI

import config
from pipeline import db

logger = logging.getLogger(__name__)


def _client() -> OpenAI:
    return OpenAI(api_key=config.OPENAI_API_KEY)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batches all texts into a single embeddings API call (the endpoint
    natively accepts a list of inputs)."""
    if not texts:
        return []
    client = _client()
    response = client.embeddings.create(model=config.MODEL_EMBEDDING, input=texts)
    return [item.embedding for item in response.data]


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]


def embed_master_delta(conn) -> int:
    """Nightly delta job: embed only master rows with a NULL embedding
    column. Returns the number of rows embedded."""
    pending = db.fetch_rows_with_null_embedding(conn)
    if not pending:
        return 0
    ids = [p[0] for p in pending]
    names = [p[1] for p in pending]
    vectors = embed_texts(names)
    for master_id, vector in zip(ids, vectors):
        db.update_master_embedding(conn, master_id, vector)
    logger.info("Embedded %d master rows with previously-NULL embeddings.", len(ids))
    return len(ids)


# ---------------------------------------------------------------------------
# Brute-force cosine similarity
# ---------------------------------------------------------------------------
def cosine_top_matches(
    query_vector: list[float],
    ids: list[int],
    normalized_matrix: np.ndarray,
    top_k: int = config.TIER3_MAX_CANDIDATES,
) -> list[tuple[int, float]]:
    """`normalized_matrix` rows must already be L2-normalized (see
    pipeline.db.build_embedding_matrix). Returns up to top_k (id, score)
    pairs sorted by descending cosine similarity, filtered at
    EMBED_CANDIDATE_MIN."""
    if normalized_matrix.shape[0] == 0:
        return []
    q = np.asarray(query_vector, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return []
    q = q / q_norm
    scores = normalized_matrix @ q  # cosine similarity since both sides are L2-normalized
    candidate_idx = np.where(scores >= config.EMBED_CANDIDATE_MIN)[0]
    if candidate_idx.size == 0:
        return []
    ranked = candidate_idx[np.argsort(-scores[candidate_idx])][:top_k]
    return [(ids[i], float(scores[i])) for i in ranked]
