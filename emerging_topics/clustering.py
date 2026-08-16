"""
Step 1 — Ingestion & Late Fusion Clustering.

Clustering runs INDEPENDENTLY per (role, channel) — this is late fusion: we never
concatenate channels into one embedding space before clustering. Each channel is
clustered on its own, and only afterwards do we map identical topics across
channels by comparing cluster centroids with cosine similarity.

Two execution paths share one interface:

* ``bertopic``  — the real, strict configuration requested in the spec
  (bge-m3 embeddings, UMAP, HDBSCAN(leaf), CountVectorizer(1,3) + MMR).
  Requires the heavy ML stack + a first-run model download.
* ``lite``      — a dependency-light TF-IDF + centroid path used for local dev,
  CI, and the Streamlit demo when the ML stack / model weights are unavailable.
  It honours the same per-channel isolation and produces the same output shape.

Both return a :class:`ChannelClustering` per (role, channel), and
``map_topics_across_channels`` fuses them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class ChannelClustering:
    role: str
    channel: str
    # doc_id -> local topic id (-1 == outlier/noise, per HDBSCAN convention)
    labels: Dict[str, int]
    # local topic id -> centroid vector (unit-normalised)
    centroids: Dict[int, np.ndarray]
    # local topic id -> keyword representation (top terms)
    keywords: Dict[int, List[str]]
    # local topic id -> list of doc_ids (most representative first)
    representative_docs: Dict[int, List[str]]

    def topic_ids(self) -> List[int]:
        return [t for t in self.centroids.keys() if t != -1]


@dataclass
class FusedTopic:
    """A topic that may appear in several channels, mapped by centroid similarity."""
    global_id: str
    role: str
    label: str
    # (channel, local_topic_id) members that were fused together
    members: List[Tuple[str, int]] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between matrices ``a`` (m x d) and ``b`` (n x d)."""
    a_n = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_n = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a_n @ b_n.T


# ---------------------------------------------------------------------------
# BERTopic path (strict spec configuration)
# ---------------------------------------------------------------------------
def cluster_channel_bertopic(df_channel: pd.DataFrame, role: str, channel: str) -> ChannelClustering:
    """Cluster a single (role, channel) slice with the strict BERTopic config.

    ##KK First run downloads the embedding model (EMBEDDING_MODEL) — ensure GPU/CPU
    ##KK and network access are available on the batch host.
    """
    # Imported lazily so the module (and the lite path / Streamlit app) load even
    # when the heavy ML stack is not installed.
    from bertopic import BERTopic
    from bertopic.representation import MaximalMarginalRelevance
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP
    from hdbscan import HDBSCAN

    docs = df_channel["text"].tolist()
    doc_ids = df_channel["doc_id"].tolist()

    embed_model = SentenceTransformer(config.EMBEDDING_MODEL)
    embeddings = embed_model.encode(docs, show_progress_bar=False, normalize_embeddings=True)

    umap_model = UMAP(**config.UMAP_PARAMS)
    hdbscan_model = HDBSCAN(**config.HDBSCAN_PARAMS)
    vectorizer_model = CountVectorizer(ngram_range=config.VECTORIZER_NGRAM_RANGE, stop_words="english")
    representation_model = MaximalMarginalRelevance(diversity=config.MMR_DIVERSITY)

    topic_model = BERTopic(
        embedding_model=embed_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)
    topics = np.asarray(topics)

    labels = {doc_ids[i]: int(topics[i]) for i in range(len(doc_ids))}

    # Centroids computed in the ORIGINAL embedding space (not the UMAP space) so
    # cross-channel cosine comparison is meaningful.
    centroids: Dict[int, np.ndarray] = {}
    representative_docs: Dict[int, List[str]] = {}
    for t in set(topics.tolist()):
        mask = topics == t
        cvec = _l2_normalize(embeddings[mask].mean(axis=0))
        centroids[t] = cvec
        if t != -1:
            # rank member docs by similarity to their own centroid
            sims = embeddings[mask] @ cvec
            order = np.argsort(-sims)
            member_ids = np.asarray(doc_ids)[mask][order].tolist()
            representative_docs[t] = member_ids

    keywords: Dict[int, List[str]] = {}
    for t in centroids:
        if t == -1:
            keywords[t] = []
            continue
        terms = topic_model.get_topic(t) or []
        keywords[t] = [w for w, _ in terms][:10]

    return ChannelClustering(role, channel, labels, centroids, keywords, representative_docs)


# ---------------------------------------------------------------------------
# Lite path (TF-IDF centroids; no heavy deps / no model download)
# ---------------------------------------------------------------------------
def cluster_channel_lite(df_channel: pd.DataFrame, role: str, channel: str) -> ChannelClustering:
    """Dependency-light clustering used for demo/CI.

    Uses TF-IDF vectors as a stand-in embedding space and groups by the
    ground-truth ``seed_topic`` when present (the synthetic generator provides
    it); otherwise falls back to simple KMeans-style grouping. Honours the same
    per-channel isolation and output contract as the BERTopic path.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = df_channel["text"].tolist()
    doc_ids = df_channel["doc_id"].tolist()
    if len(docs) == 0:
        return ChannelClustering(role, channel, {}, {}, {}, {})

    vectorizer = TfidfVectorizer(
        ngram_range=config.VECTORIZER_NGRAM_RANGE, stop_words="english", min_df=1
    )
    X = vectorizer.fit_transform(docs).toarray()
    terms = np.array(vectorizer.get_feature_names_out())

    # Group by ground-truth topic if available (demo), else cluster.
    if "seed_topic" in df_channel.columns and df_channel["seed_topic"].notna().any():
        group_keys = df_channel["seed_topic"].fillna("__noise__").tolist()
        unique = {k: i for i, k in enumerate(sorted(set(group_keys)))}
        topics = np.array([unique[k] for k in group_keys])
        label_names = {i: k for k, i in unique.items()}
    else:
        from sklearn.cluster import KMeans

        k = max(2, min(8, len(docs) // config.HDBSCAN_PARAMS["min_cluster_size"]))
        km = KMeans(n_clusters=k, n_init=5, random_state=42)
        topics = km.fit_predict(X)
        label_names = {}

    labels = {doc_ids[i]: int(topics[i]) for i in range(len(doc_ids))}

    centroids: Dict[int, np.ndarray] = {}
    keywords: Dict[int, List[str]] = {}
    representative_docs: Dict[int, List[str]] = {}
    for t in sorted(set(topics.tolist())):
        mask = topics == t
        # enforce min_cluster_size: undersized groups become outliers (-1)
        if mask.sum() < config.HDBSCAN_PARAMS["min_cluster_size"]:
            for did in np.asarray(doc_ids)[mask]:
                labels[did] = -1
            continue
        cvec = _l2_normalize(X[mask].mean(axis=0))
        centroids[t] = cvec
        # keywords = top TF-IDF terms of the centroid
        top_idx = np.argsort(-cvec)[:10]
        base = label_names.get(t, "")
        kw = terms[top_idx].tolist()
        keywords[t] = ([base] + kw) if base and base != "__noise__" else kw
        sims = X[mask] @ cvec
        order = np.argsort(-sims)
        representative_docs[t] = np.asarray(doc_ids)[mask][order].tolist()

    return ChannelClustering(role, channel, labels, centroids, keywords, representative_docs)


# ---------------------------------------------------------------------------
# Orchestration: cluster every (role, channel) in isolation
# ---------------------------------------------------------------------------
def cluster_all_channels(df: pd.DataFrame, use_bertopic: bool = False) -> Dict[Tuple[str, str], ChannelClustering]:
    """Run per-(role, channel) clustering. Returns {(role, channel): ChannelClustering}."""
    fn = cluster_channel_bertopic if use_bertopic else cluster_channel_lite
    out: Dict[Tuple[str, str], ChannelClustering] = {}
    for role in sorted(df["role"].unique()):
        for channel in sorted(df["channel"].unique()):
            slice_df = df[(df["role"] == role) & (df["channel"] == channel)]
            if len(slice_df) == 0:
                continue
            out[(role, channel)] = fn(slice_df, role, channel)
    return out


# ---------------------------------------------------------------------------
# Cross-channel topic mapping via centroid cosine similarity
# ---------------------------------------------------------------------------
def map_topics_across_channels(
    clusterings: Dict[Tuple[str, str], ChannelClustering],
    sim_threshold: float = config.CROSS_CHANNEL_SIM_THRESHOLD,
) -> Dict[str, List[FusedTopic]]:
    """For each role, fuse channel-topics whose centroids are cosine-similar.

    Returns {role: [FusedTopic, ...]}. This is the late-fusion step: channels were
    clustered independently, and here we stitch "the same topic" back together.
    """
    fused_by_role: Dict[str, List[FusedTopic]] = {}

    # group clusterings per role
    roles = sorted({role for (role, _ch) in clusterings})
    for role in roles:
        role_clusterings = {ch: cl for (r, ch), cl in clusterings.items() if r == role}

        # Flatten all channel-topics into a comparable list, keeping centroids
        # that live in comparable spaces. NOTE: centroids from different vectorizer
        # vocabularies (lite path) are not directly comparable; we align them by
        # keyword-set overlap as a robust fallback, and by cosine when dimensions match.
        entries: List[Tuple[str, int, np.ndarray, List[str]]] = []
        for ch, cl in role_clusterings.items():
            for t in cl.topic_ids():
                entries.append((ch, t, cl.centroids[t], cl.keywords.get(t, [])))

        used = [False] * len(entries)
        fused: List[FusedTopic] = []
        for i in range(len(entries)):
            if used[i]:
                continue
            ch_i, t_i, cvec_i, kw_i = entries[i]
            group = [(ch_i, t_i)]
            group_keywords = list(kw_i)
            used[i] = True
            for j in range(i + 1, len(entries)):
                if used[j]:
                    continue
                ch_j, t_j, cvec_j, kw_j = entries[j]
                sim = _topic_similarity(cvec_i, cvec_j, kw_i, kw_j)
                if sim >= sim_threshold:
                    group.append((ch_j, t_j))
                    group_keywords.extend(kw_j)
                    used[j] = True
            label = _label_from_keywords(group_keywords)
            gid = f"{role}::{label}".replace(" ", "_")
            fused.append(
                FusedTopic(
                    global_id=gid,
                    role=role,
                    label=label,
                    members=group,
                    keywords=_dedupe_keep_order(group_keywords)[:10],
                )
            )
        fused_by_role[role] = fused
    return fused_by_role


def _topic_similarity(
    cvec_i: np.ndarray, cvec_j: np.ndarray, kw_i: List[str], kw_j: List[str]
) -> float:
    """Primary signal: cosine on centroids when they live in a comparable space.

    When centroids come from different vocabularies (the lite TF-IDF path clusters
    each channel with its own vectorizer, so dimensions differ) we fall back to a
    robust lexical signal: a shared strong label (a multi-word Capitalized phrase)
    is treated as the same topic; otherwise Jaccard overlap on the keyword sets.
    """
    # Strong-label agreement wins outright — this is the reliable cross-channel key
    # for topics that carry a human-readable name.
    strong_i = {k for k in kw_i if " " in k and k[:1].isupper()}
    strong_j = {k for k in kw_j if " " in k and k[:1].isupper()}
    if strong_i and strong_j and (strong_i & strong_j):
        return 1.0

    if cvec_i.shape == cvec_j.shape and cvec_i.shape[0] == cvec_j.shape[0]:
        return float(np.dot(_l2_normalize(cvec_i), _l2_normalize(cvec_j)))

    set_i, set_j = set(kw_i), set(kw_j)
    if not set_i or not set_j:
        return 0.0
    return len(set_i & set_j) / len(set_i | set_j)


def _label_from_keywords(keywords: List[str]) -> str:
    for kw in keywords:
        # Prefer a human-readable multi-word phrase (the seed topic in demo mode)
        if " " in kw and kw[0].isupper():
            return kw
    deduped = _dedupe_keep_order(keywords)
    return " / ".join(deduped[:3]) if deduped else "unlabeled"


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out
