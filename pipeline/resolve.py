"""
Three-tier entity resolution against the existing master vendor/product
table.

Tier 1: normalized exact match against an alias index (master canonical
        names + master_entity_alias table).
Tier 2: RapidFuzz token_sort_ratio + brute-force embedding cosine
        similarity, with auto-accept thresholds and a margin requirement.
Tier 3: gpt-4.1-mini adjudication over the surviving candidates.

Per spec, resolution is run for BOTH the surface_form and the
corrected_name (whichever wasn't chosen as the primary resolution key), and
if they resolve to two different master entities, the entity is queued for
review as a `resolution_conflict` -- this is the safety net that catches a
bad ASR correction that happened to collide with a real, different master
row.

Entities that don't resolve at any tier (low/no_match at Tier 3, or zero
Tier-1/2 candidates at all) fall through to pipeline/verify_unknown.py's
Tavily flow.
"""
from __future__ import annotations

import json
import logging
import random
import re
import string
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from openai import OpenAI
from rapidfuzz import fuzz

import config
from pipeline import db, embeddings

logger = logging.getLogger(__name__)

_ADJUDICATION_PROMPT = (config.PROMPTS_DIR / "adjudication.txt").read_text(encoding="utf-8")

_ADJUDICATION_SCHEMA = {
    "name": "tier3_adjudication",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "matched_id": {"type": ["integer", "null"]},
            "confidence": {"type": "string", "enum": ["high", "medium", "low", "no_match"]},
            "rationale": {"type": "string"},
        },
        "required": ["matched_id", "confidence", "rationale"],
        "additionalProperties": False,
    },
}


def _client() -> OpenAI:
    return OpenAI(api_key=config.OPENAI_API_KEY)


# ---------------------------------------------------------------------------
# Name normalization (shared with pipeline/db.py's alias index builder)
# ---------------------------------------------------------------------------
_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")


def normalize_name(name: str) -> str:
    """Lowercase, strip punctuation, strip trailing legal-entity suffixes
    (inc/corp/ltd/llc/technologies/...). Used as the Tier-1 lookup key and
    as the basis for Tier-2 fuzzy comparison."""
    text = name.lower().strip()
    text = _PUNCT_RE.sub(" ", text)
    tokens = [t for t in text.split() if t]
    while tokens and tokens[-1] in config.LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def get_resolution_key(entity: dict) -> str:
    if entity["correction_confidence"] in ("medium", "high"):
        return entity["corrected_name"]
    return entity["surface_form"]


def get_secondary_key(entity: dict) -> str:
    primary = get_resolution_key(entity)
    return entity["surface_form"] if primary == entity["corrected_name"] else entity["corrected_name"]


# ---------------------------------------------------------------------------
# Candidate model
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    master_id: int
    name: str
    type: str
    description: Optional[str] = None
    fuzzy_score: Optional[float] = None   # 0-100
    cosine_score: Optional[float] = None  # 0-1


@dataclass
class ResolutionContext:
    alias_index: dict[str, int]
    master_rows: list[db.MasterRow]
    master_rows_by_id: dict[int, db.MasterRow]
    embedding_ids: list[int]
    embedding_matrix: np.ndarray


@dataclass
class EntityContext:
    entity_type: str
    parent_vendor: Optional[str]
    context_summary: str
    best_quote: str


@dataclass
class ResolutionResult:
    entity_id: Optional[int]
    tier: str  # 't1' | 't2' | 't3' | 'unresolved'
    confidence: Optional[str]
    key_used: str
    notes: str
    candidates: list[Candidate] = field(default_factory=list)
    sampled_for_review: bool = False


def build_resolution_context(conn) -> ResolutionContext:
    alias_index = db.fetch_alias_index(conn)
    master_rows = db.fetch_master_rows(conn)
    master_rows_by_id = {r.id: r for r in master_rows}
    embedding_ids, embedding_matrix = db.build_embedding_matrix(master_rows)
    return ResolutionContext(
        alias_index=alias_index,
        master_rows=master_rows,
        master_rows_by_id=master_rows_by_id,
        embedding_ids=embedding_ids,
        embedding_matrix=embedding_matrix,
    )


# ---------------------------------------------------------------------------
# Tier 2 helpers
# ---------------------------------------------------------------------------
def fuzzy_candidates(name: str, master_rows: list[db.MasterRow]) -> list[Candidate]:
    norm_name = normalize_name(name)
    out = []
    for row in master_rows:
        score = fuzz.token_sort_ratio(norm_name, normalize_name(row.name))
        if score >= config.FUZZY_CANDIDATE_MIN:
            out.append(Candidate(master_id=row.id, name=row.name, type=row.type,
                                  description=row.description, fuzzy_score=score))
    out.sort(key=lambda c: c.fuzzy_score, reverse=True)
    return out


def embedding_candidate_list(name: str, ctx: ResolutionContext) -> list[Candidate]:
    if ctx.embedding_matrix.shape[0] == 0:
        return []
    vector = embeddings.embed_text(name)
    matches = embeddings.cosine_top_matches(vector, ctx.embedding_ids, ctx.embedding_matrix)
    out = []
    for master_id, score in matches:
        row = ctx.master_rows_by_id.get(master_id)
        if row is None:
            continue
        out.append(Candidate(master_id=master_id, name=row.name, type=row.type,
                              description=row.description, cosine_score=score))
    return out


def merge_candidates(fuzzy: list[Candidate], embed: list[Candidate]) -> dict[int, Candidate]:
    merged: dict[int, Candidate] = {}
    for c in fuzzy:
        merged[c.master_id] = c
    for c in embed:
        if c.master_id in merged:
            merged[c.master_id].cosine_score = c.cosine_score
        else:
            merged[c.master_id] = c
    return merged


def _margin_ok(sorted_scores: list[float], min_score: float, margin: float) -> bool:
    if not sorted_scores or sorted_scores[0] < min_score:
        return False
    if len(sorted_scores) == 1:
        return True
    return (sorted_scores[0] - sorted_scores[1]) >= margin


def tier2_autoaccept(merged: dict[int, Candidate]) -> Optional[int]:
    fuzzy_sorted = sorted((c for c in merged.values() if c.fuzzy_score is not None),
                          key=lambda c: c.fuzzy_score, reverse=True)
    if fuzzy_sorted:
        scores = [c.fuzzy_score for c in fuzzy_sorted]
        if _margin_ok(scores, config.FUZZY_AUTOACCEPT_MIN, config.FUZZY_AUTOACCEPT_MARGIN):
            return fuzzy_sorted[0].master_id

    cosine_sorted = sorted((c for c in merged.values() if c.cosine_score is not None),
                           key=lambda c: c.cosine_score, reverse=True)
    if cosine_sorted:
        scores = [c.cosine_score for c in cosine_sorted]
        if _margin_ok(scores, config.EMBED_AUTOACCEPT_MIN, config.EMBED_AUTOACCEPT_MARGIN):
            return cosine_sorted[0].master_id

    return None


def top_candidates(merged: dict[int, Candidate], limit: int = config.TIER3_MAX_CANDIDATES) -> list[Candidate]:
    def score(c: Candidate) -> float:
        f = (c.fuzzy_score or 0) / 100.0
        e = c.cosine_score or 0
        return max(f, e)
    return sorted(merged.values(), key=score, reverse=True)[:limit]


# ---------------------------------------------------------------------------
# Tier 3: LLM adjudication
# ---------------------------------------------------------------------------
def adjudicate_tier3(name: str, entity_ctx: EntityContext, candidates: list[Candidate]) -> dict:
    payload = {
        "entity_name": name,
        "entity_type": entity_ctx.entity_type,
        "parent_vendor": entity_ctx.parent_vendor,
        "context_summary": entity_ctx.context_summary,
        "best_quote": entity_ctx.best_quote,
        "candidates": [
            {"id": c.master_id, "name": c.name, "type": c.type, "description": c.description}
            for c in candidates
        ],
    }
    client = _client()
    response = client.chat.completions.create(
        model=config.MODEL_ADJUDICATION,
        temperature=config.ADJUDICATION_TEMPERATURE,
        messages=[
            {"role": "system", "content": _ADJUDICATION_PROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ],
        response_format={"type": "json_schema", "json_schema": _ADJUDICATION_SCHEMA},
    )
    return json.loads(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Single-name resolution (used for both surface_form and corrected_name)
# ---------------------------------------------------------------------------
def resolve_name(name: str, entity_ctx: EntityContext, ctx: ResolutionContext) -> ResolutionResult:
    # Tier 1
    t1_id = ctx.alias_index.get(normalize_name(name))
    if t1_id is not None:
        return ResolutionResult(entity_id=t1_id, tier="t1", confidence="high",
                                 key_used=name, notes="normalized exact alias match")

    # Tier 2
    fuzzy = fuzzy_candidates(name, ctx.master_rows)
    embed = embedding_candidate_list(name, ctx)
    merged = merge_candidates(fuzzy, embed)

    autoaccept_id = tier2_autoaccept(merged)
    if autoaccept_id is not None:
        return ResolutionResult(entity_id=autoaccept_id, tier="t2", confidence="high",
                                 key_used=name, notes="tier2 auto-accept (fuzzy/embedding margin)",
                                 candidates=list(merged.values()))

    candidates = top_candidates(merged)
    if not candidates:
        return ResolutionResult(entity_id=None, tier="unresolved", confidence=None,
                                 key_used=name, notes="no tier1/tier2 candidates above threshold")

    # Tier 3
    verdict = adjudicate_tier3(name, entity_ctx, candidates)
    confidence = verdict["confidence"]
    matched_id = verdict.get("matched_id")
    rationale = verdict.get("rationale", "")

    if confidence == "high" and matched_id is not None:
        return ResolutionResult(entity_id=matched_id, tier="t3", confidence="high",
                                 key_used=name, notes=rationale, candidates=candidates)

    if confidence == "medium" and matched_id is not None:
        # 🔴 PLUGIN (7): optional sampling of medium-confidence Tier-3 accepts
        # for human spot-checking. Currently this only flags
        # `sampled_for_review=True` on the result -- decide how sampled
        # items should actually surface to reviewers (e.g. add a
        # 'tier3_sample' reason to review_queue.reason and the Streamlit
        # sidebar, or write to a separate audit table/log) and wire that
        # decision in here. Set TIER3_MEDIUM_CONFIDENCE_SAMPLE_RATE to 0.0
        # in config.py to disable sampling entirely.
        sampled = random.random() < config.TIER3_MEDIUM_CONFIDENCE_SAMPLE_RATE
        return ResolutionResult(entity_id=matched_id, tier="t3", confidence="medium",
                                 key_used=name, notes=rationale, candidates=candidates,
                                 sampled_for_review=sampled)

    # low / no_match
    return ResolutionResult(entity_id=None, tier="unresolved", confidence=confidence,
                             key_used=name, notes=rationale, candidates=candidates)


# ---------------------------------------------------------------------------
# Entity-level resolution: primary + secondary form, conflict detection
# ---------------------------------------------------------------------------
@dataclass
class EntityResolution:
    primary_key: str
    secondary_key: str
    primary_result: ResolutionResult
    secondary_result: Optional[ResolutionResult]
    conflict: bool


def resolve_entity(entity: dict, ctx: ResolutionContext) -> EntityResolution:
    entity_ctx = EntityContext(
        entity_type=entity["entity_type"],
        parent_vendor=entity.get("parent_vendor"),
        context_summary=entity["context_summary"],
        best_quote=(entity["mentions"][0]["quote"] if entity.get("mentions") else ""),
    )

    primary_key = get_resolution_key(entity)
    secondary_key = get_secondary_key(entity)

    primary_result = resolve_name(primary_key, entity_ctx, ctx)

    secondary_result = None
    conflict = False
    if secondary_key.strip().lower() != primary_key.strip().lower():
        secondary_result = resolve_name(secondary_key, entity_ctx, ctx)
        if (primary_result.entity_id is not None
                and secondary_result.entity_id is not None
                and primary_result.entity_id != secondary_result.entity_id):
            conflict = True

    return EntityResolution(
        primary_key=primary_key,
        secondary_key=secondary_key,
        primary_result=primary_result,
        secondary_result=secondary_result,
        conflict=conflict,
    )
