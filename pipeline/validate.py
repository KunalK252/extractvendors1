"""
Schema validation and the hallucination guard: deterministic verbatim quote
verification.

Every entity the extraction model returns must carry 1-3 quotes that
actually appear in the transcript. This module checks that mechanically
(no LLM involved) so a fabricated or paraphrased quote cannot slip through
just because the model was confident. Entities with zero verified quotes
are routed to the review queue as `evidence_failed` rather than silently
resolved and written to the master pipeline output.
"""
from __future__ import annotations

import re
import unicodedata

import config

# Smart-quote / typographic-punctuation variants normalized to their plain
# ASCII equivalents before substring matching.
_QUOTE_TRANSLATION = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "′": "'", "‵": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "″": '"', "‶": '"',
    "–": "-", "—": "-",  # en/em dash -> hyphen
    " ": " ",  # non-breaking space
})


def normalize_for_match(text: str) -> str:
    """Lowercase, normalize unicode, collapse whitespace, and fold
    smart-quote/dash variants so verbatim matching is robust to
    transcription/rendering differences that aren't actual paraphrasing."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_QUOTE_TRANSLATION)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def quote_appears_verbatim(quote: str, transcript_text: str) -> bool:
    if not quote or not quote.strip():
        return False
    return normalize_for_match(quote) in normalize_for_match(transcript_text)


# ---------------------------------------------------------------------------
# Structural schema validation (belt-and-suspenders on top of the strict
# JSON-schema response_format -- catches anything the model still gets
# wrong, e.g. an aspect enum value with different casing).
# ---------------------------------------------------------------------------
def validate_entity_shape(entity: dict) -> list[str]:
    errors = []

    def require_enum(field: str, allowed: list[str]):
        val = entity.get(field)
        if val not in allowed:
            errors.append(f"{field}={val!r} not in {allowed}")

    require_enum("correction_confidence", config.CORRECTION_CONFIDENCE_ENUM)
    require_enum("entity_type", config.ENTITY_TYPE_ENUM)
    require_enum("relevance", config.RELEVANCE_ENUM)
    require_enum("sentiment_overall", config.SENTIMENT_ENUM)

    for field in ("surface_form", "corrected_name", "correction_rationale",
                  "relevance_rationale", "context_summary"):
        if not entity.get(field, "").strip():
            errors.append(f"{field} is empty")

    mentions = entity.get("mentions") or []
    if not (config.MIN_MENTIONS_PER_ENTITY <= len(mentions) <= config.MAX_MENTIONS_PER_ENTITY):
        errors.append(f"mentions has {len(mentions)} items, expected {config.MIN_MENTIONS_PER_ENTITY}-{config.MAX_MENTIONS_PER_ENTITY}")
    for m in mentions:
        if not m.get("quote", "").strip() or not m.get("speaker", "").strip():
            errors.append("mention missing quote or speaker")

    for a in entity.get("sentiment_aspects") or []:
        if a.get("aspect") not in config.ASPECT_ENUM:
            errors.append(f"sentiment_aspects.aspect={a.get('aspect')!r} not in enum")
        if a.get("polarity") not in config.ASPECT_POLARITY_ENUM:
            errors.append(f"sentiment_aspects.polarity={a.get('polarity')!r} not in enum")
        if not a.get("quote", "").strip():
            errors.append("sentiment_aspects entry missing quote")

    return errors


# ---------------------------------------------------------------------------
# Evidence verification
# ---------------------------------------------------------------------------
def verify_entity_evidence(entity: dict, transcript_text: str) -> dict:
    """Mutates a copy of `entity` in place: tags each mention/aspect quote
    with `quote_verified`, and sets top-level `evidence_verified` = True iff
    at least one mention quote verified verbatim. Aspect quotes are checked
    too but do not by themselves satisfy the evidence gate -- an entity
    needs a verified *mention*, per the spec's evidence-grounding rule."""
    entity = dict(entity)

    mentions = []
    any_verified = False
    for m in entity.get("mentions", []):
        verified = quote_appears_verbatim(m["quote"], transcript_text)
        any_verified = any_verified or verified
        mentions.append({**m, "quote_verified": verified})
    entity["mentions"] = mentions

    aspects = []
    for a in entity.get("sentiment_aspects", []):
        verified = quote_appears_verbatim(a["quote"], transcript_text)
        aspects.append({**a, "quote_verified": verified})
    entity["sentiment_aspects"] = aspects

    entity["evidence_verified"] = any_verified
    return entity


def validate_and_verify(entities: list[dict], transcript_text: str) -> tuple[list[dict], dict[int, list[str]]]:
    """Returns (processed_entities, shape_errors_by_index). Entities with
    shape errors are still returned (best-effort) so they can be routed to
    review rather than silently dropped, but callers should treat
    shape_errors as a signal to queue for review regardless of evidence
    verification outcome."""
    processed = []
    shape_errors: dict[int, list[str]] = {}
    for i, entity in enumerate(entities):
        errors = validate_entity_shape(entity)
        if errors:
            shape_errors[i] = errors
        processed.append(verify_entity_evidence(entity, transcript_text))
    return processed, shape_errors
