"""
Tavily web-search verification flow for entities that fell through all
three resolution tiers unresolved.

SECURITY INVARIANT: only an entity NAME and a generic coverage-area keyword
(config.COVERAGE_AREA_TAVILY_KEYWORDS) may ever be sent to Tavily. No
transcript text, client names, or call metadata is allowed in the search
query or in any value passed to the Tavily client. `_build_query()` is the
single choke point that constructs the outbound query string -- it accepts
only the two plain, short strings (name, coverage_keyword) and validates
them, specifically to prevent a future caller from accidentally routing
transcript content through this path.

Flow: dedupe the night's unresolved-entity names -> skip anything in
rejection_list -> Tavily search -> gpt-4.1-mini judge -> route:
  verified + high confidence  -> auto-provision a `provisional` master row,
                                  register aliases, queue `provisional_confirm`
  not_found + incidental      -> drop (no master row, no review item)
  everything else             -> queue `new_entity` for human review
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from openai import OpenAI
from tavily import TavilyClient

import config
from pipeline import db
from pipeline.resolve import normalize_name

logger = logging.getLogger(__name__)

_TAVILY_JUDGE_PROMPT = (config.PROMPTS_DIR / "tavily_judge.txt").read_text(encoding="utf-8")

_TAVILY_JUDGE_SCHEMA = {
    "name": "tavily_judge",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["verified", "not_found", "ambiguous"]},
            "canonical_name": {"type": ["string", "null"]},
            "entity_type": {"type": ["string", "null"], "enum": ["vendor", "product", None]},
            "parent_vendor": {"type": ["string", "null"]},
            "website": {"type": ["string", "null"]},
            "known_aliases": {"type": "array", "items": {"type": "string"}},
            "description": {"type": ["string", "null"]},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "rationale": {"type": "string"},
        },
        "required": [
            "verdict", "canonical_name", "entity_type", "parent_vendor", "website",
            "known_aliases", "description", "confidence", "rationale",
        ],
        "additionalProperties": False,
    },
}

# Real vendor/product names are short. A name this long almost certainly
# means a transcript fragment leaked into the resolution key upstream --
# refuse to search rather than risk sending call content to a third party.
_MAX_SEARCHABLE_NAME_LEN = 100


def _client() -> OpenAI:
    return OpenAI(api_key=config.OPENAI_API_KEY)


def _build_query(name: str, coverage_keyword: str) -> str:
    for value, label in ((name, "name"), (coverage_keyword, "coverage_keyword")):
        if not value or not value.strip():
            raise ValueError(f"Tavily query {label} must not be empty")
        if len(value) > _MAX_SEARCHABLE_NAME_LEN:
            raise ValueError(
                f"Tavily query {label} exceeds {_MAX_SEARCHABLE_NAME_LEN} chars "
                "-- refusing to search (possible transcript-content leak)"
            )
        if "\n" in value:
            raise ValueError(f"Tavily query {label} contains a newline -- refusing to search")
    return config.TAVILY_SEARCH_QUERY_TEMPLATE.format(name=name, coverage_keyword=coverage_keyword)


def search_tavily(name: str, coverage_keyword: str) -> list[dict]:
    """The only network call in this module that leaves our infrastructure.
    Only `name` and `coverage_keyword` (both validated, generic, non-client
    strings) are ever transmitted."""
    query = _build_query(name, coverage_keyword)
    client = TavilyClient(api_key=config.TAVILY_API_KEY)
    response = client.search(query=query, max_results=config.TAVILY_MAX_RESULTS)
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
        for r in response.get("results", [])
    ]


def judge_unknown_entity(
    name: str,
    corrected_name: str,
    entity_type: str,
    context_summary: str,
    best_quote: str,
    coverage_keyword: str,
    search_results: list[dict],
) -> dict:
    payload = {
        "searched_name": name,
        "corrected_name": corrected_name,
        "assigned_entity_type": entity_type,
        "context_summary": context_summary,
        "best_quote": best_quote,
        "coverage_keyword": coverage_keyword,
        "search_results": search_results,
    }
    client = _client()
    response = client.chat.completions.create(
        model=config.MODEL_ADJUDICATION,
        temperature=config.ADJUDICATION_TEMPERATURE,
        messages=[
            {"role": "system", "content": _TAVILY_JUDGE_PROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ],
        response_format={"type": "json_schema", "json_schema": _TAVILY_JUDGE_SCHEMA},
    )
    return json.loads(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
@dataclass
class UnknownEntity:
    key: str                  # resolution primary key that failed to resolve
    surface_form: str
    corrected_name: str
    entity_type: str
    parent_vendor: Optional[str]
    relevance: str
    context_summary: str
    best_quote: str
    coverage_area: str


@dataclass
class UnknownOutcome:
    action: str  # 'provisioned' | 'dropped' | 'queued_new_entity' | 'rejected_skip'
    entity_id: Optional[int]
    resolution_confidence: Optional[str]
    notes: str
    evidence: dict = field(default_factory=dict)


def _coverage_keyword(coverage_area: str) -> str:
    return config.COVERAGE_AREA_TAVILY_KEYWORDS.get(
        (coverage_area or "").strip().lower(), config.COVERAGE_AREA_TAVILY_KEYWORDS["default"]
    )


def process_unknown_entities(unknowns: list[UnknownEntity], conn) -> list[UnknownOutcome]:
    """Returns one UnknownOutcome per item in `unknowns`, same order/length.
    Search + judge is deduplicated per unique normalized name (one Tavily
    call and one judge call per unique name per run), but the
    not_found+incidental drop rule is applied per-occurrence, since the same
    name can be 'incidental' on one call and 'core' on another."""
    groups: dict[str, list[int]] = {}
    for i, u in enumerate(unknowns):
        groups.setdefault(normalize_name(u.key), []).append(i)

    outcomes: list[Optional[UnknownOutcome]] = [None] * len(unknowns)

    for normalized_key, indices in groups.items():
        representative = unknowns[indices[0]]

        if db.is_rejected(conn, normalized_key):
            outcome = UnknownOutcome(
                action="rejected_skip", entity_id=None, resolution_confidence=None,
                notes="matched rejection_list; skipped search", evidence={},
            )
            for i in indices:
                outcomes[i] = outcome
            continue

        coverage_keyword = _coverage_keyword(representative.coverage_area)
        try:
            search_results = search_tavily(representative.key, coverage_keyword)
        except ValueError as exc:
            logger.error("Refusing Tavily search for %r: %s", representative.key, exc)
            outcome = UnknownOutcome(
                action="queued_new_entity", entity_id=None, resolution_confidence=None,
                notes=f"tavily search refused: {exc}", evidence={},
            )
            for i in indices:
                outcomes[i] = outcome
            continue

        verdict = judge_unknown_entity(
            name=representative.key,
            corrected_name=representative.corrected_name,
            entity_type=representative.entity_type,
            context_summary=representative.context_summary,
            best_quote=representative.best_quote,
            coverage_keyword=coverage_keyword,
            search_results=search_results,
        )
        evidence = {
            "search_query_keyword": coverage_keyword,
            "search_results": search_results,
            "judge_verdict": verdict,
        }

        if verdict["verdict"] == "verified" and verdict["confidence"] == "high":
            alias_names = {representative.surface_form, representative.corrected_name}
            alias_names.update(verdict.get("known_aliases") or [])
            new_id = db.create_provisional_master_entity(
                conn,
                name=verdict.get("canonical_name") or representative.corrected_name,
                entity_type=verdict.get("entity_type") or representative.entity_type,
                parent_vendor_id=None,  # parent_vendor is stored on call_entity as free text; linking it to a
                                        # master row id is a separate resolution the reviewer can do via "Merge".
                website=verdict.get("website"),
                description=verdict.get("description"),
            )
            for alias_name in alias_names:
                if alias_name and alias_name.strip():
                    db.register_alias(conn, new_id, alias_name, normalize_name(alias_name), source="tavily")

            provisioned_outcome = UnknownOutcome(
                action="provisioned", entity_id=new_id, resolution_confidence="high",
                notes="tavily verified (high confidence); auto-provisioned as provisional master row",
                evidence=evidence,
            )
            for i in indices:
                outcomes[i] = provisioned_outcome
            continue

        for i in indices:
            occurrence = unknowns[i]
            if verdict["verdict"] == "not_found" and occurrence.relevance == "incidental":
                outcomes[i] = UnknownOutcome(
                    action="dropped", entity_id=None, resolution_confidence=None,
                    notes="tavily not_found + incidental relevance; dropped", evidence=evidence,
                )
            else:
                outcomes[i] = UnknownOutcome(
                    action="queued_new_entity", entity_id=None, resolution_confidence=None,
                    notes=f"tavily verdict={verdict['verdict']} confidence={verdict['confidence']}",
                    evidence=evidence,
                )

    return outcomes
