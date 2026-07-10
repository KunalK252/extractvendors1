"""
Transcript loading and preprocessing.

Pipeline order: load_transcripts() -> normalize_speakers() -> drop_filler_turns()
-> render_transcript() (prepends the metadata header) -> count & flag oversize.

IMPORTANT: this stage never spell-corrects or otherwise edits the transcript
TEXT itself. The extraction model needs the raw, possibly ASR-mangled
surface forms to do context-grounded correction (requirement 1); "cleaning"
the text here would destroy the very signal that step depends on. The only
edits made here are speaker-label normalization and dropping turns that are
pure acknowledgement filler ("yeah", "mm-hmm") with no extractable content.
"""
from __future__ import annotations

import json
import logging
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import tiktoken

import config

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    speaker: str          # normalized to ANALYST_n / CLIENT_n
    text: str
    raw_speaker: str = ""  # original label, kept for audit


@dataclass
class RawCall:
    call_id: str
    call_date: str
    coverage_area: str
    scheduled_topic: str
    client_industry: str
    turns: list[Turn]


@dataclass
class PreparedCall:
    call_id: str
    call_date: str
    coverage_area: str
    scheduled_topic: str
    client_industry: str
    transcript_text: str   # metadata header + normalized, filler-stripped body
    token_count: int
    oversize: bool = False


# ---------------------------------------------------------------------------
# 🔴 PLUGIN (4): load_transcripts() is a placeholder data source.
# ---------------------------------------------------------------------------
# Expected input format: one *.json file per call in config.TRANSCRIPT_DIR,
# shaped like:
#
#   {
#     "call_id": "C-2026-000123",
#     "call_date": "2026-07-08",
#     "coverage_area": "cybersecurity",
#     "scheduled_topic": "Endpoint detection vendor bake-off",
#     "client_industry": "Financial Services",
#     "turns": [
#       {"speaker": "Analyst 1", "text": "So tell me about your EDR rollout."},
#       {"speaker": "Client 1",  "text": "We've been running Cloud Code alongside CrowdStrike."}
#     ]
#   }
#
# Replace this function entirely with a loader against your real transcript
# store (data lake, transcript service API, message queue, etc.), and map
# `coverage_area` / `scheduled_topic` / `client_industry` from whatever
# reference data your organization actually uses for analyst coverage areas,
# call scheduling, and client industry classification. Keep the RawCall
# dataclass shape as the contract the rest of the pipeline depends on.
def load_transcripts(directory: Path | None = None) -> Iterator[RawCall]:
    directory = directory or config.TRANSCRIPT_DIR
    directory = Path(directory)
    if not directory.exists():
        logger.warning("Transcript directory %s does not exist; no calls loaded.", directory)
        return
    for path in sorted(directory.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        turns = [Turn(speaker=t["speaker"], text=t["text"], raw_speaker=t["speaker"]) for t in data["turns"]]
        yield RawCall(
            call_id=data["call_id"],
            call_date=data.get("call_date", ""),
            coverage_area=data.get("coverage_area", ""),
            scheduled_topic=data.get("scheduled_topic", ""),
            client_industry=data.get("client_industry", ""),
            turns=turns,
        )


# ---------------------------------------------------------------------------
# Speaker normalization
# ---------------------------------------------------------------------------
def normalize_speakers(turns: list[Turn]) -> list[Turn]:
    """Map arbitrary source speaker labels to ANALYST_n / CLIENT_n, numbered
    in order of first appearance within each role. A label is treated as an
    analyst if it contains "analyst" (case-insensitive); everything else is
    treated as a client speaker. If your transcript source encodes role
    differently (e.g. a separate `role` field), adapt this function -- it
    is intentionally simple because the real diarization/role metadata
    format is unknown at this layer (see load_transcripts() plugin note).
    """
    role_label_to_normalized: dict[str, str] = {}
    analyst_count = 0
    client_count = 0
    normalized_turns = []

    for turn in turns:
        raw = turn.speaker
        if raw not in role_label_to_normalized:
            if "analyst" in raw.lower():
                analyst_count += 1
                role_label_to_normalized[raw] = f"ANALYST_{analyst_count}"
            else:
                client_count += 1
                role_label_to_normalized[raw] = f"CLIENT_{client_count}"
        normalized_turns.append(
            Turn(speaker=role_label_to_normalized[raw], text=turn.text, raw_speaker=raw)
        )
    return normalized_turns


# ---------------------------------------------------------------------------
# Filler-turn dropping
# ---------------------------------------------------------------------------
def _is_filler_turn(text: str) -> bool:
    cleaned = text.strip().lower().strip(string.punctuation)
    if not cleaned:
        return True
    tokens = cleaned.split()
    if len(tokens) >= config.FILLER_TOKEN_MAX_LEN:
        return False
    if cleaned in config.FILLER_WORDS:
        return True
    return all(tok.strip(string.punctuation) in config.FILLER_WORDS for tok in tokens)


def drop_filler_turns(turns: list[Turn]) -> list[Turn]:
    return [t for t in turns if not _is_filler_turn(t.text)]


# ---------------------------------------------------------------------------
# Metadata header + rendering
# ---------------------------------------------------------------------------
def build_metadata_header(call: RawCall) -> str:
    return (
        "=== CALL METADATA ===\n"
        f"Call ID: {call.call_id}\n"
        f"Date: {call.call_date}\n"
        f"Analyst coverage area: {call.coverage_area}\n"
        f"Scheduled topic: {call.scheduled_topic}\n"
        f"Client industry: {call.client_industry}\n"
        "=== TRANSCRIPT ===\n"
    )


def render_transcript(call: RawCall, turns: list[Turn]) -> str:
    header = build_metadata_header(call)
    body = "\n".join(f"{t.speaker}: {t.text}" for t in turns)
    return header + body


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------
def count_tokens(text: str) -> int:
    encoding = tiktoken.get_encoding(config.TIKTOKEN_ENCODING)
    return len(encoding.encode(text))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def prepare_call(call: RawCall) -> PreparedCall:
    turns = drop_filler_turns(normalize_speakers(call.turns))
    text = render_transcript(call, turns)
    tokens = count_tokens(text)
    oversize = tokens > config.MAX_TRANSCRIPT_TOKENS
    if oversize:
        logger.warning(
            "Call %s is %d tokens (> %d limit); flagging instead of truncating.",
            call.call_id, tokens, config.MAX_TRANSCRIPT_TOKENS,
        )
    return PreparedCall(
        call_id=call.call_id,
        call_date=call.call_date,
        coverage_area=call.coverage_area,
        scheduled_topic=call.scheduled_topic,
        client_industry=call.client_industry,
        transcript_text=text,
        token_count=tokens,
        oversize=oversize,
    )


def prepare_all(directory: Path | None = None) -> tuple[list[PreparedCall], list[PreparedCall]]:
    """Returns (ready_calls, oversize_calls)."""
    ready, oversize = [], []
    for raw_call in load_transcripts(directory):
        prepared = prepare_call(raw_call)
        (oversize if prepared.oversize else ready).append(prepared)
    return ready, oversize
