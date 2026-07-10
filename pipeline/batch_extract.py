"""
Full-transcript entity extraction via the OpenAI Batch API (gpt-4.1,
temperature 0, strict JSON-schema structured output). No chunking: each
call's rendered transcript (metadata header + body) is sent as a single
request. Batch API is used specifically for the nightly-batch discount --
this module submits one batch job per pipeline run and polls it to
completion within the nightly window.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from openai import OpenAI

import config
from pipeline.preprocess import PreparedCall

logger = logging.getLogger(__name__)

_EXTRACTION_SYSTEM_PROMPT = (config.PROMPTS_DIR / "extraction_system.txt").read_text(encoding="utf-8")
_EXTRACTION_SCHEMA = json.loads((config.SCHEMAS_DIR / "extraction_schema.json").read_text(encoding="utf-8"))


def _client() -> OpenAI:
    return OpenAI(api_key=config.OPENAI_API_KEY)


def build_batch_request(call: PreparedCall) -> dict:
    """One JSONL line for the Batch API input file. custom_id round-trips
    the call_id so results can be matched back up after the batch completes.
    """
    return {
        "custom_id": call.call_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": config.MODEL_EXTRACTION,
            "temperature": config.EXTRACTION_TEMPERATURE,
            "messages": [
                {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": call.transcript_text},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": _EXTRACTION_SCHEMA,
            },
        },
    }


def write_batch_input_file(calls: list[PreparedCall], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for call in calls:
            f.write(json.dumps(build_batch_request(call)) + "\n")
    return path


def submit_batch(input_file_path: Path) -> str:
    """Uploads the JSONL input file and creates the batch job. Returns the
    OpenAI batch id."""
    client = _client()
    with open(input_file_path, "rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window=config.BATCH_COMPLETION_WINDOW,
    )
    logger.info("Submitted batch job %s (input file %s)", batch.id, uploaded.id)
    return batch.id


def poll_batch(batch_id: str, timeout_seconds: Optional[int] = None) -> str:
    """Blocks, polling at config.BATCH_POLL_INTERVAL_SECONDS, until the
    batch reaches a terminal status. Returns the terminal status string."""
    client = _client()
    terminal = {"completed", "failed", "expired", "cancelled"}
    waited = 0
    while True:
        batch = client.batches.retrieve(batch_id)
        if batch.status in terminal:
            logger.info("Batch %s finished with status %s", batch_id, batch.status)
            return batch.status
        if timeout_seconds is not None and waited >= timeout_seconds:
            raise TimeoutError(f"Batch {batch_id} did not complete within {timeout_seconds}s")
        time.sleep(config.BATCH_POLL_INTERVAL_SECONDS)
        waited += config.BATCH_POLL_INTERVAL_SECONDS


@dataclass
class ExtractionResult:
    call_id: str
    entities: list[dict] | None
    error: str | None = None


def fetch_batch_results(batch_id: str) -> list[ExtractionResult]:
    """Downloads and parses the batch output file into one ExtractionResult
    per call_id (custom_id). A request-level error (e.g. content filtered,
    malformed schema response) is captured as `.error` rather than raised,
    so one bad call doesn't abort the whole nightly run."""
    client = _client()
    batch = client.batches.retrieve(batch_id)
    if not batch.output_file_id:
        raise RuntimeError(f"Batch {batch_id} has no output file (status={batch.status})")

    content = client.files.content(batch.output_file_id).text
    results = []
    for line in content.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        call_id = record["custom_id"]
        if record.get("error"):
            results.append(ExtractionResult(call_id=call_id, entities=None, error=str(record["error"])))
            continue
        try:
            body = record["response"]["body"]
            message_content = body["choices"][0]["message"]["content"]
            parsed = json.loads(message_content)
            results.append(ExtractionResult(call_id=call_id, entities=parsed.get("entities", [])))
        except Exception as exc:  # malformed response shape
            results.append(ExtractionResult(call_id=call_id, entities=None, error=f"parse_error: {exc}"))
    return results


def run_extraction_batch(calls: list[PreparedCall], run_dir: Path) -> list[ExtractionResult]:
    """Convenience wrapper: write input file, submit, poll to completion,
    fetch and parse results. Used by pipeline/run_nightly.py."""
    input_path = run_dir / "batch_input.jsonl"
    write_batch_input_file(calls, input_path)
    batch_id = submit_batch(input_path)
    status = poll_batch(batch_id)
    if status != "completed":
        raise RuntimeError(f"Batch {batch_id} ended with status {status}, not 'completed'")
    return fetch_batch_results(batch_id)
