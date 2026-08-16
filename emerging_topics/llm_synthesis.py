"""
Step 3 — LLM Synthesis (Signal Brief).

When a topic trips the trigger, route its top-N most representative documents to
an LLM and force a structured JSON ``Signal_Brief`` back out. The live path uses
the Anthropic Messages API; a deterministic offline fallback keeps the pipeline
runnable without network / credentials (CI, demo).

Signal_Brief JSON contract:
    {
      "Proposed_Topic_Name": str,
      "Target_Role":        str,
      "Business_Problem":   str,   # 2-sentence summary
      "Evidence_Summary":   str,
      "Representative_Quote": str
    }
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from . import config


SYSTEM_PROMPT = (
    "You are a Gartner research analyst. You read raw enterprise signals "
    "(client inquiries, site searches, news, social) for a single emerging topic "
    "and produce a crisp, decision-grade Signal Brief for a named executive role. "
    "Be specific and evidence-driven. Respond with ONLY a JSON object."
)

USER_TEMPLATE = """Target role: {role}
Working topic label: {label}

Here are the {n} most representative documents for this emerging cluster:
{docs}

Produce a JSON object with EXACTLY these keys:
- "Proposed_Topic_Name": a sharp 3-6 word topic name.
- "Target_Role": the executive role this matters to (use "{role}").
- "Business_Problem": exactly two sentences describing the business problem.
- "Evidence_Summary": 1-3 sentences summarising what the signals show.
- "Representative_Quote": the single most illustrative verbatim quote from the documents.

Return ONLY the JSON object, no prose, no code fences."""

REQUIRED_KEYS = [
    "Proposed_Topic_Name",
    "Target_Role",
    "Business_Problem",
    "Evidence_Summary",
    "Representative_Quote",
]


def _format_docs(docs: List[str]) -> str:
    return "\n".join(f'{i+1}. "{d.strip()}"' for i, d in enumerate(docs))


def generate_signal_brief(
    role: str,
    label: str,
    representative_docs: List[str],
    use_llm: bool = True,
) -> Dict[str, str]:
    """Return a Signal_Brief dict for a triggered topic.

    ##KK Requires ANTHROPIC_API_KEY in the environment for the live LLM path.
    Falls back to a deterministic local synthesiser when the key/SDK is absent
    or ``use_llm`` is False, so the pipeline always produces a valid brief.
    """
    docs = representative_docs[: config.TOP_DOCS_FOR_BRIEF]
    if use_llm and os.getenv("ANTHROPIC_API_KEY"):
        try:
            return _generate_with_anthropic(role, label, docs)
        except Exception as exc:  # network/SDK/parse failure -> graceful fallback
            brief = _fallback_brief(role, label, docs)
            brief["Evidence_Summary"] += f" (LLM unavailable, heuristic brief: {exc})"
            return brief
    return _fallback_brief(role, label, docs)


def _generate_with_anthropic(role: str, label: str, docs: List[str]) -> Dict[str, str]:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    prompt = USER_TEMPLATE.format(role=role, label=label, n=len(docs), docs=_format_docs(docs))
    resp = client.messages.create(
        model=config.LLM_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")
    return _coerce_brief(text, role, label, docs)


def _coerce_brief(text: str, role: str, label: str, docs: List[str]) -> Dict[str, str]:
    """Parse the model output into the strict schema, repairing where needed."""
    payload = _extract_json(text)
    if payload is None:
        return _fallback_brief(role, label, docs)
    brief = {k: str(payload.get(k, "")).strip() for k in REQUIRED_KEYS}
    # Backfill any missing/empty required field from the fallback.
    fb = _fallback_brief(role, label, docs)
    for k in REQUIRED_KEYS:
        if not brief.get(k):
            brief[k] = fb[k]
    brief["Target_Role"] = role
    return brief


def _extract_json(text: str) -> Optional[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :] if "{" in text else text
    try:
        return json.loads(text)
    except Exception:
        pass
    # last resort: grab the outermost {...}
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            return None
    return None


def _fallback_brief(role: str, label: str, docs: List[str]) -> Dict[str, str]:
    """Deterministic, offline Signal Brief built from the representative docs."""
    quote = max(docs, key=len) if docs else ""
    name = label if label and label != "unlabeled" else "Emerging Signal"
    # keep the name tidy (strip any keyword-join artefacts)
    name = name.split(" / ")[0].strip().title() if "/" in name else name
    evidence = (
        f"{len(docs)} representative documents cluster around '{label}', "
        f"spanning multiple channels with accelerating volume."
    )
    problem = (
        f"{role}s are increasingly signalling interest in {label}, but lack an "
        f"established playbook to act on it. Left unaddressed, the topic may "
        f"mature into a mainstream demand before the organisation is prepared."
    )
    return {
        "Proposed_Topic_Name": name,
        "Target_Role": role,
        "Business_Problem": problem,
        "Evidence_Summary": evidence,
        "Representative_Quote": quote.strip(),
    }
