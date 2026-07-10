"""Unit tests for the hallucination guard: deterministic verbatim quote
verification, including smart-quote and whitespace normalization."""
from pipeline.validate import (
    normalize_for_match,
    quote_appears_verbatim,
    validate_entity_shape,
    verify_entity_evidence,
)

TRANSCRIPT = (
    "ANALYST_1: So tell me about your EDR rollout.\n"
    "CLIENT_1: We’ve been running Cloud Code alongside CrowdStrike—it’s "
    "been “mostly fine” so far.\n"
    "CLIENT_1: Pricing   was    the   main   sticking   point.\n"
)


def test_exact_quote_verifies():
    assert quote_appears_verbatim("Pricing was the main sticking point.", TRANSCRIPT)


def test_case_insensitive_match():
    assert quote_appears_verbatim("PRICING WAS THE MAIN STICKING POINT.", TRANSCRIPT)


def test_whitespace_normalization():
    # Transcript has irregular spacing; a normally-spaced quote should still match.
    assert quote_appears_verbatim("Pricing was the main sticking point.", TRANSCRIPT)
    # And a quote with its own irregular spacing should also match.
    assert quote_appears_verbatim("Pricing   was the main sticking point.", TRANSCRIPT)


def test_smart_quote_normalization():
    # Quote written with plain ASCII quotes/apostrophes must still match
    # transcript text that uses curly/smart quotes.
    quote = 'it\'s been "mostly fine" so far.'
    assert quote_appears_verbatim(quote, TRANSCRIPT)


def test_smart_apostrophe_in_transcript_matches_plain_apostrophe_quote():
    quote = "We've been running Cloud Code alongside CrowdStrike"
    assert quote_appears_verbatim(quote, TRANSCRIPT)


def test_paraphrased_quote_does_not_verify():
    assert not quote_appears_verbatim("The client said pricing was a concern.", TRANSCRIPT)


def test_fabricated_quote_does_not_verify():
    assert not quote_appears_verbatim("We love this product unconditionally.", TRANSCRIPT)


def test_empty_quote_never_verifies():
    assert not quote_appears_verbatim("", TRANSCRIPT)
    assert not quote_appears_verbatim("   ", TRANSCRIPT)


def test_normalize_for_match_collapses_whitespace_and_case():
    assert normalize_for_match("  Foo   BAR\n\nBaz ") == "foo bar baz"


def test_normalize_for_match_folds_smart_quotes_and_dashes():
    assert normalize_for_match("“Hello—world’s”") == '"hello-world\'s"'


def _base_entity(**overrides):
    entity = {
        "surface_form": "Cloud Code",
        "corrected_name": "Claude Code",
        "correction_confidence": "high",
        "correction_rationale": "Coding-assistant context makes this unambiguous.",
        "entity_type": "product",
        "parent_vendor": "Anthropic",
        "relevance": "core",
        "relevance_rationale": "Central subject of the call.",
        "mentions": [{"quote": "Pricing was the main sticking point.", "speaker": "CLIENT_1"}],
        "sentiment_overall": "mixed",
        "sentiment_aspects": [],
        "context_summary": "Client discussed pricing concerns.",
    }
    entity.update(overrides)
    return entity


def test_verify_entity_evidence_marks_verified_true_when_quote_matches():
    entity = verify_entity_evidence(_base_entity(), TRANSCRIPT)
    assert entity["evidence_verified"] is True
    assert entity["mentions"][0]["quote_verified"] is True


def test_verify_entity_evidence_marks_verified_false_when_quote_is_fabricated():
    entity = _base_entity(mentions=[{"quote": "This never happened in the call.", "speaker": "CLIENT_1"}])
    result = verify_entity_evidence(entity, TRANSCRIPT)
    assert result["evidence_verified"] is False
    assert result["mentions"][0]["quote_verified"] is False


def test_verify_entity_evidence_true_if_any_mention_verifies():
    entity = _base_entity(mentions=[
        {"quote": "This never happened in the call.", "speaker": "CLIENT_1"},
        {"quote": "Pricing was the main sticking point.", "speaker": "CLIENT_1"},
    ])
    result = verify_entity_evidence(entity, TRANSCRIPT)
    assert result["evidence_verified"] is True


def test_validate_entity_shape_flags_bad_enum():
    entity = _base_entity(relevance="very important")
    errors = validate_entity_shape(entity)
    assert any("relevance" in e for e in errors)


def test_validate_entity_shape_flags_too_many_mentions():
    entity = _base_entity(mentions=[
        {"quote": "a", "speaker": "CLIENT_1"},
        {"quote": "b", "speaker": "CLIENT_1"},
        {"quote": "c", "speaker": "CLIENT_1"},
        {"quote": "d", "speaker": "CLIENT_1"},
    ])
    errors = validate_entity_shape(entity)
    assert any("mentions" in e for e in errors)


def test_validate_entity_shape_passes_for_well_formed_entity():
    assert validate_entity_shape(_base_entity()) == []
