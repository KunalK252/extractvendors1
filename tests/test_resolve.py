from pipeline.resolve import get_resolution_key, get_secondary_key, normalize_name


def test_normalize_name_strips_legal_suffix_and_case():
    assert normalize_name("Microsoft Inc") == "microsoft"
    assert normalize_name("MICROSOFT CORPORATION") == "microsoft"
    assert normalize_name("Microsoft, Inc.") == "microsoft"


def test_normalize_name_collapses_aliases_to_same_key():
    assert normalize_name("MSFT") == "msft"
    assert normalize_name("Microsoft") == normalize_name("Microsoft Corp")


def test_normalize_name_strips_punctuation():
    assert normalize_name("Salesforce.com") == "salesforce com"


def test_normalize_name_strips_multiple_trailing_suffixes():
    assert normalize_name("Acme Technologies Inc") == "acme"


def _entity(**overrides):
    base = {"surface_form": "Cloud Code", "corrected_name": "Claude Code", "correction_confidence": "none"}
    base.update(overrides)
    return base


def test_resolution_key_uses_surface_form_when_confidence_low_or_none():
    assert get_resolution_key(_entity(correction_confidence="none")) == "Cloud Code"
    assert get_resolution_key(_entity(correction_confidence="low")) == "Cloud Code"


def test_resolution_key_uses_corrected_name_when_confidence_medium_or_high():
    assert get_resolution_key(_entity(correction_confidence="medium")) == "Claude Code"
    assert get_resolution_key(_entity(correction_confidence="high")) == "Claude Code"


def test_secondary_key_is_the_other_form():
    entity = _entity(correction_confidence="high")
    assert get_resolution_key(entity) == "Claude Code"
    assert get_secondary_key(entity) == "Cloud Code"

    entity2 = _entity(correction_confidence="none")
    assert get_resolution_key(entity2) == "Cloud Code"
    assert get_secondary_key(entity2) == "Claude Code"
