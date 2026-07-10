from pipeline.preprocess import Turn, drop_filler_turns, normalize_speakers, build_metadata_header, RawCall


def test_normalize_speakers_maps_by_role_in_order_of_appearance():
    turns = [
        Turn(speaker="Analyst 1", text="Hi"),
        Turn(speaker="Client A", text="Hello"),
        Turn(speaker="Analyst 1", text="Follow up"),
        Turn(speaker="Client B", text="Another client"),
    ]
    normalized = normalize_speakers(turns)
    assert [t.speaker for t in normalized] == ["ANALYST_1", "CLIENT_1", "ANALYST_1", "CLIENT_2"]


def test_drop_filler_turns_removes_pure_acknowledgements():
    turns = [
        Turn(speaker="ANALYST_1", text="mm-hmm"),
        Turn(speaker="CLIENT_1", text="yeah"),
        Turn(speaker="CLIENT_1", text="We use Snowflake for our warehouse."),
        Turn(speaker="ANALYST_1", text="okay"),
    ]
    remaining = drop_filler_turns(turns)
    assert len(remaining) == 1
    assert remaining[0].text == "We use Snowflake for our warehouse."


def test_drop_filler_turns_keeps_short_but_substantive_turns():
    turns = [Turn(speaker="CLIENT_1", text="No, Azure.")]
    remaining = drop_filler_turns(turns)
    assert len(remaining) == 1


def test_build_metadata_header_includes_all_fields():
    call = RawCall(
        call_id="C-1", call_date="2026-07-01", coverage_area="cybersecurity",
        scheduled_topic="EDR bake-off", client_industry="Financial Services", turns=[],
    )
    header = build_metadata_header(call)
    assert "C-1" in header
    assert "cybersecurity" in header
    assert "EDR bake-off" in header
    assert "Financial Services" in header
