"""Tests for the improved cross-reference regex in parsers/docx_parser.py."""
import re
import pytest

# Import the private regexes directly for unit testing
from parsers.docx_parser import _XREF_RE, _XREF_REV_RE, _extract_cross_refs


# ── Forward pattern (_XREF_RE) ────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected_spec,expected_clause", [
    # Plain spec reference
    ("as defined in TS 29.502",               "29.502", None),
    # Spec + clause with keyword
    ("TS 29.502 clause 5.2.1",                "29.502", "5.2.1"),
    # Comma before clause
    ("TS 29.502, clause 5.2.1",               "29.502", "5.2.1"),
    # Reference marker [2] before clause keyword
    ("TS 29.502 [2], clause 5.2.1",           "29.502", "5.2.1"),
    # Section keyword
    ("TS 29.503 section 4.2",                 "29.503", "4.2"),
    # Subclause keyword
    ("TS 29.503 subclause 4.2.1",             "29.503", "4.2.1"),
    # No space between TS and number
    ("TS29.503 clause 4.2.1",                 "29.503", "4.2.1"),
    # TR prefix
    ("TR 38.801 clause 6.1",                  "38.801", "6.1"),
])
def test_forward_pattern(text, expected_spec, expected_clause):
    m = _XREF_RE.search(text)
    assert m is not None, f"No match in: {text!r}"
    assert m.group(1).replace(" ", "") == expected_spec
    if expected_clause:
        assert m.group(2) == expected_clause
    else:
        assert m.group(2) is None


# ── Reverse pattern (_XREF_REV_RE) ───────────────────────────────────────────

@pytest.mark.parametrize("text,expected_spec,expected_clause", [
    ("clause 5.2.1 of TS 29.502",             "29.502", "5.2.1"),
    ("subclause 4.2.1 of TS 29.503",          "29.503", "4.2.1"),
    ("section 6.1 in TS 38.801",              "38.801", "6.1"),
    ("clause 4.2 in TR 38.801",               "38.801", "4.2"),
])
def test_reverse_pattern(text, expected_spec, expected_clause):
    m = _XREF_REV_RE.search(text)
    assert m is not None, f"No match in: {text!r}"
    assert m.group(2).replace(" ", "") == expected_spec
    assert m.group(1) == expected_clause


# ── _extract_cross_refs ───────────────────────────────────────────────────────

def test_extract_forward_only():
    text = "The procedure is defined in TS 29.502 clause 5.2.1."
    refs = _extract_cross_refs(text, "4.2", "29.503")
    assert len(refs) == 1
    assert refs[0]["target_spec"] == "29.502"
    assert refs[0]["target_clause"] == "5.2.1"


def test_extract_reverse_only():
    text = "See clause 5.2.1 of TS 29.502 for details."
    refs = _extract_cross_refs(text, "4.2", "29.503")
    assert any(r["target_spec"] == "29.502" and r["target_clause"] == "5.2.1" for r in refs)


def test_extract_deduplication():
    # Both patterns match the same reference — should appear only once
    text = "as in clause 5.2.1 of TS 29.502 (TS 29.502 clause 5.2.1)"
    refs = _extract_cross_refs(text, "4.2", "29.503")
    targets = [(r["target_spec"], r["target_clause"]) for r in refs]
    assert targets.count(("29.502", "5.2.1")) == 1


def test_extract_reference_marker_pattern():
    text = "UE registration is defined in TS 29.502 [3], clause 5.2.1."
    refs = _extract_cross_refs(text, "4.2.1", "29.503")
    assert any(r["target_spec"] == "29.502" and r["target_clause"] == "5.2.1" for r in refs)


def test_extract_spec_only_reference():
    text = "As specified in TS 23.501."
    refs = _extract_cross_refs(text, "4.1", "29.503")
    assert len(refs) == 1
    assert refs[0]["target_spec"] == "23.501"
    assert refs[0]["target_clause"] is None


def test_extract_multiple_references():
    text = "See TS 29.502 clause 5.1 and TS 29.503 clause 4.2.1 for details."
    refs = _extract_cross_refs(text, "4", "29.500")
    specs = {r["target_spec"] for r in refs}
    assert "29.502" in specs
    assert "29.503" in specs


def test_extract_source_fields_populated():
    text = "See TS 29.502 clause 5.1."
    refs = _extract_cross_refs(text, "4.2", "29.503")
    assert refs[0]["source_spec"] == "29.503"
    assert refs[0]["source_clause"] == "4.2"
