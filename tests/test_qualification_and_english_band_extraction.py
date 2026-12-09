"""Closing three gaps the 2026-12-10 persona benchmark exposed directly:
qual_level and english_band were never extracted from chat text at all (only
category-match booleans existed), and visa_intent_mentioned was keyed off
retrieval/classifier category rather than the user's own words -- so an
explicit "IELTS 7.0" or "the visa process" could be stated outright and still
leave zero trace in the evidence the rubric/ML model sees.

Written red-first against code that doesn't have these extractors yet.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from chatbot.session_features import (
    SessionTracker,
    empty_evidence,
    extract_english_band,
    extract_qualification_level,
)


def _session(messages, category="General Enquiries"):
    t0 = datetime(2026, 12, 10, 12, 0, 0)
    tr = SessionTracker("LEAD-TEST", t0)
    for i, msg in enumerate(messages):
        tr.add_turn(msg, {"category": category, "confidence": 0.8},
                   t0 + timedelta(seconds=30 * i))
    return tr


# --------------------------------------------------------------------------- #
# extract_qualification_level
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text,expected", [
    ("I have a 2:1 in Computer Science and IELTS 7.0.", "bachelor"),
    ("I have a 2:2 and three years' work experience.", "bachelor"),
    ("I graduated with upper second class honours.", "bachelor"),
    ("I already hold a master's degree in Economics.", "master"),
    ("I have a PhD in Chemistry.", "phd"),
    ("I completed a foundation year last year.", "foundation"),
])
def test_qualification_level_detected_from_held_qualification_language(text, expected):
    assert extract_qualification_level(text) == expected


@pytest.mark.parametrize("text", [
    "I want to start the MSc Data Science in September 2026.",
    "Can you compare the module structure for MSc AI?",
    "I'm interested in the MSc Project Management for January 2027.",
    "Do you have any courses in business?",
    "",
])
def test_aspirational_or_vague_mentions_are_not_mistaken_for_a_held_qualification(text):
    """"I want to do a Masters" names the programme applied FOR, not a
    qualification already held -- must not be scored as qual_level=master."""
    assert extract_qualification_level(text) is None


def test_qualification_level_is_none_for_unmapped_tiers():
    """High-school/KCSE-only mentions have no slot in QUAL_LEVEL_ORDER above
    'unknown' -- must return None, not guess."""
    assert extract_qualification_level("Do you accept my high school qualifications?") is None


# --------------------------------------------------------------------------- #
# extract_english_band
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text,expected", [
    ("I have a 2:1 in Computer Science and IELTS 7.0.", 7.0),
    ("My IELTS score is 6.5 overall.", 6.5),
    ("IELTS band 6 with no component below 5.5.", 6.0),
])
def test_english_band_parsed_from_an_explicit_ielts_score(text, expected):
    assert extract_english_band(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", [
    "What IELTS score do I need?",          # asking, not stating their own
    "I did well in English at school.",
    "",
])
def test_english_band_is_none_without_an_explicit_number(text):
    assert extract_english_band(text) is None


def test_english_band_rejects_an_out_of_range_value():
    assert extract_english_band("My IELTS score is 15.") is None


# --------------------------------------------------------------------------- #
# rubric_evidence(): qual_level (max across turns) and english_band wiring
# --------------------------------------------------------------------------- #
def test_empty_evidence_now_has_a_qual_level_baseline():
    assert empty_evidence()["qual_level"] == 0  # QUAL_LEVEL_ORDER.index("unknown")


def test_rubric_evidence_sets_qual_level_from_a_held_qualification_statement():
    tr = _session(["I have a 2:1 in Computer Science and IELTS 7.0."])
    ev = tr.rubric_evidence()
    assert ev["qual_level"] == 3        # QUAL_LEVEL_ORDER.index("bachelor")


def test_rubric_evidence_qual_level_takes_the_max_not_the_last():
    """Unlike funding_clarity, a qualification already stated is a stable
    fact -- a later turn that doesn't restate it must not lose it, and a
    later LOWER mention (e.g. discussing a sibling's diploma) must not
    overwrite a higher one already established."""
    tr = _session(["I have a master's degree.", "My brother has a diploma."])
    ev = tr.rubric_evidence()
    assert ev["qual_level"] == 4         # QUAL_LEVEL_ORDER.index("master"), preserved


def test_rubric_evidence_sets_english_band_and_has_english_test_from_text():
    """Previously: has_english_test only flipped on category=='English
    Language', and english_band never left its 0.0 placeholder."""
    tr = _session(["My IELTS score is 6.5 overall."], category="Entry Requirements")
    ev = tr.rubric_evidence()
    assert ev["has_english_test"] == 1
    assert ev["english_band"] == pytest.approx(6.5)


# --------------------------------------------------------------------------- #
# visa_intent_mentioned: text-based, not category-only
# --------------------------------------------------------------------------- #
def test_visa_intent_mentioned_fires_from_the_users_own_words():
    """The 2026-12-10 persona-C transcript: an explicit visa question was
    categorized 'Application Process' (a classifier/retrieval miss) and
    visa_intent_mentioned never fired. It must fire from the text itself."""
    tr = _session(["Can you explain the visa process and when I should start?"],
                  category="Application Process")
    assert tr.features()["visa_intent_mentioned"] == 1


def test_visa_intent_mentioned_still_fires_from_category_alone():
    """Don't regress the existing category-based path."""
    tr = _session(["Tell me more please."], category="Visa & Immigration")
    assert tr.features()["visa_intent_mentioned"] == 1


def test_visa_intent_mentioned_is_zero_when_neither_signal_is_present():
    tr = _session(["How much is tuition?"], category="Fees & Funding")
    assert tr.features()["visa_intent_mentioned"] == 0
