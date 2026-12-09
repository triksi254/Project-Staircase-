"""chatbot.session_features.mentions_urgency: detection only.

The 2026-12-10 persona benchmark's own test design names "decision
urgency/authority" as a rubric dimension ("book a call this week", "if I
submit this week") but no such dimension existed anywhere in the code. This
adds the *detector*, surfaced as a session_flags entry for observability --
it is NOT wired into leads.rubric.WEIGHTS, since that's a frozen,
dissertation-reported rubric and changing it needs an explicit decision on
which weight to take it from, not a silent addition alongside a bug-fix pass.

Written red-first against code that doesn't have this detector yet.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from chatbot.session_features import SessionTracker, mentions_urgency


@pytest.mark.parametrize("text", [
    "Can I book a call with an admissions adviser this week to review eligibility",
    "If I submit this week, how long until I get a conditional offer and CAS?",
    "I need this done ASAP.",
    "I'm ready to submit my application today.",
])
def test_mentions_urgency_true_on_timeline_or_readiness_language(text):
    assert mentions_urgency(text) is True


@pytest.mark.parametrize("text", [
    "How much is tuition?",
    "Maybe I'll study next year.",
    "",
])
def test_mentions_urgency_false_without_timeline_or_readiness_language(text):
    assert mentions_urgency(text) is False


def test_rubric_evidence_surfaces_urgency_as_a_session_flag_only():
    """Detection-only: present in session_flags for observability/future
    wiring, but must not appear as a scored evidence field or move the score."""
    t0 = datetime(2026, 12, 10, 12, 0, 0)
    tr = SessionTracker("LEAD-TEST", t0)
    tr.add_turn("Can I book a call this week?",
               {"category": "General Enquiries", "confidence": 0.5}, t0)
    before = tr.rule_score()
    ev = tr.rubric_evidence()
    assert ev["session_flags"]["urgency_mentioned"] is True
    assert "urgency_mentioned" not in {k for k in ev if k != "session_flags"}
    assert tr.rule_score() == before, "detection must not move the live rule score"
