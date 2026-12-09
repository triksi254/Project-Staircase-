"""Regression test for the 2026-12-10 fix pass, using the real, human-designed
4-persona/20-question benchmark (tests/fixtures/persona_benchmark_20261209/)
as frozen evidence of the *pre-fix* behaviour, replayed live against the
*current* code to confirm the fixes actually move things, not just plausibly.

This replays the real queries through the real SBERT retriever and the real
(now real-only) ML model -- no mocks for the pipeline under test, only for
nothing. Category assignment is allowed to differ from the frozen transcript
(the level-guard and classifier-confidence fixes can legitimately change it);
what's asserted is the specific, concrete claims made when these fixes were
built, not a byte-for-byte replay.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "persona_benchmark_20261209"


def _load(lead_id):
    return json.loads((FIXTURES / ("%s_chat.json" % lead_id)).read_text(encoding="utf-8"))


def _replay(lead_id, retriever):
    """Run a persona's real queries, in order, through the real pipeline."""
    import dashboard.app as app
    from chatbot.session_features import SessionTracker

    fixture = _load(lead_id)
    gate = app._gate_for(app._backend_of(retriever))
    tracker = SessionTracker(lead_id, datetime.now(timezone.utc))
    outs = []
    for turn in fixture["turns_log"]:
        out = app._answer_query(turn["user_msg"], tracker, retriever, gate=gate)
        outs.append(out)
    return fixture, tracker, outs


@pytest.fixture(scope="module")
def retriever():
    import dashboard.app as app
    return app._get_retriever()


def test_fixtures_load_and_match_the_frozen_headline_numbers():
    """Sanity check on the frozen evidence itself, not the live system."""
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    for lead_id, expected in manifest["personas"].items():
        fixture = _load(lead_id)
        assert fixture["final_hybrid_score"] == pytest.approx(expected["observed_hybrid"])
        assert fixture["final_label"] == expected["observed_label"]


def test_persona_d_cold_browsing_now_scores_lower_than_the_frozen_confounded_run(retriever):
    """The headline finding: a deliberately low-intent 'just browsing' persona
    scored final_hybrid_score=0.3984 (Warm) under the confounded rf_full model
    (71% importance on engagement/turn-count features). With the live_config
    fix now pointing at rf_realonly, the same five real messages must not
    score higher than that under the corrected model."""
    fixture, tracker, outs = _replay("LEAD-20261209-0004", retriever)
    final = outs[-1]
    assert final["lead_score"] <= fixture["final_hybrid_score"] + 1e-9, (
        "the real-only model must not score a 'just browsing' persona "
        "higher than the confounded model did")


def test_persona_a_ielts_7_is_now_captured_regardless_of_category(retriever):
    """LEAD-20261209-0001 turn 1 states 'IELTS 7.0' outright; previously
    english_band stayed at its 0.0 placeholder no matter what, because only
    has_english_test (category-match) existed. It must now be parsed."""
    _, tracker, _ = _replay("LEAD-20261209-0001", retriever)
    ev = tracker.rubric_evidence()
    assert ev["english_band"] == pytest.approx(7.0)
    assert ev["has_english_test"] == 1


def test_persona_a_qualification_2_1_is_now_captured(retriever):
    """Same turn states 'I have a 2:1 in Computer Science' -- qual_level had
    no extraction path at all before this fix."""
    from leads.features import QUAL_LEVEL_ORDER
    _, tracker, _ = _replay("LEAD-20261209-0001", retriever)
    ev = tracker.rubric_evidence()
    assert ev["qual_level"] == QUAL_LEVEL_ORDER.index("bachelor")


def test_persona_c_visa_question_now_sets_visa_intent_regardless_of_category(retriever):
    """LEAD-20261209-0003 turn 3 explicitly asks about the visa process; the
    live run previously categorized it 'Application Process' (a retrieval/
    classifier miss) and visa_intent_mentioned never fired because it was
    keyed off category history alone. It must now fire from the text."""
    _, tracker, _ = _replay("LEAD-20261209-0003", retriever)
    assert tracker.features()["visa_intent_mentioned"] == 1
