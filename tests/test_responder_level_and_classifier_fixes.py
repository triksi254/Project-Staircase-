"""Two fixes to chatbot.responder.respond(), both from the 2026-12-10 persona
benchmark:

1. A level-mismatched top hit (right topic, wrong degree level) must not be
   answered confidently -- it must abstain, via chatbot.level_guard, the same
   mechanism force_abstain already uses. This changes a DECISION, never a
   retrieval SCORE, so the tagged H1 evaluation artifacts are untouched.
2. On abstain, the classifier-assigned category must not be a worse-than-chance
   guess dressed up as a real category -- if its top-1 probability doesn't
   clear the uniform floor (1/N for N classes), fall back to "General
   Enquiries" instead of a specific-looking wrong label.

Written red-first against the unfixed respond().
"""
from __future__ import annotations

import logging

from chatbot.responder import EscalationPolicy, respond

REAL_QUERY = ("I'm an international student from Kenya interested in BSc "
              "Nursing. What are the entry requirements and English "
              "language options")


class _Entry:
    def __init__(self, question="Q?", answer="A.", category="Program Details",
                institution="General"):
        self.question, self.answer = question, answer
        self.category, self.institution = category, institution


class _Retriever:
    """Always returns one hit at a fixed score; question is controllable so
    tests can set up a level-mismatched (or matched) top-1."""

    def __init__(self, score, question="What are the entry requirements?", has_hits=True):
        self.score, self.has_hits = score, has_hits
        self.entries = [_Entry(question=question)]

    def search(self, query, top_k=3):
        return [(_Entry(question=self.entries[0].question), self.score)] if self.has_hits else []


# --------------------------------------------------------------------------- #
# 1. level-mismatch guard wired into respond()
# --------------------------------------------------------------------------- #
def test_a_level_mismatched_confident_hit_still_abstains():
    retriever = _Retriever(0.80, question="What do I need for a Masters at UCLan from Kenya?")
    out = respond(REAL_QUERY, retriever, policy=EscalationPolicy(min_confidence=0.60))
    assert out["abstained"] is True
    assert out["escalate"] is True
    assert out["cited_question"] is None


def test_a_level_matched_confident_hit_still_answers():
    """Regression guard: this fix must not make the guard over-fire on an
    ordinary confident, level-consistent answer."""
    retriever = _Retriever(0.80, question="What do I need for a Masters from Kenya?")
    out = respond("What do I need for a Masters in the UK from Kenya?", retriever,
                  policy=EscalationPolicy(min_confidence=0.60))
    assert out["abstained"] is False
    assert out["cited_question"] is not None


def test_no_level_named_anywhere_is_unaffected():
    retriever = _Retriever(0.80, question="What are the entry requirements?")
    out = respond("What are the entry requirements?", retriever,
                  policy=EscalationPolicy(min_confidence=0.60))
    assert out["abstained"] is False


def test_level_mismatch_is_named_in_the_debug_decision_reason(caplog):
    retriever = _Retriever(0.80, question="What do I need for a Masters at UCLan from Kenya?")
    with caplog.at_level(logging.DEBUG, logger="chatbot.responder"):
        respond(REAL_QUERY, retriever, policy=EscalationPolicy(min_confidence=0.60))
    msg = next(r.getMessage() for r in caplog.records if r.name == "chatbot.responder")
    assert "level_mismatch" in msg


# --------------------------------------------------------------------------- #
# 2. classifier-confidence routing on abstain
# --------------------------------------------------------------------------- #
def test_abstain_category_falls_back_when_classifier_is_at_or_below_uniform(monkeypatch):
    monkeypatch.setattr("chatbot.classifier.predict_distribution",
                        lambda query: [("Application Process", 0.111),
                                      ("Accommodation", 0.111), ("Fees & Funding", 0.111)])
    retriever = _Retriever(0.0, has_hits=False)
    out = respond("vague question", retriever, policy=EscalationPolicy(min_confidence=0.60))
    assert out["abstained"] is True
    assert out["category"] == "General Enquiries"


def test_abstain_category_uses_the_classifier_when_meaningfully_above_uniform(monkeypatch):
    monkeypatch.setattr("chatbot.classifier.predict_distribution",
                        lambda query: [("Scholarships", 0.57), ("Fees & Funding", 0.20),
                                      ("General Enquiries", 0.05)])
    retriever = _Retriever(0.0, has_hits=False)
    out = respond("what scholarships are available", retriever,
                  policy=EscalationPolicy(min_confidence=0.60))
    assert out["category"] == "Scholarships"


def test_abstain_category_falls_back_when_classifier_errors(monkeypatch):
    def _raise(query):
        raise RuntimeError("no model")
    monkeypatch.setattr("chatbot.classifier.predict_distribution", _raise)
    retriever = _Retriever(0.0, has_hits=False)
    out = respond("anything", retriever, policy=EscalationPolicy(min_confidence=0.60))
    assert out["category"] == "General Enquiries"
