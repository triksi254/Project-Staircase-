"""chatbot.level_guard: a confident-looking answer can still be the wrong
*level* of FAQ. The 2026-12-10 persona benchmark (LEAD-20261209-0003, turn 1)
showed exactly this: a BSc Nursing question retrieved "What do I need for a
Masters at UCLan from Kenya?" at 0.602 (above the 0.60 gate) -- right topic
(entry requirements from Kenya), wrong level.

Like chatbot.intent_guard, this never touches retrieval scores (the tagged
H1 evaluation artifacts are untouched); it only forces an abstention on a
detected mismatch. Written red-first against a module that doesn't exist yet.
"""
from __future__ import annotations

from chatbot.level_guard import detect_level, is_level_mismatch

REAL_QUERY = ("I'm an international student from Kenya interested in BSc "
              "Nursing. What are the entry requirements and English "
              "language options")
REAL_WRONG_ENTRY = "What do I need for a Masters at UCLan from Kenya?"


def test_detect_level_bachelor():
    assert detect_level("I want to do a BSc in Nursing") == "bachelor"
    assert detect_level("my undergraduate degree") == "bachelor"


def test_detect_level_master():
    assert detect_level("the MSc Data Science programme") == "master"
    assert detect_level("a postgraduate taught course") == "master"


def test_detect_level_phd():
    assert detect_level("I want to do a PhD in Chemistry") == "phd"


def test_detect_level_none_when_no_level_word():
    assert detect_level("What are the entry requirements?") is None
    assert detect_level("") is None


def test_detect_level_none_when_ambiguous_multiple_levels():
    assert detect_level("I have a bachelor's and want to do a master's") is None


def test_is_level_mismatch_on_the_real_persona_case():
    assert is_level_mismatch(REAL_QUERY, REAL_WRONG_ENTRY) is True


def test_is_level_mismatch_false_when_levels_agree():
    assert is_level_mismatch("What do I need for a Masters from Kenya?",
                             "What do I need for a Masters at UCLan from Kenya?") is False


def test_is_level_mismatch_false_when_either_side_names_no_level():
    assert is_level_mismatch("What are the entry requirements?", REAL_WRONG_ENTRY) is False
    assert is_level_mismatch(REAL_QUERY, "What are the entry requirements?") is False
