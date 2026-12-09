"""Qualification-level mismatch guard: entry/course level vs. a retrieved match.

Added 2026-12-10 after the persona-benchmark transcript (LEAD-20261209-0003,
turn 1) showed a confident (0.602, above the 0.60 gate) retrieval hit answer
a BSc-level question with a Masters-specific FAQ ("What do I need for a
Masters at UCLan from Kenya?") -- semantically close (both "entry
requirements from Kenya"), factually wrong level.

Like ``chatbot.intent_guard``, this never touches retrieval scores (so the
tagged H1 evaluation artifacts in ``artifacts/compare_gold_*.json`` are
untouched); it only forces an abstention on a detected mismatch, exactly the
same role ``force_abstain`` already plays in ``chatbot.responder.respond``.
"""
from __future__ import annotations

import re
from typing import Optional

#: Deliberately only the three levels distinct enough to matter for entry
#: requirements (bachelor vs master vs PhD); "foundation"/"diploma" aren't
#: checked here since they're rarely confused with one another in a query.
_LEVEL_PATTERNS = (
    ("bachelor", re.compile(r"(?i)\b(?:bachelor'?s?|bsc|b\.?a\.?|beng|undergraduate)\b")),
    ("master", re.compile(r"(?i)\b(?:master'?s?|msc|m\.?a\.?|mba|meng|postgraduate)\b")),
    ("phd", re.compile(r"(?i)\b(?:phd|ph\.?d\.?|doctorate|doctoral)\b")),
)


def detect_level(text: str) -> Optional[str]:
    """The single degree level named in *text*, or ``None``.

    ``None`` both when no level word appears, and when more than one
    distinct level appears (e.g. "a bachelor's and a master's") --
    disambiguating which one a query is actually about is not this guard's
    job; it only acts when the signal is unambiguous.
    """
    found = {level for level, pat in _LEVEL_PATTERNS if pat.search(text or "")}
    return next(iter(found)) if len(found) == 1 else None


def is_level_mismatch(query: str, entry_question: str) -> bool:
    """True when both *query* and *entry_question* name a level and they
    differ -- a likely right-topic, wrong-level answer."""
    q_level = detect_level(query)
    e_level = detect_level(entry_question)
    return bool(q_level and e_level and q_level != e_level)
