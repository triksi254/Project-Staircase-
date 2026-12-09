"""scripts/review_faq_candidates.py: the human-in-the-loop merge step.

data/faq_corpus.json is positionally indexed (evaluation/gold_queries*.json
reference entries by list position via gold_id), so every test here asserts
append-only: existing entries never move, never change, and new ones always
land at the end in order. Written red-first against a script that doesn't
exist yet.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "review_faq_candidates.py"


def _load():
    spec = importlib.util.spec_from_file_location("review_faq_candidates", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m = _load()
append_to_corpus = _m.append_to_corpus
filter_new = _m.filter_new
load_candidates = _m.load_candidates
load_processed_hashes = _m.load_processed_hashes
record_processed = _m.record_processed
review = _m.review

EXISTING = [
    {"question": "Q1", "answer": "A1", "keywords": ["k1"],
     "category": "Program Details", "institution": "General"},
    {"question": "Q2", "answer": "A2", "keywords": ["k2"],
     "category": "Fees & Funding", "institution": "Aston"},
]

CANDIDATE = {
    "question": "What English language requirements does BCU require?",
    "answer": "IELTS 6.5 overall.",
    "keywords": ["english", "ielts"],
    "category": "English Language",
    "institution": "BCU",
    "source_url": "https://bcu.ac.uk/x",
    "source_field": "english_language_requirement",
    "source_hash": "abc123",
    "scraped_at": "2026-01-01T00:00:00+00:00",
    "status": "pending_review",
}


def _write_corpus(tmp_path, entries):
    path = tmp_path / "faq_corpus.json"
    path.write_text(json.dumps({"faqs": entries}, indent=2), encoding="utf-8")
    return path


def test_load_candidates_reads_a_list_or_wrapped_dict(tmp_path):
    p = tmp_path / "candidates.json"
    p.write_text(json.dumps([CANDIDATE]), encoding="utf-8")
    assert load_candidates(p) == [CANDIDATE]

    p2 = tmp_path / "candidates_wrapped.json"
    p2.write_text(json.dumps({"candidates": [CANDIDATE]}), encoding="utf-8")
    assert load_candidates(p2) == [CANDIDATE]


def test_filter_new_skips_already_processed_hashes():
    processed = {"abc123": {"merged_at": "2026-01-01T00:00:00+00:00"}}
    assert filter_new([CANDIDATE], processed) == []
    assert filter_new([CANDIDATE], {}) == [CANDIDATE]


def test_append_to_corpus_preserves_existing_entries_unchanged(tmp_path):
    corpus_path = _write_corpus(tmp_path, EXISTING)
    n = append_to_corpus(corpus_path, [CANDIDATE])
    assert n == 1
    data = json.loads(corpus_path.read_text(encoding="utf-8"))
    assert data["faqs"][:2] == EXISTING, "existing entries must never change"
    assert len(data["faqs"]) == 3


def test_append_to_corpus_strips_staging_only_fields(tmp_path):
    corpus_path = _write_corpus(tmp_path, EXISTING)
    append_to_corpus(corpus_path, [CANDIDATE])
    data = json.loads(corpus_path.read_text(encoding="utf-8"))
    new_entry = data["faqs"][-1]
    assert set(new_entry) == {"question", "answer", "keywords", "category", "institution"}
    assert new_entry["question"] == CANDIDATE["question"]


def test_append_to_corpus_is_a_no_op_for_an_empty_accepted_list(tmp_path):
    corpus_path = _write_corpus(tmp_path, EXISTING)
    n = append_to_corpus(corpus_path, [])
    assert n == 0
    assert json.loads(corpus_path.read_text(encoding="utf-8"))["faqs"] == EXISTING


def test_record_processed_then_load_round_trips(tmp_path):
    manifest_path = tmp_path / "processed_hashes.json"
    record_processed(manifest_path, [CANDIDATE], corpus_index_start=2)
    loaded = load_processed_hashes(manifest_path)
    assert "abc123" in loaded
    assert loaded["abc123"]["institution"] == "BCU"
    assert loaded["abc123"]["corpus_index"] == 2
    assert loaded["abc123"]["status"] == "merged"


def test_record_processed_tracks_rejections_too(tmp_path):
    """A rejected draft must not be re-shown on an unchanged re-scrape."""
    manifest_path = tmp_path / "processed_hashes.json"
    rejected_candidate = {**CANDIDATE, "source_hash": "def456"}
    record_processed(manifest_path, [], [rejected_candidate], corpus_index_start=0)
    loaded = load_processed_hashes(manifest_path)
    assert loaded["def456"]["status"] == "rejected"
    assert loaded["def456"]["corpus_index"] is None
    assert filter_new([rejected_candidate], loaded) == []


def test_load_processed_hashes_missing_file_is_empty(tmp_path):
    assert load_processed_hashes(tmp_path / "does_not_exist.json") == {}


def test_review_accepts_rejects_and_edits():
    decisions = iter(["a", "r"])
    edits = {}
    accepted, rejected = review(
        [CANDIDATE, {**CANDIDATE, "source_hash": "def456", "answer": "other"}],
        decide=lambda c: next(decisions), edit=lambda c: edits.setdefault(c["source_hash"], c))
    assert [c["source_hash"] for c in accepted] == ["abc123"]
    assert [c["source_hash"] for c in rejected] == ["def456"]


def test_review_edit_decision_applies_the_edit_before_accepting():
    decisions = iter(["e"])
    accepted, rejected = review(
        [CANDIDATE], decide=lambda c: next(decisions),
        edit=lambda c: {**c, "answer": "corrected answer"})
    assert accepted[0]["answer"] == "corrected answer"
    assert rejected == []
