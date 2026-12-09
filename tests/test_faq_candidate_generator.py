"""faq.faq_candidate_generator: extracted page facts -> draft FAQ entries.

Pure and deterministic: no network, no file I/O. Written red-first against a
module that doesn't exist yet. The generator never writes to
data/faq_corpus.json itself -- see scripts/review_faq_candidates.py for the
human-reviewed merge step.
"""
from __future__ import annotations

from faq.faq_candidate_generator import (
    FIELD_TEMPLATES,
    generate_candidates,
    source_hash,
)

FACTS = {
    "postgraduate_entry_requirement": "A 2:2 honours degree or equivalent.",
    "english_language_requirement": "IELTS 6.5 overall, no band below 6.0.",
    "foundation_requirement": None,          # absent on this page
    "contact_info": "",                      # extractor found nothing (falsy)
}


def test_one_candidate_per_non_empty_field():
    out = generate_candidates(institution="BCU", source_url="https://bcu.ac.uk/x",
                              facts=FACTS)
    assert len(out) == 2
    fields = {c["source_field"] for c in out}
    assert fields == {"postgraduate_entry_requirement", "english_language_requirement"}


def test_absent_and_empty_fields_are_skipped():
    out = generate_candidates(institution="BCU", source_url="https://bcu.ac.uk/x",
                              facts=FACTS)
    fields = {c["source_field"] for c in out}
    assert "foundation_requirement" not in fields
    assert "contact_info" not in fields


def test_candidate_shape_matches_the_corpus_schema_plus_provenance():
    out = generate_candidates(institution="BCU", source_url="https://bcu.ac.uk/x",
                              facts=FACTS)
    c = next(c for c in out if c["source_field"] == "english_language_requirement")
    assert c["question"] == "What English language requirements does BCU require?"
    assert c["answer"] == "IELTS 6.5 overall, no band below 6.0."
    assert c["category"] == "English Language"
    assert c["institution"] == "BCU"
    assert "english" in [k.lower() for k in c["keywords"]]
    assert c["source_url"] == "https://bcu.ac.uk/x"
    assert c["status"] == "pending_review"
    assert c["source_hash"] == source_hash(c["answer"])


def test_question_template_substitutes_the_institution_name():
    out = generate_candidates(institution="Robert Gordon University",
                              source_url="https://rgu.ac.uk/x",
                              facts={"fees_info": "£14,500 per year."})
    assert out[0]["question"] == "How much are the tuition fees at Robert Gordon University?"


def test_unknown_field_name_is_silently_skipped_not_an_error():
    out = generate_candidates(institution="BCU", source_url="https://bcu.ac.uk/x",
                              facts={"some_future_field_not_yet_templated": "text"})
    assert out == []


def test_source_hash_is_deterministic_and_content_sensitive():
    assert source_hash("IELTS 6.5") == source_hash("IELTS 6.5")
    assert source_hash("IELTS 6.5") != source_hash("IELTS 7.0")


def test_source_hash_ignores_leading_trailing_whitespace():
    assert source_hash("IELTS 6.5") == source_hash("  IELTS 6.5  \n")


def test_every_field_template_has_a_known_corpus_category():
    known = {"Program Details", "Fees & Funding", "Entry Requirements", "Accommodation",
             "Scholarships", "English Language", "Visa & Immigration",
             "Application Process", "General Enquiries"}
    for field_name, tpl in FIELD_TEMPLATES.items():
        assert tpl["category"] in known, field_name
        assert "{institution}" in tpl["question"], field_name
