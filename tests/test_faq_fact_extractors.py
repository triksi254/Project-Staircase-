"""processors.faq_fact_extractors: regex extraction for the FAQ categories
``requirements_extractor`` doesn't cover (Fees & Funding, Accommodation,
Visa & Immigration, Application Process).

Same pattern as the existing, canonical ``processors.requirements_extractor``
(flattened body text, best-effort regex, ``None`` when nothing matches) --
written red-first against a module that doesn't exist yet.
"""
from __future__ import annotations

from processors.faq_fact_extractors import (
    EXTRACTORS,
    extract_accommodation_info,
    extract_application_process_info,
    extract_fees_info,
    extract_visa_info,
    resolve_extractor,
)


def test_extract_fees_info_finds_a_tuition_figure():
    text = ("International postgraduate tuition fees for 2026/27 are "
            "GBP 14,500 per year, payable in two instalments.")
    result = extract_fees_info(text)
    assert result["fees_info"] is not None
    assert "14,500" in result["fees_info"]


def test_extract_fees_info_none_when_absent():
    assert extract_fees_info("This page has nothing about money at all.")["fees_info"] is None


def test_extract_accommodation_info_finds_housing_text():
    text = "University halls of residence are available from GBP 120 per week, on campus."
    result = extract_accommodation_info(text)
    assert result["accommodation_info"] is not None
    assert "halls" in result["accommodation_info"].lower()


def test_extract_visa_info_finds_student_visa_text():
    text = ("International students from Kenya will usually need a Student visa "
            "(Tier 4) sponsored by the university to study in the UK.")
    result = extract_visa_info(text)
    assert result["visa_info"] is not None
    assert "visa" in result["visa_info"].lower()


def test_extract_application_process_info_finds_deadline_text():
    text = "Applications for September entry should be submitted by 30 June via UCAS."
    result = extract_application_process_info(text)
    assert result["application_process_info"] is not None
    assert "applications" in result["application_process_info"].lower()


def test_each_extractor_returns_only_its_own_declared_keys():
    for fn in (extract_fees_info, extract_accommodation_info,
               extract_visa_info, extract_application_process_info):
        out = fn("")
        assert all(v is None for v in out.values())


def test_registry_covers_all_four_new_extractors_plus_requirements():
    assert set(EXTRACTORS) == {
        "requirements", "fees", "accommodation", "visa", "application_process"}


def test_resolve_extractor_returns_the_callable():
    fn = resolve_extractor("fees")
    assert fn is extract_fees_info


def test_resolve_extractor_raises_on_unknown_name():
    import pytest
    with pytest.raises(KeyError):
        resolve_extractor("not_a_real_extractor")
