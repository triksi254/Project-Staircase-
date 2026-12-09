"""scripts/scrape_faq_facts.py: config-driven orchestration tying the scraper,
the extract_mode=facts dispatch, and the candidate generator together.

No real network/Playwright anywhere here -- scrape_institution_facts takes an
injectable scraper factory, exactly so this stays testable. Written red-first
against a script that doesn't exist yet.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "scrape_faq_facts.py"


def _load():
    spec = importlib.util.spec_from_file_location("scrape_faq_facts", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m = _load()


class _StubScraper:
    """Returns canned items for one URL, empty for the rest -- no network."""

    def __init__(self, good_url, items):
        self.good_url = good_url
        self.items = items
        self.closed = False

    def scrape(self, url=None):
        return self.items if url == self.good_url else []

    def close(self):
        self.closed = True


def test_institution_short_name_maps_scraper_keys_to_corpus_names():
    assert m.institution_short_name("birmingham_city_university") == "BCU"
    assert m.institution_short_name("hertfordshire_university") == "Herts"


def test_institution_short_name_falls_back_to_the_key_itself():
    assert m.institution_short_name("not_a_mapped_key") == "not_a_mapped_key"


def test_facts_sources_from_config_filters_to_extract_mode_facts():
    cfg = {
        "aston_university": {"data_sources": {
            "courses": {"type": "html"},
        }},
        "birmingham_city_university": {"data_sources": {
            "kenya_requirements": {"extract_mode": "facts", "url": "https://x"},
        }},
    }
    sources = m.facts_sources_from_config(cfg)
    assert sources == [("birmingham_city_university", "kenya_requirements",
                        cfg["birmingham_city_university"]["data_sources"]["kenya_requirements"])]


def test_scrape_institution_facts_tries_alt_urls_in_order():
    source_cfg = {"url": "https://x/main", "alt_urls": ["https://x/alt1", "https://x/alt2"]}
    good_items = [{"english_language_requirement": "IELTS 6.5"}]

    def factory(institution, data_type):
        return _StubScraper("https://x/alt1", good_items)

    facts, used_url = m.scrape_institution_facts(
        "birmingham_city_university", "kenya_requirements",
        source_cfg=source_cfg, scraper_factory=factory)
    assert facts == good_items[0]
    assert used_url == "https://x/alt1"


def test_scrape_institution_facts_returns_empty_when_every_url_fails():
    source_cfg = {"url": "https://x/main", "alt_urls": ["https://x/alt1"]}

    def factory(institution, data_type):
        return _StubScraper("https://never/matches", [{"x": "y"}])

    facts, used_url = m.scrape_institution_facts(
        "birmingham_city_university", "kenya_requirements",
        source_cfg=source_cfg, scraper_factory=factory)
    assert facts == {} and used_url is None


def test_scrape_institution_facts_closes_every_scraper_it_tries():
    source_cfg = {"url": "https://x/main", "alt_urls": ["https://x/alt1"]}
    made = []

    def factory(institution, data_type):
        s = _StubScraper("https://x/alt1", [{"a": "b"}])
        made.append(s)
        return s

    m.scrape_institution_facts("k", "d", source_cfg=source_cfg, scraper_factory=factory)
    assert all(s.closed for s in made)


def test_generate_and_write_candidates_writes_a_staging_file(tmp_path):
    out_dir = tmp_path / "candidates"
    manifest = tmp_path / "manifest.json"
    path = m.generate_and_write_candidates(
        institution_key="birmingham_city_university",
        source_url="https://bcu.ac.uk/kenya",
        facts={"english_language_requirement": "IELTS 6.5 overall."},
        out_dir=out_dir, manifest_path=manifest)
    assert path is not None and path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[0]["institution"] == "BCU"


def test_generate_and_write_candidates_returns_none_when_everything_is_a_dup(tmp_path):
    out_dir = tmp_path / "candidates"
    manifest = tmp_path / "manifest.json"
    facts = {"english_language_requirement": "IELTS 6.5 overall."}
    first = m.generate_and_write_candidates(
        institution_key="birmingham_city_university", source_url="https://x",
        facts=facts, out_dir=out_dir, manifest_path=manifest)
    assert first is not None
    # Mark it as already processed (as review_faq_candidates.py would after merge).
    from review_faq_candidates import load_candidates, record_processed
    record_processed(manifest, load_candidates(first), corpus_index_start=0)
    second = m.generate_and_write_candidates(
        institution_key="birmingham_city_university", source_url="https://x",
        facts=facts, out_dir=out_dir, manifest_path=manifest)
    assert second is None


def test_generate_and_write_candidates_none_when_no_facts_found(tmp_path):
    result = m.generate_and_write_candidates(
        institution_key="birmingham_city_university", source_url="https://x",
        facts={}, out_dir=tmp_path / "candidates", manifest_path=tmp_path / "manifest.json")
    assert result is None
