"""BaseScraper's new 'facts' extract_mode: whole-page-text regex extraction,
for data sources that are one page of prose (requirements/fees/visa/...)
rather than a repeated list of course/accommodation cards.

Written red-first: extract_items() currently only knows the CSS-container
item-list path (tested in tests/test_scrapers.py), with no dispatch on
extract_mode at all.
"""
from __future__ import annotations

from scrapers.base_scraper import BaseScraper

PAGE_HTML = """
<html><body>
  <nav>Skip to content</nav>
  <h1>Study at Example University</h1>
  <p>Our MSc programmes require a 2:2 honours degree or equivalent.</p>
  <p>The English language requirement is IELTS 6.5 overall, with no band below 6.0.</p>
</body></html>
"""


class _FactsScraper(BaseScraper):
    SCRAPER_NAME = "test"

    def __init__(self, *args, extract_mode="facts", extractors=("requirements",), **kwargs):
        super().__init__(*args, **kwargs)
        self.source_cfg = {"extract_mode": extract_mode, "extractors": list(extractors)}

    def fetch_page(self, url):
        return PAGE_HTML

    def close(self):
        pass


def test_facts_mode_returns_one_item_with_extracted_fields():
    scraper = _FactsScraper("bcu", "kenya_requirements")
    items = scraper.extract_items(PAGE_HTML, "https://bcu.ac.uk/kenya")
    assert len(items) == 1
    item = items[0]
    assert item["source_url"] == "https://bcu.ac.uk/kenya"
    assert item["postgraduate_entry_requirement"] is not None
    assert item["english_language_requirement"] is not None


def test_facts_mode_runs_every_configured_extractor():
    scraper = _FactsScraper("bcu", "fees", extractors=("requirements", "fees"))
    html = PAGE_HTML.replace("</body>", "<p>Tuition fees are GBP 14,500 per year.</p></body>")
    items = scraper.extract_items(html, "https://bcu.ac.uk/fees")
    assert items[0]["fees_info"] is not None
    assert items[0]["postgraduate_entry_requirement"] is not None


def test_facts_mode_returns_empty_list_when_nothing_extracted():
    scraper = _FactsScraper("bcu", "kenya_requirements")
    items = scraper.extract_items("<html><body><p>Nothing relevant here.</p></body></html>",
                                  "https://bcu.ac.uk/x")
    assert items == []


class _ItemScraper(BaseScraper):
    """Minimal CSS-item scraper, mirroring tests/test_scrapers.py::_TestScraper,
    to confirm the facts-mode dispatch leaves the existing path untouched."""

    SCRAPER_NAME = "test"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selectors_cfg = {"container": ".course-item",
                              "fields": {"title": "h2.course-title::text"}}

    def fetch_page(self, url):
        return ""

    def close(self):
        pass


def test_item_mode_is_unaffected_default_behaviour():
    """No extract_mode configured -> falls back to the existing CSS-item path."""
    item_scraper = _ItemScraper("aston_university", "courses")
    assert item_scraper.source_cfg.get("extract_mode") != "facts"
    items = item_scraper.extract_items(
        '<div class="course-item"><h2 class="course-title">X</h2></div>',
        "https://aston.ac.uk")
    assert len(items) == 1 and items[0]["title"] == "X"
