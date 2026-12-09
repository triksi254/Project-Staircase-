"""JavaScriptScraper must expand accordions before capturing page content when
a data source is configured with ``click_accordions: true`` -- previously
``scrapers.page_interaction.click_accordions`` was only ever called by hand
from the one-off Kenya-requirements scripts, never from the config-driven
scraper. Written red-first with a fake Playwright page (no real browser).
"""
from __future__ import annotations

from scrapers.js_scraper import JavaScriptScraper


class _FakePage:
    def __init__(self):
        self.calls = []

    def goto(self, url, wait_until=None, timeout=None):
        self.calls.append(("goto", url))
        return None

    def wait_for_selector(self, *a, **k):
        pass

    def wait_for_timeout(self, ms):
        self.calls.append(("wait", ms))

    def query_selector_all(self, selector):
        return []

    def content(self):
        return "<html>rendered</html>"


def _scraper_with_fake_page(source_cfg):
    scraper = JavaScriptScraper("bcu", "kenya_requirements")
    scraper.source_cfg = source_cfg
    page = _FakePage()
    scraper._browser = (None, None, None, page)
    return scraper, page


def test_click_accordions_called_when_configured(monkeypatch):
    scraper, page = _scraper_with_fake_page({"click_accordions": True})
    calls = []
    monkeypatch.setattr("scrapers.js_scraper.click_accordions",
                        lambda p, **k: calls.append(p) or 0)
    scraper.fetch_page("https://bcu.ac.uk/kenya")
    assert calls == [page]


def test_click_accordions_not_called_when_not_configured(monkeypatch):
    scraper, page = _scraper_with_fake_page({})
    calls = []
    monkeypatch.setattr("scrapers.js_scraper.click_accordions",
                        lambda p, **k: calls.append(p) or 0)
    scraper.fetch_page("https://bcu.ac.uk/kenya")
    assert calls == []


def test_fetch_page_still_returns_rendered_html(monkeypatch):
    scraper, page = _scraper_with_fake_page({"click_accordions": True})
    monkeypatch.setattr("scrapers.js_scraper.click_accordions", lambda p, **k: 2)
    html = scraper.fetch_page("https://bcu.ac.uk/kenya")
    assert html == "<html>rendered</html>"
