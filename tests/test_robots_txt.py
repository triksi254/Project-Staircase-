"""BaseScraper must respect robots.txt (previously entirely unchecked).

Written red-first: these fail against the pre-fix BaseScraper, which has no
robots.txt handling at all.
"""
from __future__ import annotations

import urllib.robotparser

import pytest

from scrapers.base_scraper import BaseScraper


class _Scraper(BaseScraper):
    SCRAPER_NAME = "test"

    def fetch_page(self, url):
        return "<html></html>"

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _clear_robots_cache():
    from scrapers import base_scraper
    base_scraper._ROBOTS_CACHE.clear()
    yield
    base_scraper._ROBOTS_CACHE.clear()


def _parser_from_text(url, text):
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(url)
    rp.parse(text.splitlines())
    return rp


def test_disallowed_path_is_not_fetched(monkeypatch):
    scraper = _Scraper("aston_university", "courses")
    monkeypatch.setattr(
        scraper, "_get_robot_parser",
        lambda base: _parser_from_text(
            "https://example.ac.uk/robots.txt",
            "User-agent: *\nDisallow: /private/\n"))
    assert scraper._is_allowed("https://example.ac.uk/private/page") is False
    assert scraper._is_allowed("https://example.ac.uk/public/page") is True


def test_missing_robots_txt_fails_open(monkeypatch):
    """Can't fetch/parse robots.txt -> allow (don't block the whole scrape)."""
    scraper = _Scraper("aston_university", "courses")
    monkeypatch.setattr(scraper, "_get_robot_parser", lambda base: None)
    assert scraper._is_allowed("https://example.ac.uk/anything") is True


def test_setting_can_disable_robots_check(monkeypatch):
    scraper = _Scraper("aston_university", "courses")
    scraper.settings.RESPECT_ROBOTS_TXT = False
    monkeypatch.setattr(
        scraper, "_get_robot_parser",
        lambda base: _parser_from_text(
            "https://example.ac.uk/robots.txt", "User-agent: *\nDisallow: /\n"))
    assert scraper._is_allowed("https://example.ac.uk/anything") is True


def test_scrape_pages_skips_disallowed_start_url(monkeypatch):
    """_scrape_pages must consult _is_allowed before fetching, not just store it."""
    scraper = _Scraper("aston_university", "courses")
    monkeypatch.setattr(scraper, "_is_allowed", lambda url: False)
    calls = []
    monkeypatch.setattr(scraper, "fetch_page", lambda url: calls.append(url) or "<html></html>")
    scraper._scrape_pages("https://example.ac.uk/disallowed")
    assert calls == [], "fetch_page must not be called for a disallowed URL"
    assert scraper._errors and scraper._errors[-1]["type"] == "robots_disallowed"


def test_robots_cache_is_keyed_per_domain():
    from scrapers.base_scraper import _ROBOTS_CACHE
    scraper = _Scraper("aston_university", "courses")
    rp = _parser_from_text("https://example.ac.uk/robots.txt", "User-agent: *\nAllow: /\n")
    _ROBOTS_CACHE["https://example.ac.uk/robots.txt"] = rp
    # Same domain, different path -> cache hit, no fresh fetch attempted.
    got = scraper._get_robot_parser("https://example.ac.uk/some/page")
    assert got is rp
