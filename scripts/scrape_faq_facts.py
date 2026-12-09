"""Config-driven FAQ-fact scraping: the pipeline that didn't exist before.

Ties together three pieces, each already built and tested on its own:
  - config/institutions.yaml's ``extract_mode: facts`` data sources
  - scrapers.base_scraper.BaseScraper.extract_facts / the SmartScraper routing
  - faq.faq_candidate_generator, which turns extracted facts into draft FAQ
    entries

This replaces what used to be three separate one-off scripts
(scrape_all_universities.py, scrape_fix_remaining.py, scrape_aston_kenya.py)
for the institutions configured below. It only ever writes *draft* candidates
to data/faq_candidates/ -- see scripts/review_faq_candidates.py for the
human-reviewed merge into data/faq_corpus.json.

This script makes real HTTP/Playwright requests against live university
sites when run directly. It is not run automatically as part of this change;
verify the configured URLs/selectors against the live sites first.

Usage:
    python scripts/scrape_faq_facts.py                      # all configured institutions
    python scripts/scrape_faq_facts.py --institution birmingham_city_university
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# scripts/ has no __init__.py (established convention in this repo -- see
# scripts/diagnose_v3.py and friends); import its sibling as a plain module
# by putting this directory on sys.path, rather than a package-qualified import.
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

DEFAULT_OUT_DIR = ROOT / "data" / "faq_candidates"
DEFAULT_MANIFEST = DEFAULT_OUT_DIR / ".processed_hashes.json"

#: scraper institution key (config/institutions.yaml) -> the short name
#: data/faq_corpus.json already uses for that institution. Falls back to the
#: key itself for anything not listed (e.g. a newly-added institution before
#: this mapping is updated) rather than raising.
INSTITUTION_SHORT_NAMES = {
    "aston_university": "Aston",
    "birmingham_city_university": "BCU",
    "salford_university": "Salford",
    "robert_gordon_university": "RGU",
    "south_wales_university": "USW",
    "central_lancashire_university": "UCLan",
    "hertfordshire_university": "Herts",
}


def institution_short_name(institution_key: str) -> str:
    return INSTITUTION_SHORT_NAMES.get(institution_key, institution_key)


def facts_sources_from_config(
    institutions_cfg: Dict[str, Any],
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """``(institution_key, data_type, source_cfg)`` for every configured
    ``extract_mode: facts`` data source, across every institution."""
    out = []
    for institution_key, inst_cfg in institutions_cfg.items():
        for data_type, source_cfg in inst_cfg.get("data_sources", {}).items():
            if source_cfg.get("extract_mode") == "facts":
                out.append((institution_key, data_type, source_cfg))
    return out


def _default_scraper_factory(institution_key: str, data_type: str):
    from scrapers.smart_scraper import SmartScraper
    return SmartScraper(institution_key, data_type)


def scrape_institution_facts(
    institution_key: str,
    data_type: str,
    *,
    source_cfg: Dict[str, Any],
    scraper_factory: Optional[Callable[[str, str], Any]] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Try ``url`` then each of ``alt_urls`` in turn; return the facts dict
    from the first URL that yields anything, plus which URL that was.

    Mirrors the one-off scrape_all_universities.py's behaviour (try the
    primary URL, fall back to alternates, stop at the first success) but
    through the config-driven SmartScraper/BaseScraper path instead of a
    hand-rolled Playwright flow -- so retry, rate-limiting and robots.txt all
    apply uniformly. Returns ``({}, None)`` if every URL yields nothing.
    """
    factory = scraper_factory or _default_scraper_factory
    urls = [source_cfg["url"]] + list(source_cfg.get("alt_urls", []))
    for url in urls:
        scraper = factory(institution_key, data_type)
        try:
            items = scraper.scrape(url=url)
        finally:
            scraper.close()
        if items:
            return items[0], url
    return {}, None


def generate_and_write_candidates(
    *,
    institution_key: str,
    source_url: str,
    facts: Dict[str, Any],
    out_dir: Path,
    manifest_path: Path,
) -> Optional[Path]:
    """Generate draft candidates and stage them, skipping already-reviewed ones.

    Returns ``None`` (writes nothing) when there are no facts, or when every
    candidate's source_hash is already in the manifest (an unchanged
    re-scrape) -- so a human is only ever asked to look at something new.
    """
    from faq.faq_candidate_generator import generate_candidates
    from review_faq_candidates import filter_new, load_processed_hashes

    if not facts:
        return None
    candidates = generate_candidates(
        institution=institution_short_name(institution_key),
        source_url=source_url, facts=facts)
    processed = load_processed_hashes(manifest_path)
    fresh = filter_new(candidates, processed)
    if not fresh:
        return None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = out_dir / ("%s_%s.json" % (institution_key, ts))
    path.write_text(json.dumps(fresh, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def run(
    institution_keys: Optional[List[str]] = None,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> List[Path]:
    """Scrape every configured facts source (or just *institution_keys*),
    staging a candidates file per institution that produced anything new."""
    from config.settings import get_institutions

    sources = facts_sources_from_config(get_institutions())
    if institution_keys:
        wanted = set(institution_keys)
        sources = [s for s in sources if s[0] in wanted]

    written = []
    for institution_key, data_type, source_cfg in sources:
        facts, used_url = scrape_institution_facts(
            institution_key, data_type, source_cfg=source_cfg)
        if not facts:
            print("no facts extracted for %s/%s" % (institution_key, data_type))
            continue
        path = generate_and_write_candidates(
            institution_key=institution_key, source_url=used_url, facts=facts,
            out_dir=out_dir, manifest_path=manifest_path)
        if path:
            print("wrote %s" % path)
            written.append(path)
        else:
            print("%s/%s: nothing new (already reviewed)" % (institution_key, data_type))
    return written


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--institution", action="append", default=None,
                    help="Limit to one institution key (repeatable). Default: all configured.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args(argv)

    written = run(args.institution, out_dir=args.out_dir, manifest_path=args.manifest)
    print("%d candidate file(s) written" % len(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
