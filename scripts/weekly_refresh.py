"""Weekly FAQ-source refresh: the proposal's "weekly refresh" objective,
previously undone (see README's Deviations table).

Thin wrapper over scripts/scrape_faq_facts.py: re-scrapes every configured
``extract_mode: facts`` source and stages any genuinely new/changed facts as
draft candidates. It never touches data/faq_corpus.json itself -- a human
still reviews every batch via scripts/review_faq_candidates.py. An unchanged
page re-scraped this way costs one HTTP/Playwright fetch and nothing else:
generate_and_write_candidates' dedup (keyed on each field's content hash)
means no file is written and nobody has to re-review it.

This is not installed as an actual scheduled task by this change -- running
it on a schedule is an environment decision (cron, Windows Task Scheduler,
etc.), not something to silently configure on your machine. To schedule it:

  cron (Linux/Mac), e.g. every Monday 03:00:
    0 3 * * 1  cd /path/to/Scrapper && venv/bin/python scripts/weekly_refresh.py

  Windows Task Scheduler:
    schtasks /create /tn "FAQRefresh" /sc weekly /d MON /st 03:00 ^
      /tr "C:\\path\\to\\venv\\Scripts\\python.exe C:\\path\\to\\scripts\\weekly_refresh.py"

Usage:
    python scripts/weekly_refresh.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from scrape_faq_facts import run  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    written = run()
    if written:
        print("\n%d institution(s) have new candidates staged for review:" % len(written))
        for path in written:
            print("  python scripts/review_faq_candidates.py --candidates %s" % path)
    else:
        print("\nNo new or changed facts this run -- nothing staged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
