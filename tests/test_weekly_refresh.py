"""scripts/weekly_refresh.py: thin wrapper over scrape_faq_facts.run().

No network: monkeypatches run() itself, since the orchestration logic it
wraps is already fully tested in tests/test_scrape_faq_facts.py.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "weekly_refresh.py"


def _load():
    spec = importlib.util.spec_from_file_location("weekly_refresh", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_main_reports_zero_written_cleanly(monkeypatch, capsys):
    m = _load()
    monkeypatch.setattr(m, "run", lambda: [])
    assert m.main([]) == 0
    assert "No new or changed facts" in capsys.readouterr().out


def test_main_lists_the_review_command_for_each_written_file(monkeypatch, capsys):
    m = _load()
    monkeypatch.setattr(m, "run", lambda: [Path("data/faq_candidates/bcu_x.json")])
    assert m.main([]) == 0
    out = capsys.readouterr().out
    assert "review_faq_candidates.py --candidates data" in out
