"""Regression guard for the persona-benchmark finding (2026-12-10): a
deliberately low-intent "just browsing" test persona (LEAD-20261209-0004)
scored 83.5% ML-probability-Warm under lead_model_rf_full.pkl, because that
model derives 71% of its importance from engagement features (word count,
turn count, category entropy) that are present only in synthetic training
data -- it rewards talking more, regardless of what is said.

This pins the fix (leads/live_config.py's DEFAULT_VARIANT) so a future
`python -m leads.live_config` run, or a hand-edit of artifacts/config.json,
cannot silently reintroduce the confounded model as the deployed one.
"""
import json
import logging
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_shipped_config_names_a_real_only_model():
    cfg = json.loads((REPO / "artifacts" / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_file"] == "lead_model_rf_realonly.pkl"
    assert "real" in cfg["provenance"]["synthetic"].lower()
    assert cfg["provenance"]["n_synthetic"] == 0


def test_load_artifacts_resolves_the_shipped_model_without_a_fallback_warning(caplog):
    from leads.hybrid import _invalidate_ml_cache, load_artifacts
    _invalidate_ml_cache()
    with caplog.at_level(logging.WARNING, logger="leads.hybrid"):
        art = load_artifacts()
    assert art["config"]["model_file"] == "lead_model_rf_realonly.pkl"
    assert art.get("model") is not None
    assert not any("FALLBACK" in r.getMessage() for r in caplog.records), (
        "a fallback means config.json's named model_file was missing -- "
        "the deployed model must be selected explicitly, not by accident")


def test_default_variant_cannot_regress_to_rf_full():
    from leads.live_config import DEFAULT_VARIANT
    assert DEFAULT_VARIANT != "rf_full"
