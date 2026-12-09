"""artifacts/config.json must be reproducible, not a hand-edited constant."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_shipped_config_matches_the_recomputed_table():
    from leads.live_config import build_config
    shipped = json.loads((REPO / "artifacts" / "config.json")
                         .read_text(encoding="utf-8"))
    fresh = build_config()
    for c in (shipped, fresh):
        c["provenance"].pop("real_rows", None)   # differs between checkouts
    assert fresh == shipped


def test_training_frame_reproduces_the_deployed_models_schema():
    """The imputation table is only trustworthy if the frame it was computed
    from is the frame the model was trained on."""
    from leads.live_config import DEFAULT_VARIANT, build_config
    cfg = build_config()
    metrics = json.loads((REPO / "artifacts" / ("metrics_%s.json" % DEFAULT_VARIANT))
                         .read_text(encoding="utf-8"))["schema"]
    assert cfg["provenance"]["matches_metrics_schema"] is True
    assert cfg["provenance"]["label_distribution"] == metrics["label_distribution"]


def test_default_variant_is_the_real_only_model():
    """rf_full was confirmed (persona benchmark, 2026-12-10) to score on
    engagement/turn-count regardless of content; rf_realonly is the deployed
    default from here on. rf_full must still be buildable on request, for
    comparison -- just not the default."""
    from leads.live_config import DEFAULT_VARIANT, build_config
    assert DEFAULT_VARIANT == "rf_realonly"
    cfg = build_config(variant="rf_realonly")
    assert cfg["model_file"] == "lead_model_rf_realonly.pkl"
    assert cfg["provenance"]["synthetic"] == "none (real rows only)"
    assert cfg["provenance"]["n_synthetic"] == 0


def test_rf_full_variant_is_still_buildable_for_comparison():
    from leads.live_config import build_config
    cfg = build_config(variant="rf_full")
    assert cfg["model_file"] == "lead_model_rf_full.pkl"
    assert cfg["provenance"]["n_synthetic"] > 0


def test_each_variants_imputation_table_comes_from_its_own_training_frame():
    """rf_realonly's medians/modes must not be rf_full's combined-frame
    numbers in disguise -- real rows have engagement (message_count etc.)
    identically 0, so a real-only median should reflect that, not the
    synthetic-inflated combined-frame median."""
    from leads.live_config import build_config
    realonly = build_config(variant="rf_realonly")
    full = build_config(variant="rf_full")
    assert realonly["imputation"]["medians"] != full["imputation"]["medians"]


def test_unknown_variant_raises():
    import pytest
    from leads.live_config import build_config
    with pytest.raises(ValueError):
        build_config(variant="not_a_real_variant")


def test_live_config_check_mode_passes_on_the_shipped_file():
    from leads.live_config import main
    assert main(["--check"]) == 0


def test_live_config_check_mode_detects_drift(tmp_path):
    from leads.live_config import main
    shipped = json.loads((REPO / "artifacts" / "config.json")
                         .read_text(encoding="utf-8"))
    shipped["imputation"]["medians"]["message_count"] = 999.0
    bad = tmp_path / "config.json"
    bad.write_text(json.dumps(shipped), encoding="utf-8")
    assert main(["--check", "--out", str(bad)]) == 1
