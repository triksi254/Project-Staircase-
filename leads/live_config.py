"""Build ``artifacts/config.json``: the explicit live-scoring configuration.

The dashboard serves a model that ``leads.hybrid.load_artifacts`` used to pick
by filename fallback, with no imputation table (so every missing value became a
silent 0.0) and no recorded alpha. This module makes those choices explicit and
reproducible:

* ``model_file`` / ``model_description``: which binary serves live scores and
  what it actually is;
* ``alpha`` + ``alpha_source``: the blend weight and why it has that value;
* ``imputation``: the training-frame median of every numeric feature and the
  mode of every categorical feature -- exactly what ``train_ml.build_matrix``
  used -- so a field the chat cannot observe is imputed as "typical", never
  invented;
* ``provenance``: what the table was computed from, and a check that the
  training frame reproduces the label / source counts recorded in
  ``artifacts/metrics_rf_full.json``.

Deterministic: the real rows come from the tracked
``CounsellorForms/output`` corpus (or ``data/processed`` when present) and the
synthetic rows are the v1 generator at seed 42, n=1000, i.e. the command
``python -m leads.personas --n 1000 --seed 42`` that trained ``rf_full``.

Usage:
    python -m leads.live_config           # (re)write artifacts/config.json
    python -m leads.live_config --check   # exit 1 if the shipped file drifts
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ARTIFACTS = PROJECT_ROOT / "artifacts"
CONFIG_PATH = ARTIFACTS / "config.json"
SYNTH_N, SYNTH_SEED = 1000, 42

#: Model variants this module can configure. ``synthetic`` controls whether
#: the imputation table is computed from the real+synthetic combined frame
#: (what that variant was actually trained on) or the real rows alone --
#: ``rf_full`` trained on both; ``rf_realonly`` (the deployed default as of
#: the persona-benchmark fix) trained on real rows only, so reusing rf_full's
#: combined-frame medians/modes for it would silently impute from a
#: distribution it never saw.
MODEL_VARIANTS = {
    "rf_full": {"synthetic": True, "description_prefix": (
        "rf_full: RandomForest trained on %(n_real)d real counsellor rows + "
        "%(n_synthetic)d v1 synthetic sessions. About %(engagement_pct)d%% of "
        "its importance sits on synthetic-only engagement features, so the "
        "live score is an engagement-persona score, not a validated "
        "lead-conversion model. Provisional demo output.")},
    "rf_realonly": {"synthetic": False, "description_prefix": (
        "rf_realonly: RandomForest trained on %(n_real)d real counsellor rows "
        "only (no synthetic augmentation). Chosen over rf_full specifically "
        "because rf_full's 71%% synthetic-engagement-feature importance was "
        "confirmed (2026-12-10 persona benchmark) to reward turn count/word "
        "count regardless of content -- e.g. a deliberately low-intent "
        "'just browsing' persona scored 83%% ML-Warm under rf_full. Still "
        "real-data-only: macro F1 ~0.62, Hot F1 ~0.3-0.4 on n=12.")},
}
DEFAULT_VARIANT = "rf_realonly"


def _synthetic_frame():
    """The v1 synthetic corpus that trained ``rf_full`` (regenerated, seed 42)."""
    import pandas as pd
    from leads.personas import generate_sessions
    sessions, _ = generate_sessions(n=SYNTH_N, seed=SYNTH_SEED)
    df = pd.DataFrame(sessions)
    df["source"] = "synthetic"
    return df


def build_config(artifacts_dir: Optional[Path] = None,
                 variant: str = DEFAULT_VARIANT) -> Dict[str, Any]:
    """Compute the config dict for *variant* (does not write).

    The imputation table is always computed from exactly the frame that
    variant's model was trained on (see ``MODEL_VARIANTS``), never reused
    across variants -- a real-only model fed real+synthetic-derived medians
    would be imputing from a distribution it never saw.
    """
    import pandas as pd
    from leads import train_ml as T
    from leads.eval_augmentation import load_real_frame
    from leads.hybrid import DEFAULT_ALPHA

    if variant not in MODEL_VARIANTS:
        raise ValueError("unknown variant %r; choose from %s" % (variant, sorted(MODEL_VARIANTS)))
    spec = MODEL_VARIANTS[variant]
    model_file = "lead_model_%s.pkl" % variant
    metrics_file = "metrics_%s.json" % variant
    importance_file = "feature_importance_%s.json" % variant

    art = Path(artifacts_dir) if artifacts_dir is not None else ARTIFACTS
    real, real_src = load_real_frame()
    combined = T.align_schema(real, _synthetic_frame()) if spec["synthetic"] else T.align_schema(real)
    report = T.schema_report(combined)

    medians: Dict[str, float] = {}
    for col in T.NUMERIC:
        med = pd.to_numeric(combined[col], errors="coerce").median()
        medians[col] = 0.0 if pd.isna(med) else round(float(med), 6)
    modes: Dict[str, str] = {}
    for col in T.CATEGORICAL:
        series = combined[col].astype(object).fillna("unknown").astype(str)
        modes[col] = str(series.mode().iloc[0])

    metrics = json.loads((art / metrics_file).read_text(encoding="utf-8"))
    matches = (report["label_distribution"] == metrics["schema"]["label_distribution"]
               and report["source_counts"] == metrics["schema"]["source_counts"])
    importance = json.loads((art / importance_file).read_text(encoding="utf-8"))
    engagement = round(sum(v for k, v in importance.items()
                           if k in T.ENGAGEMENT), 4)

    return {
        "alpha": DEFAULT_ALPHA,
        "alpha_source": (
            "uncalibrated default (leads.hybrid.DEFAULT_ALPHA). The form-rubric "
            "calibration is in artifacts/alpha_calibration.json; it does not "
            "transfer to the live chat rule score, which is computed over a "
            "different feature subset."),
        "model_file": model_file,
        "model_description": spec["description_prefix"] % {
            "n_real": report["source_counts"]["real"],
            "n_synthetic": report["source_counts"].get("synthetic", 0),
            "engagement_pct": round(100 * engagement),
        },
        "imputation": {"medians": medians, "modes": modes},
        "provenance": {
            "generated_by": "python -m leads.live_config --variant %s" % variant,
            "real_rows": real_src.split(":")[-1] if ":" in real_src else real_src,
            "synthetic": ("leads.personas v1, n=%d, seed=%d" % (SYNTH_N, SYNTH_SEED)
                         if spec["synthetic"] else "none (real rows only)"),
            "n_real": report["source_counts"]["real"],
            "n_synthetic": report["source_counts"].get("synthetic", 0),
            "label_distribution": report["label_distribution"],
            "matches_metrics_schema": bool(matches),
            "metrics_file": metrics_file,
            "engagement_importance_share": engagement,
        },
    }


def _dump(cfg: Dict[str, Any]) -> str:
    return json.dumps(cfg, indent=2) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write/check artifacts/config.json")
    ap.add_argument("--check", action="store_true",
                    help="do not write; exit 1 if the shipped file differs")
    ap.add_argument("--out", type=Path, default=CONFIG_PATH)
    ap.add_argument("--variant", choices=sorted(MODEL_VARIANTS), default=DEFAULT_VARIANT,
                    help="which trained model to configure as the live model (default: %(default)s)")
    args = ap.parse_args(argv)

    cfg = build_config(variant=args.variant)
    if not cfg["provenance"]["matches_metrics_schema"]:
        print("ERROR: regenerated training frame does not match "
              "artifacts/metrics_%s.json; refusing to write." % args.variant, file=sys.stderr)
        return 2
    if args.check:
        try:
            shipped = json.loads(args.out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print("MISSING/UNREADABLE: %s" % args.out, file=sys.stderr)
            return 1
        # provenance.real_rows names the source file, which legitimately differs
        # between a checkout with data/processed and a clean clone.
        for c in (cfg, shipped):
            c["provenance"].pop("real_rows", None)
        if cfg != shipped:
            print("DRIFT: %s differs from the recomputed table" % args.out,
                  file=sys.stderr)
            return 1
        print("OK: %s matches the recomputed table" % args.out)
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(_dump(cfg), encoding="utf-8")
    print("Wrote %s" % args.out)
    print("  model_file :", cfg["model_file"])
    print("  matches metrics schema:", cfg["provenance"]["matches_metrics_schema"])
    print("  medians    :", cfg["imputation"]["medians"])
    print("  modes      :", cfg["imputation"]["modes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
