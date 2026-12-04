#!/usr/bin/env python3
"""
STEP242A - FEATURE ENGINEERING ON OFFICIAL POSTURE POSTERIOR
=============================================================

GOAL:
    Improve on STEP241B (BA=0.8932, worst_session=0.40) by adding
    log-ratio features and per-frame geometry features to the posterior
    calibration LogReg. No new model training, no new data.

HYPOTHESIS:
    - Raw 4-dim posterior [p_supine, p_prone, p_sitting, p_standing]
      is dominated by p_supine when RTMPose keypoints are ambiguous.
    - Log-ratio features (prone/supine, prone/sitting) provide a
      discriminative signal even when p_supine is high.
    - Per-frame geometry (core_min, torso_norm) captures keypoint
      quality, helping the calibrator down-weight bad keypoints.

INPUT:
    - /home/pi4/real_baby_fix_v1/results/step241a_official_posture/predictions.csv
    - /home/pi4/real_baby_fix_v1/results/step238b_geometry_audit/step238b_geometry.csv

OUTPUT:
    - /home/pi4/real_baby_fix_v1/results/step242a_feature_engineering/summary.json
    - /home/pi4/real_baby_fix_v1/results/step242a_feature_engineering/oof_predictions.csv

VALIDATION:
    StratifiedGroupKFold(n_splits=4) grouped by session — identical to STEP241B.

GATE:
    BA >= 0.85 AND SAFE_recall >= 0.80 AND PRONE_recall >= 0.80
    AND worst_session >= 0.70

METHODOLOGY:
    - No fresh TEST2 data used.
    - No hyperparameter tuning based on test set.
    - Features derived solely from development set artifacts.

AUTHOR: STEP242A auto-generated
DATE: 2026-10-04
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
    )
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as e:
    print(f"IMPORT ERROR: {e}")
    print("Run with: /home/pi4/baby_monitor_venvs/vision/bin/python")
    sys.exit(1)

# ============================================================
# PATHS
# ============================================================

ROOT = Path("/home/pi4/real_baby_fix_v1")

PREDICTIONS_CSV = (
    ROOT
    / "results"
    / "step241a_official_posture"
    / "predictions.csv"
)

GEOMETRY_CSV = (
    ROOT
    / "results"
    / "step238b_geometry_audit"
    / "step238b_geometry.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "step242a_feature_engineering"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261004

DEVELOPMENT_GATE = {
    "ba": 0.85,
    "safe_recall": 0.80,
    "prone_recall": 0.80,
    "worst_session": 0.70,
}

# ============================================================
# FEATURE SETS TO TRY
# ============================================================
# We run multiple feature configs and report each.
# Best config is selected by worst_session >= gate first,
# then by BA.

FEATURE_CONFIGS = {
    "config_A_raw4": {
        "description": "Baseline: raw 4-dim posterior (same as STEP241B)",
        "use_log_ratio": False,
        "use_geometry": False,
    },
    "config_B_ratio": {
        "description": "Raw 4-dim + log-ratio prone/supine + prone/sitting",
        "use_log_ratio": True,
        "use_geometry": False,
    },
    "config_C_geo": {
        "description": "Raw 4-dim + geometry (core_min, torso_norm, core_mean)",
        "use_log_ratio": False,
        "use_geometry": True,
    },
    "config_D_ratio_geo": {
        "description": "Raw 4-dim + log-ratio + geometry (full)",
        "use_log_ratio": True,
        "use_geometry": True,
    },
}

EPS = 1e-9


# ============================================================
# DATA LOADING
# ============================================================

def load_predictions() -> list[dict]:
    rows = []
    with PREDICTIONS_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def load_geometry() -> dict[str, dict]:
    """
    Load step238b_geometry.csv.
    Key: basename of image path (e.g. 'old_prone_01_000000.jpg')
    Returns dict[basename] -> {core_min, torso_norm, core_mean, ...}
    """
    geo = {}
    with GEOMETRY_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = Path(row["path"])
            key = p.name
            geo[key] = row
    return geo


def build_features(
    rows: list[dict],
    geo: dict[str, dict],
    use_log_ratio: bool,
    use_geometry: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Build feature matrix, labels, groups.
    Returns X, y, groups, feature_names.
    """

    feature_names = ["p_prone", "p_supine", "p_sitting", "p_standing"]

    if use_log_ratio:
        feature_names += [
            "log_prone_over_supine",
            "log_prone_over_sitting",
        ]

    if use_geometry:
        feature_names += [
            "geo_core_min_score",
            "geo_torso_length_norm",
            "geo_core_mean_score",
        ]

    X_list = []
    y_list = []
    groups_list = []
    skipped_geo = 0

    for row in rows:
        p_supine = float(row["p_supine"])
        p_prone = float(row["p_prone"])
        p_sitting = float(row["p_sitting"])
        p_standing = float(row["p_standing"])

        feats = [p_prone, p_supine, p_sitting, p_standing]

        if use_log_ratio:
            log_prone_supine = np.log(p_prone / (p_supine + EPS))
            log_prone_sitting = np.log(p_prone / (p_sitting + EPS))
            feats += [log_prone_supine, log_prone_sitting]

        if use_geometry:
            basename = Path(row["path"]).name
            geo_row = geo.get(basename)

            if geo_row is None:
                skipped_geo += 1
                feats += [0.0, 0.0, 0.0]
            else:
                core_min = float(geo_row.get("core_min_score", 0.0))
                torso_norm = float(geo_row.get("torso_length_norm", 0.0))
                core_mean = float(geo_row.get("core_mean_score", 0.0))
                feats += [core_min, torso_norm, core_mean]

        X_list.append(feats)

        label = 0 if row["true"] == "SAFE" else 1
        y_list.append(label)
        groups_list.append(row["session"])

    if skipped_geo > 0:
        print(
            f"  WARNING: {skipped_geo} rows had no geometry match "
            f"(filled with 0.0)"
        )

    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.int64)
    groups = np.asarray(groups_list)

    return X, y, groups, feature_names


# ============================================================
# MODEL
# ============================================================

def make_model() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="liblinear",
                max_iter=2000,
                random_state=SEED,
            ),
        ),
    ])


# ============================================================
# GROUPED CV
# ============================================================

def run_grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> dict:
    """
    Run StratifiedGroupKFold CV.
    Returns dict with global metrics, per-session, folds, gate.
    """

    splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    oof_pred = np.full(len(y), -1, dtype=np.int64)
    oof_prob = np.full(len(y), np.nan, dtype=np.float64)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(X, y, groups),
        start=1,
    ):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])

        pred = model.predict(X[val_idx])
        prob = model.predict_proba(X[val_idx])[:, 1]

        oof_pred[val_idx] = pred
        oof_prob[val_idx] = prob

        true = y[val_idx]
        cm = confusion_matrix(true, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        safe_recall = tn / max(1, tn + fp)
        prone_recall = tp / max(1, tp + fn)
        ba = balanced_accuracy_score(true, pred)

        val_sessions = sorted(np.unique(groups[val_idx]))

        fold_results.append({
            "fold": fold,
            "ba": float(ba),
            "safe_recall": float(safe_recall),
            "prone_recall": float(prone_recall),
            "val_sessions": [str(s) for s in val_sessions],
        })

    # Global OOF
    cm = confusion_matrix(y, oof_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    safe_recall = tn / max(1, tn + fp)
    prone_recall = tp / max(1, tp + fn)
    ba = balanced_accuracy_score(y, oof_pred)

    # Per-session
    session_acc = {}
    for session in sorted(np.unique(groups)):
        idx = np.where(groups == session)[0]
        acc = accuracy_score(y[idx], oof_pred[idx])
        session_acc[str(session)] = float(acc)

    worst = min(session_acc.items(), key=lambda x: x[1])

    # Gate
    passed = (
        ba >= DEVELOPMENT_GATE["ba"]
        and safe_recall >= DEVELOPMENT_GATE["safe_recall"]
        and prone_recall >= DEVELOPMENT_GATE["prone_recall"]
        and worst[1] >= DEVELOPMENT_GATE["worst_session"]
    )

    return {
        "balanced_accuracy": float(ba),
        "safe_recall": float(safe_recall),
        "prone_recall": float(prone_recall),
        "confusion_matrix": cm.tolist(),
        "worst_session": {"name": worst[0], "accuracy": worst[1]},
        "per_session": session_acc,
        "folds": fold_results,
        "gate": "PASS" if passed else "REJECT",
        "oof_pred": oof_pred,
        "oof_prob": oof_prob,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 80)
    print("STEP242A - FEATURE ENGINEERING ON OFFICIAL POSTURE POSTERIOR")
    print("=" * 80)
    print()

    # Verify input files
    if not PREDICTIONS_CSV.exists():
        print(f"ERROR: predictions.csv not found: {PREDICTIONS_CSV}")
        sys.exit(1)

    if not GEOMETRY_CSV.exists():
        print(f"ERROR: geometry.csv not found: {GEOMETRY_CSV}")
        sys.exit(1)

    # Load data
    rows = load_predictions()
    geo = load_geometry()

    print(f"Predictions loaded: {len(rows)}")
    print(f"Geometry entries  : {len(geo)}")
    print()

    # Sanity check
    y_all = np.asarray(
        [0 if r["true"] == "SAFE" else 1 for r in rows],
        dtype=np.int64,
    )
    print(f"SAFE  : {int(np.sum(y_all == 0))}")
    print(f"PRONE : {int(np.sum(y_all == 1))}")
    print()

    # Run all configs
    all_results = {}

    for config_name, config in FEATURE_CONFIGS.items():
        print("=" * 80)
        print(f"CONFIG: {config_name}")
        print(f"  {config['description']}")
        print("=" * 80)

        X, y, groups, feat_names = build_features(
            rows,
            geo,
            use_log_ratio=config["use_log_ratio"],
            use_geometry=config["use_geometry"],
        )

        print(f"  Features ({len(feat_names)}): {feat_names}")
        print(f"  Feature matrix shape: {X.shape}")
        print()

        result = run_grouped_cv(X, y, groups)

        print(f"  BA               : {result['balanced_accuracy']:.4f}")
        print(f"  SAFE recall      : {result['safe_recall']:.4f}")
        print(f"  PRONE recall     : {result['prone_recall']:.4f}")
        print(f"  Confusion matrix : {result['confusion_matrix']}")
        print()
        print("  PER-SESSION:")
        for session, acc in sorted(result["per_session"].items()):
            flag = " <-- FAIL" if acc < DEVELOPMENT_GATE["worst_session"] else ""
            print(f"    {session:24s} {acc:.4f}{flag}")
        print()
        print(f"  Worst session: {result['worst_session']}")
        print(f"  GATE: {result['gate']}")
        print()

        # Save OOF predictions for this config
        oof_pred = result.pop("oof_pred")
        oof_prob = result.pop("oof_prob")

        all_results[config_name] = {
            **result,
            "feature_names": feat_names,
            "description": config["description"],
        }

        oof_path = OUT_DIR / f"{config_name}_oof_predictions.csv"
        with oof_path.open("w", encoding="utf-8", newline="") as f:
            fieldnames = [
                "path",
                "true",
                "session",
                "official_pred",
                "p_supine",
                "p_prone",
                "p_sitting",
                "p_standing",
                "calibrated_p_prone",
                "calibrated_pred",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i, row in enumerate(rows):
                writer.writerow({
                    "path": row["path"],
                    "true": row["true"],
                    "session": row["session"],
                    "official_pred": row["pred"],
                    "p_supine": row["p_supine"],
                    "p_prone": row["p_prone"],
                    "p_sitting": row["p_sitting"],
                    "p_standing": row["p_standing"],
                    "calibrated_p_prone": float(oof_prob[i]),
                    "calibrated_pred": (
                        "PRONE" if oof_pred[i] == 1 else "SAFE"
                    ),
                })

    # ============================================================
    # SELECT BEST CONFIG
    # ============================================================

    print("=" * 80)
    print("SUMMARY — ALL CONFIGS")
    print("=" * 80)
    print()

    pass_configs = [
        (name, res)
        for name, res in all_results.items()
        if res["gate"] == "PASS"
    ]

    reject_configs = [
        (name, res)
        for name, res in all_results.items()
        if res["gate"] == "REJECT"
    ]

    for name, res in all_results.items():
        print(
            f"  {name:30s} "
            f"BA={res['balanced_accuracy']:.4f} "
            f"SAFE={res['safe_recall']:.4f} "
            f"PRONE={res['prone_recall']:.4f} "
            f"WORST={res['worst_session']['accuracy']:.4f} "
            f"[{res['gate']}]"
        )

    print()

    if pass_configs:
        # Pick best PASS config by worst_session (primary), then BA
        best_name, best_res = max(
            pass_configs,
            key=lambda x: (
                x[1]["worst_session"]["accuracy"],
                x[1]["balanced_accuracy"],
            ),
        )
        overall_gate = "PASS"
        print(f"BEST CONFIG: {best_name}")
        print(f"OVERALL GATE: PASS")
    else:
        # All reject — pick best by worst_session
        best_name, best_res = max(
            reject_configs,
            key=lambda x: (
                x[1]["worst_session"]["accuracy"],
                x[1]["balanced_accuracy"],
            ),
        )
        overall_gate = "REJECT"
        print(f"BEST CONFIG (still REJECT): {best_name}")
        print(f"OVERALL GATE: REJECT")

    print()
    print(f"  BA               : {best_res['balanced_accuracy']:.4f}")
    print(f"  SAFE recall      : {best_res['safe_recall']:.4f}")
    print(f"  PRONE recall     : {best_res['prone_recall']:.4f}")
    print(f"  Worst session    : {best_res['worst_session']}")

    # ============================================================
    # SAVE SUMMARY
    # ============================================================

    summary = {
        "step": "STEP242A",
        "description": "Feature engineering on official posture posterior",
        "inputs": {
            "predictions_csv": str(PREDICTIONS_CSV),
            "geometry_csv": str(GEOMETRY_CSV),
        },
        "gate_criteria": DEVELOPMENT_GATE,
        "overall_gate": overall_gate,
        "best_config": best_name,
        "best_result": {
            k: v for k, v in best_res.items()
            if k not in ("folds",)
        },
        "all_configs": {
            name: {
                "ba": res["balanced_accuracy"],
                "safe_recall": res["safe_recall"],
                "prone_recall": res["prone_recall"],
                "worst_session": res["worst_session"],
                "gate": res["gate"],
            }
            for name, res in all_results.items()
        },
        "fresh_test2_used": False,
        "methodology": "StratifiedGroupKFold n=4 grouped by session, no test data",
    }

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"Summary saved: {summary_path}")

    # ============================================================
    # NEXT STEP RECOMMENDATION
    # ============================================================

    print()
    print("=" * 80)
    print("NEXT STEP RECOMMENDATION")
    print("=" * 80)

    if overall_gate == "PASS":
        print(
            "STEP242A PASS.\n"
            "Next: STEP242B — Train final calibrator on full dev set,\n"
            "      save joblib artifact, hash, then proceed to\n"
            "      integration into vision_v2_2 runtime.\n"
            "      Do NOT open fresh TEST2 yet."
        )
    else:
        worst_acc = best_res["worst_session"]["accuracy"]
        worst_name = best_res["worst_session"]["name"]

        if worst_acc < 0.50:
            print(
                f"STEP242A REJECT. Worst session '{worst_name}' = {worst_acc:.4f} < 0.50.\n"
                f"Feature engineering not sufficient.\n"
                f"Next: STEP242B — Video audit of '{worst_name}'.\n"
                f"      Inspect frames with low p_prone, check if label is correct.\n"
                f"      If ambiguous frames found: exclude, create canonical_v2,\n"
                f"      rerun grouped CV with updated dataset."
            )
        else:
            print(
                f"STEP242A REJECT. Worst session '{worst_name}' = {worst_acc:.4f} >= 0.50\n"
                f"but still below gate 0.70.\n"
                f"Feature engineering improved but not enough.\n"
                f"Next: STEP242B — Combined approach:\n"
                f"      1. Video audit of '{worst_name}'\n"
                f"      2. Exclude ambiguous frames\n"
                f"      3. Rerun with feature engineering from best config"
            )

    print()
    print("=" * 80)
    print("STEP242A COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
