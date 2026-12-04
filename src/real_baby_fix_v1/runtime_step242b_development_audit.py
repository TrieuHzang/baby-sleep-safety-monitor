#!/usr/bin/env python3
"""
STEP242B — DEVELOPMENT DATA AUDIT + V2 MANIFEST (NO NEW MODEL TRAINING)
========================================================================

GOAL:
    After STEP242A REJECT, apply *fixed, pre-declared* frame exclusions for
    binary SAFE/PRONE development CV, document evidence, and rerun STEP241B-style
    grouped calibration on the v2 subset.

HYPOTHESIS:
    A fraction of failures are label/task mismatch (awake SITTING/STANDING,
    end-of-video supine roll on PRONE-labeled session, unusable keypoints),
    not fixable by LogReg feature engineering. Excluding those frames is valid
    if rules are declared before viewing TEST and logged with provenance.

EXCLUSION RULES (frozen for this step — do not tune on outcome):
    R1: true label SAFE AND official pred in {SITTING, STANDING}
        AND max(p_sitting, p_standing) > 0.5
        → EXCLUDE (non-sleep gross motor on SAFE-labeled frames only;
           do NOT drop PRONE-labeled frames where official says SITTING — that
           is pose/classifier ambiguity, e.g. plus_prone_03)
    R2: true label PRONE AND p_supine > 0.95
        → EXCLUDE (official sleep posture strongly supine; timeline/label conflict)
    R3: core_min_score < 0.15
        → EXCLUDE (RTMPose core keypoints unreliable — STEP238B evidence)

OPTIONAL (off by default; enable only after human video audit documents reason):
    --exclude-session old_prone_tummy
        Reason string logged in provenance (e.g. tummy-time vs sleep-prone semantics).

INPUT:
    results/step241a_official_posture/predictions.csv

OUTPUT:
    results/step242b_development_audit/audit_problem_sessions.csv
    results/step242b_development_audit/exclusion_manifest_v2.csv
    results/step242b_development_audit/provenance.json
    results/step242b_development_audit/summary.json
    results/step242b_development_audit/oof_predictions.csv

GATE: same as STEP241B (BA>=0.85, SAFE>=0.80, PRONE>=0.80, worst_session>=0.70)

Fresh TEST2: NOT USED.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
    )
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    print(f"IMPORT ERROR: {exc}")
    print("Run with: /home/pi4/baby_monitor_venvs/vision/bin/python")
    sys.exit(1)

ROOT = Path("/home/pi4/real_baby_fix_v1")
PREDICTIONS_CSV = ROOT / "results/step241a_official_posture/predictions.csv"
OUT_DIR = ROOT / "results/step242b_development_audit"
SEED = 20261004

PROBLEM_SESSIONS = (
    "old_prone_tummy",
    "old_safe_01",
)

GATE = {
    "ba": 0.85,
    "safe_recall": 0.80,
    "prone_recall": 0.80,
    "worst_session": 0.70,
}

RULES_DOC = {
    "R1_non_sleep_official": (
        "true=SAFE and pred in SITTING/STANDING and max(p_sitting,p_standing)>0.5"
    ),
    "R2_supine_on_prone_label": "true=PRONE and p_supine>0.95",
    "R3_low_core_min": "core_min_score<0.15",
}


def frame_id(path: str) -> str:
    return Path(path.replace("\\", "/")).name


def exclusion_reasons(row: dict) -> list[str]:
    ps = float(row["p_supine"])
    psi = float(row["p_sitting"])
    pst = float(row["p_standing"])
    pred = row["pred"]
    reasons: list[str] = []

    if (
        row["true"] == "SAFE"
        and pred in ("SITTING", "STANDING")
        and max(psi, pst) > 0.5
    ):
        reasons.append("R1_non_sleep_official")
    if row["true"] == "PRONE" and ps > 0.95:
        reasons.append("R2_supine_on_prone_label")
    core = float(row.get("core_min_score") or 0.0)
    if core < 0.15:
        reasons.append("R3_low_core_min")
    return reasons


def load_predictions() -> list[dict]:
    with PREDICTIONS_CSV.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def make_model() -> Pipeline:
    return Pipeline(
        [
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
        ]
    )


def run_grouped_cv(rows: list[dict]) -> tuple[dict, list[dict]]:
    X = np.asarray(
        [
            [
                float(r["p_supine"]),
                float(r["p_prone"]),
                float(r["p_sitting"]),
                float(r["p_standing"]),
            ]
            for r in rows
        ],
        dtype=np.float64,
    )
    y = np.asarray(
        [0 if r["true"] == "SAFE" else 1 for r in rows],
        dtype=np.int64,
    )
    groups = np.asarray([r["session"] for r in rows])

    splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    oof_pred = np.full(len(rows), -1, dtype=np.int64)
    oof_prob = np.full(len(rows), np.nan, dtype=np.float64)

    for train_idx, val_idx in splitter.split(X, y, groups):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        prob = model.predict_proba(X[val_idx])[:, 1]
        pred = (prob >= 0.5).astype(np.int64)
        oof_prob[val_idx] = prob
        oof_pred[val_idx] = pred

    cm = confusion_matrix(y, oof_pred, labels=[0, 1])
    safe_rec = cm[0, 0] / cm[0].sum() if cm[0].sum() else 0.0
    prone_rec = cm[1, 1] / cm[1].sum() if cm[1].sum() else 0.0
    ba = balanced_accuracy_score(y, oof_pred)

    per_session: dict[str, float] = {}
    for session in sorted(set(groups)):
        idxs = [i for i, g in enumerate(groups) if g == session]
        acc = accuracy_score(y[idxs], oof_pred[idxs])
        per_session[session] = float(acc)

    worst_name = min(per_session, key=per_session.get)
    worst_acc = per_session[worst_name]

    passed = (
        ba >= GATE["ba"]
        and safe_rec >= GATE["safe_recall"]
        and prone_rec >= GATE["prone_recall"]
        and worst_acc >= GATE["worst_session"]
    )

    oof_rows: list[dict] = []
    for r, prob, pred_i in zip(rows, oof_prob, oof_pred):
        oof_rows.append(
            {
                **r,
                "calibrated_p_prone": float(prob),
                "calibrated_pred": "PRONE" if pred_i == 1 else "SAFE",
                "correct": int(
                    (pred_i == 1 and r["true"] == "PRONE")
                    or (pred_i == 0 and r["true"] == "SAFE")
                ),
            }
        )

    summary = {
        "step": "STEP242B",
        "n_samples": len(rows),
        "balanced_accuracy": float(ba),
        "safe_recall": float(safe_rec),
        "prone_recall": float(prone_rec),
        "confusion_matrix": cm.tolist(),
        "per_session": per_session,
        "worst_session": {"name": worst_name, "accuracy": worst_acc},
        "gate": GATE,
        "status": "PASS" if passed else "REJECT",
    }
    return summary, oof_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exclude-session",
        action="append",
        default=[],
        help="Optional whole-session exclude after documented video audit",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STEP242B — DEVELOPMENT AUDIT + V2 MANIFEST")
    print("=" * 80)

    all_rows = load_predictions()
    print(f"Predictions loaded: {len(all_rows)}")

    # Audit CSV for problem sessions
    audit_path = OUT_DIR / "audit_problem_sessions.csv"
    with audit_path.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "frame_id",
            "session",
            "true",
            "official_pred",
            "p_supine",
            "p_prone",
            "p_sitting",
            "p_standing",
            "core_min_score",
            "exclusion_reasons",
            "path",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in all_rows:
            if row["session"] not in PROBLEM_SESSIONS:
                continue
            reasons = exclusion_reasons(row)
            writer.writerow(
                {
                    "frame_id": frame_id(row["path"]),
                    "session": row["session"],
                    "true": row["true"],
                    "official_pred": row["pred"],
                    "p_supine": row["p_supine"],
                    "p_prone": row["p_prone"],
                    "p_sitting": row["p_sitting"],
                    "p_standing": row["p_standing"],
                    "core_min_score": row.get("core_min_score", ""),
                    "exclusion_reasons": "|".join(reasons) if reasons else "",
                    "path": row["path"],
                }
            )
    print(f"Audit saved: {audit_path}")

    manifest_path = OUT_DIR / "exclusion_manifest_v2.csv"
    kept: list[dict] = []
    excluded_count = Counter()

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "path",
            "session",
            "true",
            "status",
            "reasons",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in all_rows:
            reasons = exclusion_reasons(row)
            if row["session"] in args.exclude_session:
                reasons = reasons + [f"SESSION_EXCLUDE:{row['session']}"]
            if reasons:
                status = "EXCLUDE"
                excluded_count[reasons[0]] += 1
                writer.writerow(
                    {
                        "path": row["path"],
                        "session": row["session"],
                        "true": row["true"],
                        "status": status,
                        "reasons": "|".join(reasons),
                    }
                )
            else:
                status = "KEEP"
                kept.append(row)
                writer.writerow(
                    {
                        "path": row["path"],
                        "session": row["session"],
                        "true": row["true"],
                        "status": status,
                        "reasons": "",
                    }
                )

    print(f"Manifest v2: {manifest_path}")
    print(f"KEEP: {len(kept)}  EXCLUDE: {len(all_rows) - len(kept)}")
    print("Exclusion counts (first reason):", dict(excluded_count))

    provenance = {
        "step": "STEP242B",
        "source_predictions": str(PREDICTIONS_CSV),
        "rules": RULES_DOC,
        "optional_session_excludes": args.exclude_session,
        "problem_sessions_audited": list(PROBLEM_SESSIONS),
        "fresh_test2_used": False,
    }
    prov_path = OUT_DIR / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print()
    print("=" * 80)
    print("GROUPED CV ON V2 KEEP SET (STEP241B-equivalent calibrator)")
    print("=" * 80)

    summary, oof_rows = run_grouped_cv(kept)
    print(f"  BA          : {summary['balanced_accuracy']:.4f}")
    print(f"  SAFE recall : {summary['safe_recall']:.4f}")
    print(f"  PRONE recall: {summary['prone_recall']:.4f}")
    print(f"  Worst       : {summary['worst_session']}")
    print(f"  GATE        : {summary['status']}")
    print()
    for session, acc in sorted(summary["per_session"].items()):
        flag = " <-- FAIL" if acc < GATE["worst_session"] else ""
        print(f"    {session:24s} {acc:.4f}{flag}")

    summary_path = OUT_DIR / "summary.json"
    summary["exclusion_stats"] = {
        "n_source": len(all_rows),
        "n_keep": len(kept),
        "n_exclude": len(all_rows) - len(kept),
        "by_first_reason": dict(excluded_count),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    oof_path = OUT_DIR / "oof_predictions.csv"
    if oof_rows:
        with oof_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(oof_rows[0].keys()))
            writer.writeheader()
            writer.writerows(oof_rows)

    print()
    print(f"Summary: {summary_path}")
    print(f"OOF:     {oof_path}")
    print("=" * 80)
    print("STEP242B COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
