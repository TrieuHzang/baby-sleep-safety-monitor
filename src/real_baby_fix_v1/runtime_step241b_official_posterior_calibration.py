#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import csv
import json

import joblib
import numpy as np

from sklearn.model_selection import (
    StratifiedGroupKFold,
)

from sklearn.pipeline import (
    Pipeline,
)

from sklearn.preprocessing import (
    StandardScaler,
)

from sklearn.linear_model import (
    LogisticRegression,
)

from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    accuracy_score,
)


ROOT = Path(
    "/home/pi4/real_baby_fix_v1"
)

SOURCE = (
    ROOT
    / "results"
    / "step241a_official_posture"
    / "predictions.csv"
)

OUT = (
    ROOT
    / "results"
    / "step241b_official_calibration"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

SEED = 20261004


def load_data():

    rows = []

    with SOURCE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            rows.append(
                row
            )

    X = np.asarray(
        [
            [
                float(
                    r["p_supine"]
                ),
                float(
                    r["p_prone"]
                ),
                float(
                    r["p_sitting"]
                ),
                float(
                    r["p_standing"]
                ),
            ]
            for r in rows
        ],
        dtype=np.float64,
    )

    y = np.asarray(
        [
            0
            if r["true"] == "SAFE"
            else 1
            for r in rows
        ],
        dtype=np.int64,
    )

    groups = np.asarray(
        [
            r["session"]
            for r in rows
        ]
    )

    return (
        rows,
        X,
        y,
        groups,
    )


def make_model():

    return Pipeline([
        (
            "scale",
            StandardScaler(),
        ),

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


def main():

    print("=" * 100)
    print(
        "STEP241B - OFFICIAL POSTURE "
        "POSTERIOR CALIBRATION"
    )
    print("=" * 100)

    (
        rows,
        X,
        y,
        groups,
    ) = load_data()

    print(
        "Samples :",
        len(rows),
    )

    print(
        "SAFE    :",
        int(
            np.sum(
                y == 0
            )
        ),
    )

    print(
        "PRONE   :",
        int(
            np.sum(
                y == 1
            )
        ),
    )

    print(
        "Sessions:",
        len(
            np.unique(
                groups
            )
        ),
    )

    # ========================================================
    # A. BASELINE DIAGNOSTIC
    # ========================================================

    print()
    print("=" * 100)
    print(
        "OFFICIAL RAW CLASS DISTRIBUTION BY SESSION"
    )
    print("=" * 100)

    session_rows = defaultdict(
        list
    )

    for row in rows:

        session_rows[
            row["session"]
        ].append(
            row
        )

    for session in sorted(
        session_rows
    ):

        subset = (
            session_rows[
                session
            ]
        )

        true_label = (
            subset[0][
                "true"
            ]
        )

        counts = Counter(
            r["pred"]
            for r in subset
        )

        print(
            f"{session:24s} "
            f"true={true_label:5s} "
            f"SUP={counts['SUPINE']:2d} "
            f"PRO={counts['PRONE']:2d} "
            f"SIT={counts['SITTING']:2d} "
            f"STD={counts['STANDING']:2d}"
        )

    # ========================================================
    # B. GROUPED CV CALIBRATION
    # ========================================================

    splitter = (
        StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=SEED,
        )
    )

    oof_pred = np.full(
        len(rows),
        -1,
        dtype=np.int64,
    )

    oof_prob = np.full(
        len(rows),
        np.nan,
        dtype=np.float64,
    )

    fold_results = []

    for fold, (
        train_idx,
        val_idx,
    ) in enumerate(
        splitter.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):

        model = make_model()

        model.fit(
            X[
                train_idx
            ],
            y[
                train_idx
            ],
        )

        pred = model.predict(
            X[
                val_idx
            ]
        )

        prob = (
            model.predict_proba(
                X[
                    val_idx
                ]
            )[:, 1]
        )

        oof_pred[
            val_idx
        ] = pred

        oof_prob[
            val_idx
        ] = prob

        true = y[
            val_idx
        ]

        cm = confusion_matrix(
            true,
            pred,
            labels=[
                0,
                1,
            ],
        )

        tn, fp, fn, tp = (
            cm.ravel()
        )

        safe_recall = (
            tn
            /
            max(
                1,
                tn + fp,
            )
        )

        prone_recall = (
            tp
            /
            max(
                1,
                tp + fn,
            )
        )

        ba = balanced_accuracy_score(
            true,
            pred,
        )

        val_sessions = sorted(
            np.unique(
                groups[
                    val_idx
                ]
            )
        )

        print()
        print(
            "=" * 100
        )

        print(
            f"FOLD {fold}"
        )

        print(
            "VAL SESSIONS:",
            val_sessions,
        )

        print(
            "BA          :",
            f"{ba:.4f}",
        )

        print(
            "SAFE recall :",
            f"{safe_recall:.4f}",
        )

        print(
            "PRONE recall:",
            f"{prone_recall:.4f}",
        )

        print(
            "CM          :",
            cm.tolist(),
        )

        fold_results.append({
            "fold":
                fold,

            "ba":
                float(ba),

            "safe_recall":
                float(
                    safe_recall
                ),

            "prone_recall":
                float(
                    prone_recall
                ),

            "val_sessions":
                val_sessions,
        })

    # ========================================================
    # C. GLOBAL OOF
    # ========================================================

    cm = confusion_matrix(
        y,
        oof_pred,
        labels=[
            0,
            1,
        ],
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    safe_recall = (
        tn
        /
        max(
            1,
            tn + fp,
        )
    )

    prone_recall = (
        tp
        /
        max(
            1,
            tp + fn,
        )
    )

    ba = balanced_accuracy_score(
        y,
        oof_pred,
    )

    print()
    print("=" * 100)
    print(
        "STEP241B GLOBAL OOF RESULT"
    )
    print("=" * 100)

    print(
        "Balanced Accuracy:",
        f"{ba:.4f}",
    )

    print(
        "SAFE recall      :",
        f"{safe_recall:.4f}",
    )

    print(
        "PRONE recall     :",
        f"{prone_recall:.4f}",
    )

    print(
        "Confusion matrix :",
        cm.tolist(),
    )

    # ========================================================
    # PER SESSION
    # ========================================================

    print()
    print(
        "PER-SESSION OOF ACCURACY"
    )

    session_acc = {}

    for session in sorted(
        np.unique(
            groups
        )
    ):

        idx = np.where(
            groups == session
        )[0]

        acc = accuracy_score(
            y[idx],
            oof_pred[idx],
        )

        session_acc[
            session
        ] = float(
            acc
        )

        print(
            f"{session:24s} "
            f"{acc:.4f} "
            f"n={len(idx)}"
        )

    worst = min(
        session_acc.items(),
        key=lambda x:
            x[1],
    )

    print()
    print(
        "Worst session:",
        worst,
    )

    # ========================================================
    # GATE
    # ========================================================

    passed = (
        ba >= 0.85
        and
        safe_recall >= 0.80
        and
        prone_recall >= 0.80
        and
        worst[1] >= 0.70
    )

    print()
    print(
        "DEVELOPMENT GATE:",
        (
            "PASS"
            if passed
            else "REJECT"
        ),
    )

    # ========================================================
    # SAVE OOF
    # ========================================================

    oof_path = (
        OUT
        / "oof_predictions.csv"
    )

    with oof_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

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

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for i, row in enumerate(
            rows
        ):

            writer.writerow({
                "path":
                    row["path"],

                "true":
                    row["true"],

                "session":
                    row["session"],

                "official_pred":
                    row["pred"],

                "p_supine":
                    row["p_supine"],

                "p_prone":
                    row["p_prone"],

                "p_sitting":
                    row["p_sitting"],

                "p_standing":
                    row["p_standing"],

                "calibrated_p_prone":
                    float(
                        oof_prob[i]
                    ),

                "calibrated_pred":
                    (
                        "PRONE"
                        if oof_pred[i] == 1
                        else "SAFE"
                    ),
            })

    summary = {
        "balanced_accuracy":
            float(ba),

        "safe_recall":
            float(
                safe_recall
            ),

        "prone_recall":
            float(
                prone_recall
            ),

        "confusion_matrix":
            cm.tolist(),

        "worst_session":
            {
                "name":
                    worst[0],

                "accuracy":
                    worst[1],
            },

        "per_session":
            session_acc,

        "folds":
            fold_results,

        "gate":
            (
                "PASS"
                if passed
                else "REJECT"
            ),
    }

    (
        OUT
        / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ========================================================
    # Only create final calibrator if grouped CV passes.
    # ========================================================

    if passed:

        final_model = (
            make_model()
        )

        final_model.fit(
            X,
            y,
        )

        model_path = (
            OUT
            / "official_posture_calibrator.joblib"
        )

        joblib.dump(
            final_model,
            model_path,
        )

        print()
        print(
            "FINAL CALIBRATOR:",
            model_path,
        )

    print()
    print(
        "OOF:",
        oof_path,
    )


if __name__ == "__main__":
    main()
