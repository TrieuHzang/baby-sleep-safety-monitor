#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import csv
import json

import joblib
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    accuracy_score,
)


ROOT = Path(
    "/home/pi4/real_baby_fix_v1"
)

OFFICIAL = (
    ROOT
    / "results"
    / "step241b_official_calibration"
    / "oof_predictions.csv"
)

LOCAL = (
    ROOT
    / "results"
    / "step238d_posture_group_cv_v2"
    / "oof_predictions.csv"
)

OUT = (
    ROOT
    / "results"
    / "step241c_posture_late_fusion"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

SEED = 20261004


def key_from_path(
    session,
    path,
):
    return (
        session,
        Path(path).name,
    )


def load_sources():

    # ========================================================
    # Official calibrated OOF: all 351 samples
    # ========================================================

    official = []

    with OFFICIAL.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        for row in csv.DictReader(f):

            official.append(
                row
            )

    # ========================================================
    # Local CNN OOF: canonical-valid subset only
    # ========================================================

    local_map = {}

    with LOCAL.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        for row in csv.DictReader(f):

            key = key_from_path(
                row["session"],
                row["path"],
            )

            local_map[
                key
            ] = float(
                row["p_prone"]
            )

    records = []

    matched = 0

    for row in official:

        session = (
            row["session"]
        )

        key = key_from_path(
            session,
            row["path"],
        )

        local_p = (
            local_map.get(
                key
            )
        )

        if local_p is not None:
            matched += 1

        records.append({
            "path":
                row["path"],

            "session":
                session,

            "true":
                row["true"],

            "y":
                (
                    0
                    if row["true"] == "SAFE"
                    else 1
                ),

            "official_p":
                float(
                    row[
                        "calibrated_p_prone"
                    ]
                ),

            "local_p":
                local_p,
        })

    return (
        records,
        matched,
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


def metrics(
    name,
    y,
    pred,
    groups,
):

    cm = confusion_matrix(
        y,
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
        y,
        pred,
    )

    per_session = {}

    for session in sorted(
        np.unique(
            groups
        )
    ):

        idx = np.where(
            groups == session
        )[0]

        per_session[
            session
        ] = float(
            accuracy_score(
                y[idx],
                pred[idx],
            )
        )

    worst = min(
        per_session.items(),
        key=lambda x:
            x[1],
    )

    print()
    print("=" * 100)
    print(name)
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

    print()
    print(
        "PER SESSION"
    )

    for (
        session,
        acc,
    ) in sorted(
        per_session.items()
    ):

        print(
            f"{session:24s} "
            f"{acc:.4f}"
        )

    print()
    print(
        "Worst session:",
        worst,
    )

    passed = (
        ba >= 0.85
        and
        safe_recall >= 0.80
        and
        prone_recall >= 0.80
        and
        worst[1] >= 0.70
    )

    print(
        "GATE:",
        (
            "PASS"
            if passed
            else "REJECT"
        ),
    )

    return {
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

        "cm":
            cm.tolist(),

        "per_session":
            per_session,

        "worst_session":
            {
                "name":
                    worst[0],

                "accuracy":
                    float(
                        worst[1]
                    ),
            },

        "gate":
            (
                "PASS"
                if passed
                else "REJECT"
            ),
    }


def main():

    print("=" * 100)
    print(
        "STEP241C - POSTURE LATE FUSION"
    )
    print("=" * 100)

    (
        records,
        matched,
    ) = load_sources()

    print(
        "Official samples:",
        len(records),
    )

    print(
        "Local matched   :",
        matched,
    )

    print(
        "Official fallback:",
        len(records)
        - matched,
    )

    y = np.asarray(
        [
            r["y"]
            for r in records
        ],
        dtype=np.int64,
    )

    groups = np.asarray(
        [
            r["session"]
            for r in records
        ]
    )

    official_p = np.asarray(
        [
            r["official_p"]
            for r in records
        ],
        dtype=np.float64,
    )

    has_local = np.asarray(
        [
            r["local_p"]
            is not None
            for r in records
        ],
        dtype=bool,
    )

    local_p = np.asarray(
        [
            (
                r["local_p"]
                if r["local_p"]
                is not None
                else np.nan
            )
            for r in records
        ],
        dtype=np.float64,
    )

    # ========================================================
    # 1. Official calibrated baseline
    # ========================================================

    official_pred = (
        official_p >= 0.5
    ).astype(
        np.int64
    )

    official_result = metrics(
        "A. OFFICIAL CALIBRATED BASELINE",
        y,
        official_pred,
        groups,
    )

    # ========================================================
    # 2. Fixed 50/50 average
    #
    # No training, no threshold tuning.
    # If local unavailable -> official fallback.
    # ========================================================

    average_p = (
        official_p.copy()
    )

    average_p[
        has_local
    ] = (
        official_p[
            has_local
        ]
        +
        local_p[
            has_local
        ]
    ) / 2.0

    average_pred = (
        average_p >= 0.5
    ).astype(
        np.int64
    )

    average_result = metrics(
        "B. FIXED 50/50 FUSION",
        y,
        average_pred,
        groups,
    )

    # ========================================================
    # 3. Grouped-CV logistic late fusion
    #
    # Features:
    # [official calibrated p_prone,
    #  local CNN p_prone]
    #
    # Missing local -> official-only fallback.
    # ========================================================

    splitter = (
        StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=SEED,
        )
    )

    X_index = np.arange(
        len(records)
    )

    fusion_prob = (
        official_p.copy()
    )

    fusion_pred = (
        official_pred.copy()
    )

    folds = []

    for fold, (
        train_idx,
        val_idx,
    ) in enumerate(
        splitter.split(
            X_index,
            y,
            groups,
        ),
        start=1,
    ):

        train_local = (
            train_idx[
                has_local[
                    train_idx
                ]
            ]
        )

        val_local = (
            val_idx[
                has_local[
                    val_idx
                ]
            ]
        )

        X_train = np.column_stack([
            official_p[
                train_local
            ],
            local_p[
                train_local
            ],
        ])

        y_train = y[
            train_local
        ]

        model = make_model()

        model.fit(
            X_train,
            y_train,
        )

        if len(
            val_local
        ) > 0:

            X_val = np.column_stack([
                official_p[
                    val_local
                ],
                local_p[
                    val_local
                ],
            ])

            p = (
                model
                .predict_proba(
                    X_val
                )[:, 1]
            )

            fusion_prob[
                val_local
            ] = p

            fusion_pred[
                val_local
            ] = (
                p >= 0.5
            ).astype(
                np.int64
            )

        # Samples without local CNN stay official fallback.
        fold_result = metrics(
            f"C-FOLD {fold}",
            y[
                val_idx
            ],
            fusion_pred[
                val_idx
            ],
            groups[
                val_idx
            ],
        )

        folds.append(
            fold_result
        )

    fusion_result = metrics(
        "C. GROUPED-CV LOGISTIC FUSION",
        y,
        fusion_pred,
        groups,
    )

    # ========================================================
    # Save full-data fusion model ONLY if grouped OOF passes.
    # ========================================================

    final_model_path = None

    if (
        fusion_result[
            "gate"
        ]
        == "PASS"
    ):

        all_local_idx = np.where(
            has_local
        )[0]

        X_all = np.column_stack([
            official_p[
                all_local_idx
            ],
            local_p[
                all_local_idx
            ],
        ])

        final_model = make_model()

        final_model.fit(
            X_all,
            y[
                all_local_idx
            ],
        )

        final_model_path = (
            OUT
            / "posture_late_fusion.joblib"
        )

        joblib.dump(
            final_model,
            final_model_path,
        )

    # ========================================================
    # Save OOF predictions
    # ========================================================

    csv_path = (
        OUT
        / "fusion_oof_predictions.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        fields = [
            "path",
            "session",
            "true",
            "official_p",
            "local_p",
            "has_local",
            "average_p",
            "fusion_p",
            "fusion_pred",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for i, row in enumerate(
            records
        ):

            writer.writerow({
                "path":
                    row["path"],

                "session":
                    row["session"],

                "true":
                    row["true"],

                "official_p":
                    official_p[i],

                "local_p":
                    (
                        ""
                        if not has_local[i]
                        else local_p[i]
                    ),

                "has_local":
                    int(
                        has_local[i]
                    ),

                "average_p":
                    average_p[i],

                "fusion_p":
                    fusion_prob[i],

                "fusion_pred":
                    (
                        "PRONE"
                        if fusion_pred[i] == 1
                        else "SAFE"
                    ),
            })

    summary = {
        "official":
            official_result,

        "fixed_average":
            average_result,

        "logistic_fusion":
            fusion_result,

        "folds":
            folds,

        "matched_local":
            int(
                matched
            ),

        "fallback_official":
            int(
                len(records)
                - matched
            ),

        "final_model":
            (
                None
                if final_model_path is None
                else str(
                    final_model_path
                )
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

    print()
    print("=" * 100)
    print(
        "STEP241C COMPLETE"
    )
    print("=" * 100)

    print(
        "OOF:",
        csv_path,
    )

    print(
        "Final fusion:",
        final_model_path,
    )


if __name__ == "__main__":
    main()
