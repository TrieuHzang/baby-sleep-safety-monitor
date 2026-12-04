#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path("/home/pi4/posture_candidate_v2")

DATA = (
    ROOT
    / "data"
    / "pose_sequences"
    / "development_v3_pose_sequences.npz"
)

OUT = (
    ROOT
    / "results"
    / "step245b_direct_temporal_logreg"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_OUT = (
    ROOT
    / "models"
    / "posture_direct_temporal_logreg_v2.joblib"
)

RANDOM_STATE = 20261004

THRESHOLD = 0.5

GATE = {
    "balanced_accuracy": 0.85,
    "safe_recall": 0.80,
    "prone_recall": 0.80,
    "worst_session_accuracy": 0.70,
}


def make_model():

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="liblinear",
                max_iter=4000,
                random_state=RANDOM_STATE,
            )
        ),
    ])


def session_balanced_weights(groups, y):

    groups = np.asarray(groups)
    y = np.asarray(y)

    weights = np.ones(
        len(groups),
        dtype=np.float64
    )

    unique_groups = np.unique(
        groups
    )

    # Every training session contributes approximately
    # the same total weight.
    for group in unique_groups:

        mask = (
            groups == group
        )

        n = int(
            np.sum(mask)
        )

        weights[mask] = (
            1.0
            / max(1, n)
        )

    # Normalize mean weight to 1.
    weights *= (
        len(weights)
        /
        np.sum(weights)
    )

    return weights


def main():

    print("=" * 100)
    print(
        "STEP245B - DIRECT TEMPORAL SAFE/PRONE LOGISTIC REGRESSION"
    )
    print("=" * 100)

    print(
        "Input:",
        DATA
    )

    print(
        "Validation: Leave-One-Session-Out"
    )

    print(
        "Threshold:",
        THRESHOLD
    )

    print(
        "Official 4-class classifier used: FALSE"
    )

    print(
        "Fresh TEST2 used: FALSE"
    )

    data = np.load(
        DATA,
        allow_pickle=False
    )

    X = np.asarray(
        data["X"],
        dtype=np.float64
    )

    y = np.asarray(
        data["y"],
        dtype=np.int64
    )

    groups = np.asarray(
        data["groups"]
    ).astype(str)

    sequence_ids = np.asarray(
        data["sequence_ids"]
    ).astype(str)

    print()
    print(
        "X:",
        X.shape
    )

    print(
        "SAFE:",
        int(np.sum(y == 0))
    )

    print(
        "PRONE:",
        int(np.sum(y == 1))
    )

    print(
        "Sessions:",
        len(np.unique(groups))
    )

    if X.shape[1] != 120:
        raise RuntimeError(
            f"Expected 120 features, got {X.shape[1]}"
        )

    logo = LeaveOneGroupOut()

    oof_probability = np.full(
        len(y),
        np.nan,
        dtype=np.float64
    )

    oof_prediction = np.full(
        len(y),
        -1,
        dtype=np.int64
    )

    fold_results = []

    for fold, (
        train_idx,
        test_idx
    ) in enumerate(
        logo.split(
            X,
            y,
            groups
        ),
        start=1
    ):

        held_session = str(
            np.unique(
                groups[test_idx]
            )[0]
        )

        held_label = int(
            np.unique(
                y[test_idx]
            )[0]
        )

        model = make_model()

        weights = (
            session_balanced_weights(
                groups[train_idx],
                y[train_idx]
            )
        )

        model.fit(
            X[train_idx],
            y[train_idx],
            classifier__sample_weight=weights,
        )

        probability = (
            model.predict_proba(
                X[test_idx]
            )[:, 1]
        )

        prediction = (
            probability
            >= THRESHOLD
        ).astype(
            np.int64
        )

        oof_probability[
            test_idx
        ] = probability

        oof_prediction[
            test_idx
        ] = prediction

        accuracy = float(
            np.mean(
                prediction
                ==
                y[test_idx]
            )
        )

        mean_probability = float(
            np.mean(
                probability
            )
        )

        print(
            f"{fold:02d}. "
            f"{held_session:20s} "
            f"true={'PRONE' if held_label else 'SAFE':5s} "
            f"n={len(test_idx):4d} "
            f"acc={accuracy:.4f} "
            f"mean_p_prone={mean_probability:.4f}"
        )

        fold_results.append({
            "fold":
                fold,

            "held_session":
                held_session,

            "true_label":
                (
                    "PRONE"
                    if held_label == 1
                    else "SAFE"
                ),

            "n":
                int(
                    len(test_idx)
                ),

            "accuracy":
                accuracy,

            "mean_p_prone":
                mean_probability,
        })

    if np.any(
        ~np.isfinite(
            oof_probability
        )
    ):
        raise RuntimeError(
            "Missing OOF probabilities."
        )

    if np.any(
        oof_prediction < 0
    ):
        raise RuntimeError(
            "Missing OOF predictions."
        )

    # -----------------------------------------------------------------
    # Sequence-level metrics
    # -----------------------------------------------------------------

    ba = float(
        balanced_accuracy_score(
            y,
            oof_prediction
        )
    )

    safe_recall = float(
        recall_score(
            y,
            oof_prediction,
            pos_label=0
        )
    )

    prone_recall = float(
        recall_score(
            y,
            oof_prediction,
            pos_label=1
        )
    )

    cm = (
        confusion_matrix(
            y,
            oof_prediction,
            labels=[0, 1]
        )
        .astype(int)
        .tolist()
    )

    # -----------------------------------------------------------------
    # Session-level metrics
    # -----------------------------------------------------------------

    session_accuracy = {
        item[
            "held_session"
        ]:
        item[
            "accuracy"
        ]
        for item
        in fold_results
    }

    worst_session_name = min(
        session_accuracy,
        key=session_accuracy.get
    )

    worst_session_accuracy = float(
        session_accuracy[
            worst_session_name
        ]
    )

    safe_session_acc = [
        row["accuracy"]
        for row in fold_results
        if row["true_label"]
        == "SAFE"
    ]

    prone_session_acc = [
        row["accuracy"]
        for row in fold_results
        if row["true_label"]
        == "PRONE"
    ]

    safe_session_macro = float(
        np.mean(
            safe_session_acc
        )
    )

    prone_session_macro = float(
        np.mean(
            prone_session_acc
        )
    )

    session_balanced_accuracy = float(
        (
            safe_session_macro
            +
            prone_session_macro
        )
        / 2.0
    )

    pass_gate = (
        ba
        >= GATE[
            "balanced_accuracy"
        ]
        and
        safe_recall
        >= GATE[
            "safe_recall"
        ]
        and
        prone_recall
        >= GATE[
            "prone_recall"
        ]
        and
        worst_session_accuracy
        >= GATE[
            "worst_session_accuracy"
        ]
    )

    gate_status = (
        "PASS"
        if pass_gate
        else "REJECT"
    )

    # -----------------------------------------------------------------
    # OOF CSV
    # -----------------------------------------------------------------

    oof_csv = (
        OUT
        / "oof_predictions.csv"
    )

    with oof_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sequence_id",
                "session",
                "true_label",
                "y_true",
                "p_prone",
                "prediction",
                "predicted_label",
                "correct",
            ]
        )

        writer.writeheader()

        for i in range(
            len(y)
        ):

            writer.writerow({
                "sequence_id":
                    sequence_ids[i],

                "session":
                    groups[i],

                "true_label":
                    (
                        "PRONE"
                        if y[i] == 1
                        else "SAFE"
                    ),

                "y_true":
                    int(y[i]),

                "p_prone":
                    float(
                        oof_probability[i]
                    ),

                "prediction":
                    int(
                        oof_prediction[i]
                    ),

                "predicted_label":
                    (
                        "PRONE"
                        if oof_prediction[i]
                        == 1
                        else "SAFE"
                    ),

                "correct":
                    bool(
                        oof_prediction[i]
                        == y[i]
                    ),
            })

    # -----------------------------------------------------------------
    # Fit candidate development model ONLY if gate passes.
    #
    # This is NOT independently validated yet.
    # -----------------------------------------------------------------

    model_written = False

    if pass_gate:

        final_model = (
            make_model()
        )

        all_weights = (
            session_balanced_weights(
                groups,
                y
            )
        )

        final_model.fit(
            X,
            y,
            classifier__sample_weight=all_weights,
        )

        artifact = {
            "model":
                final_model,

            "model_type":
                "DIRECT_TEMPORAL_POSE_LOGISTIC_REGRESSION",

            "feature_dimension":
                int(
                    X.shape[1]
                ),

            "sequence_length":
                5,

            "sample_hz":
                4.0,

            "threshold":
                THRESHOLD,

            "labels": {
                "SAFE": 0,
                "PRONE": 1,
            },

            "development_status":
                "PASS_GROUPED_LOSO",

            "independent_status":
                "NOT_TESTED",

            "fresh_test2_used":
                False,
        }

        joblib.dump(
            artifact,
            MODEL_OUT
        )

        model_written = True

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------

    summary = {
        "step":
            "STEP245B",

        "architecture":
            (
                "120-D direct temporal normalized pose "
                "-> StandardScaler "
                "-> balanced LogisticRegression"
            ),

        "official_4class_used":
            False,

        "fresh_test2_used":
            False,

        "validation":
            "LeaveOneGroupOut by session",

        "threshold":
            THRESHOLD,

        "samples": {
            "total":
                int(len(y)),

            "safe":
                int(np.sum(y == 0)),

            "prone":
                int(np.sum(y == 1)),

            "sessions":
                int(
                    len(
                        np.unique(
                            groups
                        )
                    )
                ),
        },

        "sequence_metrics": {
            "balanced_accuracy":
                ba,

            "safe_recall":
                safe_recall,

            "prone_recall":
                prone_recall,

            "confusion_matrix":
                cm,
        },

        "session_metrics": {
            "safe_session_macro_accuracy":
                safe_session_macro,

            "prone_session_macro_accuracy":
                prone_session_macro,

            "session_balanced_accuracy":
                session_balanced_accuracy,

            "worst_session": {
                "name":
                    worst_session_name,

                "accuracy":
                    worst_session_accuracy,
            },
        },

        "per_session":
            fold_results,

        "gate_criteria":
            GATE,

        "gate":
            gate_status,

        "candidate_model_written":
            model_written,

        "candidate_model":
            (
                str(
                    MODEL_OUT
                )
                if model_written
                else None
            ),
    }

    summary_path = (
        OUT
        / "summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 100)
    print(
        "STEP245B RESULT"
    )
    print("=" * 100)

    print(
        f"Balanced Accuracy        : {ba:.4f}"
    )

    print(
        f"SAFE recall              : {safe_recall:.4f}"
    )

    print(
        f"PRONE recall             : {prone_recall:.4f}"
    )

    print(
        "Confusion matrix         :",
        cm
    )

    print(
        f"SAFE session macro acc   : {safe_session_macro:.4f}"
    )

    print(
        f"PRONE session macro acc  : {prone_session_macro:.4f}"
    )

    print(
        f"Session balanced acc     : {session_balanced_accuracy:.4f}"
    )

    print(
        f"Worst session            : "
        f"{worst_session_name} "
        f"({worst_session_accuracy:.4f})"
    )

    print()
    print(
        "DEVELOPMENT GATE:",
        gate_status
    )

    print(
        "CANDIDATE MODEL WRITTEN:",
        model_written
    )

    print(
        "FRESH TEST2 USED: FALSE"
    )

    print()
    print(
        "Summary:",
        summary_path
    )

    print(
        "OOF:",
        oof_csv
    )

    if model_written:

        print(
            "Model:",
            MODEL_OUT
        )


if __name__ == "__main__":
    main()
