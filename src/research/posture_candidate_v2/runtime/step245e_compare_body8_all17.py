#!/usr/bin/env python3

import csv
import json
from pathlib import Path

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

BODY8_NPZ = (
    ROOT / "data" / "pose_sequences"
    / "development_v3_pose_sequences.npz"
)

BODY8_CSV = (
    ROOT / "data" / "pose_sequences"
    / "sequences.csv"
)

ALL17_NPZ = (
    ROOT / "data" / "pose_sequences_all17"
    / "development_v3_all17_sequences.npz"
)

ALL17_CSV = (
    ROOT / "data" / "pose_sequences_all17"
    / "sequences.csv"
)

OUT = (
    ROOT / "results"
    / "step245e_compare_body8_all17"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

THRESHOLD = 0.5
RANDOM_STATE = 20261004


def read_csv(path):
    with path.open(
        encoding="utf-8"
    ) as f:
        return list(
            csv.DictReader(f)
        )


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


def session_weights(groups):
    groups = np.asarray(groups)

    weights = np.ones(
        len(groups),
        dtype=np.float64
    )

    for group in np.unique(groups):
        mask = groups == group

        weights[mask] = (
            1.0 /
            max(1, int(np.sum(mask)))
        )

    weights *= (
        len(weights)
        /
        np.sum(weights)
    )

    return weights


def load_representation(
    npz_path,
    csv_path
):
    data = np.load(
        npz_path,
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

    groups = (
        np.asarray(
            data["groups"]
        )
        .astype(str)
    )

    ids = (
        np.asarray(
            data["sequence_ids"]
        )
        .astype(str)
    )

    rows = read_csv(
        csv_path
    )

    metadata = {
        r["sequence_id"]: r
        for r in rows
    }

    if len(ids) != len(X):
        raise RuntimeError(
            "NPZ / CSV length mismatch"
        )

    records = {}

    for i, sid in enumerate(ids):

        if sid not in metadata:
            raise RuntimeError(
                f"Missing metadata: {sid}"
            )

        r = metadata[sid]

        # Matching key independent of sequence_id.
        key = (
            r["session"],
            round(
                float(r["start_sec"]),
                2
            ),
            round(
                float(r["end_sec"]),
                2
            ),
        )

        records[key] = {
            "X":
                X[i],

            "y":
                int(y[i]),

            "group":
                groups[i],

            "sequence_id":
                sid,

            "start_sec":
                float(r["start_sec"]),

            "end_sec":
                float(r["end_sec"]),
        }

    return records


def evaluate(
    name,
    X,
    y,
    groups
):
    logo = LeaveOneGroupOut()

    p = np.full(
        len(y),
        np.nan,
        dtype=np.float64
    )

    pred = np.full(
        len(y),
        -1,
        dtype=np.int64
    )

    session_results = []

    for train_idx, test_idx in (
        logo.split(
            X,
            y,
            groups
        )
    ):
        held = str(
            np.unique(
                groups[test_idx]
            )[0]
        )

        model = make_model()

        weights = session_weights(
            groups[train_idx]
        )

        model.fit(
            X[train_idx],
            y[train_idx],
            classifier__sample_weight=weights,
        )

        prob = (
            model.predict_proba(
                X[test_idx]
            )[:, 1]
        )

        prediction = (
            prob >= THRESHOLD
        ).astype(
            np.int64
        )

        p[test_idx] = prob
        pred[test_idx] = prediction

        accuracy = float(
            np.mean(
                prediction
                ==
                y[test_idx]
            )
        )

        session_results.append({
            "session":
                held,

            "n":
                int(len(test_idx)),

            "true_label":
                (
                    "PRONE"
                    if int(y[test_idx][0]) == 1
                    else "SAFE"
                ),

            "accuracy":
                accuracy,

            "mean_p_prone":
                float(
                    np.mean(prob)
                ),
        })

    ba = float(
        balanced_accuracy_score(
            y,
            pred
        )
    )

    safe_recall = float(
        recall_score(
            y,
            pred,
            pos_label=0
        )
    )

    prone_recall = float(
        recall_score(
            y,
            pred,
            pos_label=1
        )
    )

    cm = (
        confusion_matrix(
            y,
            pred,
            labels=[0, 1]
        )
        .astype(int)
        .tolist()
    )

    worst = min(
        session_results,
        key=lambda r:
            r["accuracy"]
    )

    return {
        "name":
            name,

        "balanced_accuracy":
            ba,

        "safe_recall":
            safe_recall,

        "prone_recall":
            prone_recall,

        "confusion_matrix":
            cm,

        "worst_session":
            worst,

        "per_session":
            session_results,

        "probabilities":
            p,

        "predictions":
            pred,
    }


def main():

    print("=" * 100)
    print(
        "STEP245E - FAIR BODY8 vs ALL17 TEMPORAL POSE COMPARISON"
    )
    print("=" * 100)

    print(
        "Validation : Leave-One-Session-Out"
    )

    print(
        "Classifier : identical LogisticRegression"
    )

    print(
        "Threshold  : 0.5"
    )

    print(
        "Test2      : NOT USED"
    )

    body = load_representation(
        BODY8_NPZ,
        BODY8_CSV
    )

    all17 = load_representation(
        ALL17_NPZ,
        ALL17_CSV
    )

    common_keys = sorted(
        set(body.keys())
        &
        set(all17.keys())
    )

    print()
    print(
        "BODY8 sequences:",
        len(body)
    )

    print(
        "ALL17 sequences:",
        len(all17)
    )

    print(
        "COMMON sequences:",
        len(common_keys)
    )

    if len(common_keys) < 700:
        raise RuntimeError(
            "Too few aligned common windows"
        )

    X8 = np.stack([
        body[k]["X"]
        for k in common_keys
    ])

    X17 = np.stack([
        all17[k]["X"]
        for k in common_keys
    ])

    y = np.asarray([
        body[k]["y"]
        for k in common_keys
    ], dtype=np.int64)

    groups = np.asarray([
        body[k]["group"]
        for k in common_keys
    ])

    for key in common_keys:
        if (
            body[key]["y"]
            != all17[key]["y"]
        ):
            raise RuntimeError(
                f"Label mismatch: {key}"
            )

    print(
        "BODY8 shape:",
        X8.shape
    )

    print(
        "ALL17 shape:",
        X17.shape
    )

    print(
        "SAFE:",
        int(
            np.sum(y == 0)
        )
    )

    print(
        "PRONE:",
        int(
            np.sum(y == 1)
        )
    )

    print(
        "Sessions:",
        len(
            np.unique(groups)
        )
    )

    result8 = evaluate(
        "BODY8",
        X8,
        y,
        groups
    )

    result17 = evaluate(
        "ALL17",
        X17,
        y,
        groups
    )

    map8 = {
        r["session"]: r
        for r in result8[
            "per_session"
        ]
    }

    map17 = {
        r["session"]: r
        for r in result17[
            "per_session"
        ]
    }

    print()
    print("=" * 100)
    print(
        "PER-SESSION COMPARISON"
    )
    print("=" * 100)

    for session in sorted(
        map8.keys()
    ):
        a = map8[session]
        b = map17[session]

        delta = (
            b["accuracy"]
            -
            a["accuracy"]
        )

        print(
            f"{session:20s} "
            f"{a['true_label']:5s} "
            f"n={a['n']:4d} "
            f"BODY8={a['accuracy']:.4f} "
            f"ALL17={b['accuracy']:.4f} "
            f"delta={delta:+.4f}"
        )

    print()
    print("=" * 100)
    print(
        "GLOBAL COMPARISON"
    )
    print("=" * 100)

    print(
        f"{'Metric':28s} "
        f"{'BODY8':>10s} "
        f"{'ALL17':>10s} "
        f"{'Delta':>10s}"
    )

    metrics = [
        (
            "Balanced Accuracy",
            "balanced_accuracy"
        ),
        (
            "SAFE recall",
            "safe_recall"
        ),
        (
            "PRONE recall",
            "prone_recall"
        ),
    ]

    for title, key in metrics:
        a = result8[key]
        b = result17[key]

        print(
            f"{title:28s} "
            f"{a:10.4f} "
            f"{b:10.4f} "
            f"{b-a:+10.4f}"
        )

    print()
    print(
        "BODY8 confusion:",
        result8[
            "confusion_matrix"
        ]
    )

    print(
        "ALL17 confusion:",
        result17[
            "confusion_matrix"
        ]
    )

    print()

    print(
        "BODY8 worst:",
        result8[
            "worst_session"
        ][
            "session"
        ],
        f"{result8['worst_session']['accuracy']:.4f}"
    )

    print(
        "ALL17 worst:",
        result17[
            "worst_session"
        ][
            "session"
        ],
        f"{result17['worst_session']['accuracy']:.4f}"
    )

    # Important target session.
    print()
    print(
        "TARGET SESSION plus_safe_02"
    )

    print(
        "BODY8:",
        f"{map8['plus_safe_02']['accuracy']:.4f}",
        "mean_p_prone=",
        f"{map8['plus_safe_02']['mean_p_prone']:.4f}"
    )

    print(
        "ALL17:",
        f"{map17['plus_safe_02']['accuracy']:.4f}",
        "mean_p_prone=",
        f"{map17['plus_safe_02']['mean_p_prone']:.4f}"
    )

    summary = {
        "step":
            "STEP245E",

        "purpose":
            "Fair comparison on identical common temporal windows",

        "fresh_test2_used":
            False,

        "common_sequences":
            len(common_keys),

        "body8": {
            k: v
            for k, v
            in result8.items()
            if k not in (
                "probabilities",
                "predictions"
            )
        },

        "all17": {
            k: v
            for k, v
            in result17.items()
            if k not in (
                "probabilities",
                "predictions"
            )
        },
    }

    output = (
        OUT
        / "summary.json"
    )

    output.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "SUMMARY:",
        output
    )

    print(
        "FRESH TEST2 USED: FALSE"
    )


if __name__ == "__main__":
    main()
