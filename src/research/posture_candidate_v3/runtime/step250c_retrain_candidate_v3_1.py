#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ultralytics import YOLO


# =============================================================================
# PATHS
# =============================================================================

V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

V2 = Path(
    "/home/pi4/posture_candidate_v2"
)

OLD_NPZ = (
    V2
    / "data"
    / "pose_sequences"
    / "development_v3_pose_sequences.npz"
)

D4_DATASET = (
    V3
    / "data"
    / "development_v4"
    / "dataset_v1"
)

D4_FRAME_MANIFEST = (
    D4_DATASET
    / "frame_manifest.csv"
)

STEP250B_SCRIPT = (
    V3
    / "runtime"
    / "step250b_evaluate_full_pipeline.py"
)

STEP250A_RESULT = (
    V3
    / "evidence"
    / "step250a_localizer_benchmark"
    / "STEP250A_RESULT.json"
)

STEP250B_RESULT = (
    V3
    / "evidence"
    / "step250b_full_pipeline"
    / "STEP250B_RESULT.json"
)

OUT = (
    V3
    / "evidence"
    / "step250c_candidate_v3_1"
)

MODEL_OUT = (
    V3
    / "models"
    / "posture_direct_temporal_body8_candidate_v3_1.joblib"
)

D4_NPZ = (
    OUT
    / "development_v4_candidate_v3_features.npz"
)

COMBINED_NPZ = (
    OUT
    / "combined_development_v3_v4_features.npz"
)


# =============================================================================
# LOCKED RECIPE
# =============================================================================

SEQUENCE_LENGTH = 5
SAMPLE_HZ = 4.0
THRESHOLD = 0.5

RANDOM_STATE = 20261004

LOGREG_C = 1.0

EXPECTED_V2_MODEL_SHA = (
    "e38f9d99bb743fab97ce3d2bd315230d6"
    "b922219f00d6b565ebeec68b58e36f8"
)

V2_MODEL = (
    V2
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v2.joblib"
)


# Development gate.
# Independent acceptance will still require Fresh TEST4.
GATE = {
    "combined_ba_min":
        0.85,

    "safe_recall_min":
        0.80,

    "prone_recall_min":
        0.80,

    "worst_group_accuracy_min":
        0.70,

    "development_v4_ba_min":
        0.75,
}


# =============================================================================
# UTILITIES
# =============================================================================

def sha256(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(
                block
            )

    return h.hexdigest()


def require(path: Path):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


def load_json(path: Path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_csv(path: Path):

    with path.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as f:

        return list(
            csv.DictReader(f)
        )


def save_csv(
    path: Path,
    rows
):

    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def load_module(
    name: str,
    path: Path
):

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path
        )
    )

    if (
        spec is None
        or
        spec.loader is None
    ):

        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = (
        importlib.util
        .module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    return module


# =============================================================================
# ROBUST OLD NPZ LOADER
# =============================================================================

def load_old_development():

    print()
    print("=" * 110)
    print(
        "OLD DEVELOPMENT V3 NPZ INSPECTION"
    )
    print("=" * 110)

    data = np.load(
        OLD_NPZ,
        allow_pickle=True
    )

    keys = list(
        data.files
    )

    for key in keys:

        arr = np.asarray(
            data[key]
        )

        print(
            f"{key:25s} "
            f"shape={arr.shape} "
            f"dtype={arr.dtype}"
        )

    # -----------------------------------------------------------------
    # Detect feature array: Nx120
    # -----------------------------------------------------------------

    feature_candidates = []

    for key in keys:

        arr = np.asarray(
            data[key]
        )

        if (
            arr.ndim == 2
            and
            arr.shape[1] == 120
        ):

            feature_candidates.append(
                key
            )

    if len(
        feature_candidates
    ) != 1:

        raise RuntimeError(
            "Could not uniquely identify "
            f"old 120-D feature array: "
            f"{feature_candidates}"
        )

    x_key = (
        feature_candidates[0]
    )

    X = np.asarray(
        data[x_key],
        dtype=np.float64
    )

    n = X.shape[0]

    # -----------------------------------------------------------------
    # Detect binary label
    # -----------------------------------------------------------------

    preferred_label_names = [
        "y",
        "labels",
        "label",
        "targets",
        "target",
    ]

    y_key = None

    for name in preferred_label_names:

        if name not in keys:
            continue

        arr = np.asarray(
            data[name]
        )

        if (
            arr.ndim == 1
            and
            len(arr) == n
        ):

            values = set(
                np.unique(
                    arr
                ).tolist()
            )

            if values.issubset(
                {0, 1}
            ):

                y_key = name
                break

    if y_key is None:

        candidates = []

        for key in keys:

            if key == x_key:
                continue

            arr = np.asarray(
                data[key]
            )

            if (
                arr.ndim != 1
                or
                len(arr) != n
            ):

                continue

            try:

                values = set(
                    np.unique(
                        arr.astype(
                            int
                        )
                    ).tolist()
                )

            except Exception:
                continue

            if values.issubset(
                {0, 1}
            ):

                candidates.append(
                    key
                )

        if len(
            candidates
        ) != 1:

            raise RuntimeError(
                "Could not uniquely identify "
                f"old label array: {candidates}"
            )

        y_key = (
            candidates[0]
        )

    y = np.asarray(
        data[y_key],
        dtype=np.int64
    )

    # -----------------------------------------------------------------
    # Detect session/group array
    # -----------------------------------------------------------------

    preferred_group_tokens = [
        "group",
        "session",
        "video",
        "source",
    ]

    group_candidates = []

    for key in keys:

        if key in (
            x_key,
            y_key
        ):
            continue

        arr = np.asarray(
            data[key]
        )

        if (
            arr.ndim != 1
            or
            len(arr) != n
        ):
            continue

        lower = key.lower()

        score = sum(
            token in lower
            for token in preferred_group_tokens
        )

        unique_count = len(
            np.unique(
                arr
            )
        )

        if (
            score > 0
            and
            2
            <= unique_count
            <
            n
        ):

            group_candidates.append(
                (
                    score,
                    key
                )
            )

    if not group_candidates:

        raise RuntimeError(
            "Could not identify old "
            "session/group array."
        )

    group_candidates.sort(
        reverse=True
    )

    group_key = (
        group_candidates[0][1]
    )

    groups_raw = np.asarray(
        data[group_key]
    ).astype(
        str
    )

    groups = np.asarray(
        [
            f"D3_{g}"
            for g in groups_raw
        ],
        dtype=object
    )

    print()
    print(
        "Selected feature key:",
        x_key
    )

    print(
        "Selected label key:",
        y_key
    )

    print(
        "Selected group key:",
        group_key
    )

    print(
        "Old X:",
        X.shape
    )

    print(
        "Old SAFE:",
        int(
            np.sum(
                y == 0
            )
        )
    )

    print(
        "Old PRONE:",
        int(
            np.sum(
                y == 1
            )
        )
    )

    print(
        "Old groups:",
        len(
            np.unique(
                groups
            )
        )
    )

    return (
        X,
        y,
        groups,
        x_key,
        y_key,
        group_key,
    )


# =============================================================================
# DEVELOPMENT V4 FEATURE EXTRACTION
# =============================================================================

def build_development_v4_features():

    print()
    print("=" * 110)
    print(
        "EXTRACT DEVELOPMENT V4 FEATURES WITH LOCALIZER C"
    )
    print("=" * 110)

    # Reuse the exact Candidate V3 extraction
    # implementation already tested in STEP250B.
    runtime = load_module(
        "step250b_runtime_reuse",
        STEP250B_SCRIPT
    )

    print(
        "Loading Baby V4..."
    )

    detector = YOLO(
        str(
            runtime.BABY_MODEL
        ),
        task="detect"
    )

    print(
        "Loading RTMPose..."
    )

    pose_module = (
        runtime.load_module(
            "rtmpose_helper_step250c",
            runtime.POSE_HELPER
        )
    )

    pose_session = (
        pose_module.build_session(
            str(
                runtime.POSE_MODEL
            ),
            "cpu"
        )
    )

    rows = read_csv(
        D4_FRAME_MANIFEST
    )

    rows.sort(
        key=lambda r:
            (
                r[
                    "segment_id"
                ],
                int(
                    r[
                        "sample_index"
                    ]
                )
            )
    )

    segment_frames = {}

    source_counts = Counter()

    for number, row in enumerate(
        rows,
        start=1
    ):

        frame_path = (
            D4_DATASET
            /
            row[
                "frame_path"
            ]
        )

        frame = cv2.imread(
            str(
                frame_path
            )
        )

        if frame is None:

            raise RuntimeError(
                f"Cannot read {frame_path}"
            )

        result = (
            runtime.extract_feature_c(
                detector,
                pose_module,
                pose_session,
                frame
            )
        )

        if (
            result[
                "feature"
            ]
            is None
        ):

            raise RuntimeError(
                "\nLocalizer C produced INVALID "
                "feature during STEP250C.\n"
                f"Frame: {row['frame_id']}\n"
                f"Reason: {result['reason']}"
            )

        source_counts[
            result[
                "source"
            ]
        ] += 1

        item = {
            "feature":
                np.asarray(
                    result[
                        "feature"
                    ],
                    dtype=np.float64
                ),

            "label":
                int(
                    row[
                        "label_id"
                    ]
                ),

            "video_id":
                int(
                    row[
                        "video_id"
                    ]
                ),

            "segment_id":
                row[
                    "segment_id"
                ],

            "sample_index":
                int(
                    row[
                        "sample_index"
                    ]
                ),

            "source":
                result[
                    "source"
                ],
        }

        segment_frames.setdefault(
            row[
                "segment_id"
            ],
            []
        ).append(
            item
        )

        if (
            number % 20 == 0
            or
            number == len(rows)
        ):

            print(
                f"[{number:3d}/{len(rows):3d}] "
                f"{row['segment_id']} "
                f"#{row['sample_index']} "
                f"{result['source']}"
            )

    X = []
    y = []
    groups = []
    segment_ids = []
    domains = []

    for segment_id in sorted(
        segment_frames
    ):

        items = (
            segment_frames[
                segment_id
            ]
        )

        items.sort(
            key=lambda x:
                x[
                    "sample_index"
                ]
        )

        n_windows = (
            len(items)
            -
            SEQUENCE_LENGTH
            +
            1
        )

        for i in range(
            n_windows
        ):

            window = items[
                i:
                i
                +
                SEQUENCE_LENGTH
            ]

            vector = np.concatenate(
                [
                    item[
                        "feature"
                    ]
                    for item in window
                ]
            )

            if vector.shape != (
                120,
            ):

                raise RuntimeError(
                    f"Unexpected D4 feature "
                    f"shape: {vector.shape}"
                )

            video_id = (
                window[0][
                    "video_id"
                ]
            )

            label = (
                window[0][
                    "label"
                ]
            )

            X.append(
                vector
            )

            y.append(
                label
            )

            groups.append(
                f"D4_video_{video_id:03d}"
            )

            segment_ids.append(
                segment_id
            )

            domains.append(
                "D4_INFACT_TRAIN"
            )

    X = np.asarray(
        X,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.int64
    )

    groups = np.asarray(
        groups,
        dtype=object
    )

    segment_ids = np.asarray(
        segment_ids,
        dtype=object
    )

    domains = np.asarray(
        domains,
        dtype=object
    )

    np.savez_compressed(
        D4_NPZ,
        X=X,
        y=y,
        groups=groups,
        segment_ids=segment_ids,
        domains=domains,
    )

    print()
    print(
        "Development V4 X:",
        X.shape
    )

    print(
        "Development V4 SAFE:",
        int(
            np.sum(
                y == 0
            )
        )
    )

    print(
        "Development V4 PRONE:",
        int(
            np.sum(
                y == 1
            )
        )
    )

    print(
        "Development V4 groups:",
        len(
            np.unique(
                groups
            )
        )
    )

    print(
        "Localizer sources:",
        dict(
            source_counts
        )
    )

    print(
        "Saved:",
        D4_NPZ
    )

    return (
        X,
        y,
        groups,
        segment_ids,
        domains,
    )


# =============================================================================
# SAMPLE WEIGHTS
# =============================================================================

def session_balanced_weights(
    groups
):

    groups = np.asarray(
        groups
    )

    counts = Counter(
        groups.tolist()
    )

    weights = np.asarray(
        [
            1.0
            /
            counts[
                group
            ]
            for group in groups
        ],
        dtype=np.float64
    )

    # Normalize to mean weight = 1.
    weights /= np.mean(
        weights
    )

    return weights


# =============================================================================
# MODEL
# =============================================================================

def make_model():

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "clf",
            LogisticRegression(
                C=LOGREG_C,
                class_weight="balanced",
                solver="liblinear",
                max_iter=4000,
                random_state=RANDOM_STATE,
            )
        )
    ])


def recall_for_class(
    y_true,
    y_pred,
    klass
):

    mask = (
        y_true
        ==
        klass
    )

    if not np.any(
        mask
    ):

        return float(
            "nan"
        )

    return float(
        np.mean(
            y_pred[
                mask
            ]
            ==
            klass
        )
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 110)

    print(
        "STEP250C - RETRAIN POSTURE CANDIDATE V3.1"
    )

    print("=" * 110)

    print(
        "Development only: TRUE"
    )

    print(
        "Fresh TEST2 used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print(
        "Threshold tuning: FALSE"
    )

    print()

    for path in [
        OLD_NPZ,
        D4_FRAME_MANIFEST,
        STEP250B_SCRIPT,
        STEP250A_RESULT,
        STEP250B_RESULT,
        V2_MODEL,
    ]:

        require(
            path
        )

    # -----------------------------------------------------------------
    # Safety checks
    # -----------------------------------------------------------------

    if (
        sha256(
            V2_MODEL
        )
        !=
        EXPECTED_V2_MODEL_SHA
    ):

        raise RuntimeError(
            "Frozen Candidate V2 model SHA mismatch."
        )

    result_a = load_json(
        STEP250A_RESULT
    )

    if (
        float(
            result_a[
                "summary"
            ][
                "C"
            ][
                "sequence_coverage"
            ]
        )
        <
        0.999999
    ):

        raise RuntimeError(
            "Localizer C is not at 100% "
            "Development V4 sequence coverage."
        )

    result_b = load_json(
        STEP250B_RESULT
    )

    if (
        result_b[
            "fresh_test3_rerun"
        ]
        is not False
    ):

        raise RuntimeError(
            "TEST3 isolation failure."
        )

    # -----------------------------------------------------------------
    # OLD D3
    # -----------------------------------------------------------------

    (
        X3,
        y3,
        groups3,
        old_x_key,
        old_y_key,
        old_group_key,
    ) = load_old_development()

    if X3.shape[1] != 120:

        raise RuntimeError(
            "Old Development V3 is not 120-D."
        )

    # -----------------------------------------------------------------
    # NEW D4
    # -----------------------------------------------------------------

    (
        X4,
        y4,
        groups4,
        segment4,
        domain4,
    ) = build_development_v4_features()

    # -----------------------------------------------------------------
    # COMBINE
    # -----------------------------------------------------------------

    X = np.concatenate(
        [
            X3,
            X4
        ],
        axis=0
    )

    y = np.concatenate(
        [
            y3,
            y4
        ]
    )

    groups = np.concatenate(
        [
            groups3,
            groups4
        ]
    )

    domain = np.asarray(
        (
            [
                "D3_LOCAL"
            ]
            *
            len(
                X3
            )
        )
        +
        (
            [
                "D4_INFACT_TRAIN"
            ]
            *
            len(
                X4
            )
        ),
        dtype=object
    )

    np.savez_compressed(
        COMBINED_NPZ,
        X=X,
        y=y,
        groups=groups,
        domain=domain,
    )

    print()
    print("=" * 110)

    print(
        "COMBINED DEVELOPMENT"
    )

    print("=" * 110)

    print(
        "X:",
        X.shape
    )

    print(
        "SAFE:",
        int(
            np.sum(
                y == 0
            )
        )
    )

    print(
        "PRONE:",
        int(
            np.sum(
                y == 1
            )
        )
    )

    print(
        "Groups:",
        len(
            np.unique(
                groups
            )
        )
    )

    print(
        "D3 sequences:",
        len(
            X3
        )
    )

    print(
        "D4 sequences:",
        len(
            X4
        )
    )

    # -----------------------------------------------------------------
    # LEAVE-ONE-GROUP-OUT
    # -----------------------------------------------------------------

    logo = LeaveOneGroupOut()

    probabilities = np.full(
        len(y),
        np.nan,
        dtype=np.float64
    )

    predictions = np.full(
        len(y),
        -1,
        dtype=np.int64
    )

    oof_rows = []

    unique_groups = np.unique(
        groups
    )

    print()
    print("=" * 110)

    print(
        "LEAVE-ONE-GROUP-OUT EVALUATION"
    )

    print("=" * 110)

    for fold_index, (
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

        held_group = (
            np.unique(
                groups[
                    test_idx
                ]
            )[0]
        )

        model = make_model()

        train_weights = (
            session_balanced_weights(
                groups[
                    train_idx
                ]
            )
        )

        model.fit(
            X[
                train_idx
            ],
            y[
                train_idx
            ],
            clf__sample_weight=train_weights,
        )

        p = model.predict_proba(
            X[
                test_idx
            ]
        )[:, 1]

        pred = (
            p
            >=
            THRESHOLD
        ).astype(
            np.int64
        )

        probabilities[
            test_idx
        ] = p

        predictions[
            test_idx
        ] = pred

        accuracy = float(
            np.mean(
                pred
                ==
                y[
                    test_idx
                ]
            )
        )

        fold_ba = float(
            balanced_accuracy_score(
                y[
                    test_idx
                ],
                pred
            )
        )

        print(
            f"[{fold_index:02d}/"
            f"{len(unique_groups):02d}] "
            f"{held_group:28s} "
            f"n={len(test_idx):3d} "
            f"acc={accuracy:.4f} "
            f"BA={fold_ba:.4f}"
        )

        for idx in test_idx:

            oof_rows.append({
                "index":
                    int(
                        idx
                    ),

                "group":
                    str(
                        groups[
                            idx
                        ]
                    ),

                "domain":
                    str(
                        domain[
                            idx
                        ]
                    ),

                "true_label":
                    int(
                        y[
                            idx
                        ]
                    ),

                "p_prone":
                    float(
                        probabilities[
                            idx
                        ]
                    ),

                "prediction":
                    int(
                        predictions[
                            idx
                        ]
                    ),

                "correct":
                    bool(
                        predictions[
                            idx
                        ]
                        ==
                        y[
                            idx
                        ]
                    ),
            })

    # -----------------------------------------------------------------
    # GLOBAL OOF
    # -----------------------------------------------------------------

    if np.any(
        predictions < 0
    ):

        raise RuntimeError(
            "Incomplete OOF predictions."
        )

    ba = float(
        balanced_accuracy_score(
            y,
            predictions
        )
    )

    safe_recall = (
        recall_for_class(
            y,
            predictions,
            0
        )
    )

    prone_recall = (
        recall_for_class(
            y,
            predictions,
            1
        )
    )

    cm = confusion_matrix(
        y,
        predictions,
        labels=[
            0,
            1
        ]
    )

    # -----------------------------------------------------------------
    # PER GROUP
    # -----------------------------------------------------------------

    group_rows = []

    for group in sorted(
        np.unique(
            groups
        )
    ):

        mask = (
            groups
            ==
            group
        )

        accuracy = float(
            np.mean(
                predictions[
                    mask
                ]
                ==
                y[
                    mask
                ]
            )
        )

        group_ba = float(
            balanced_accuracy_score(
                y[
                    mask
                ],
                predictions[
                    mask
                ]
            )
        )

        group_rows.append({
            "group":
                str(
                    group
                ),

            "domain":
                str(
                    domain[
                        mask
                    ][0]
                ),

            "n":
                int(
                    np.sum(
                        mask
                    )
                ),

            "accuracy":
                accuracy,

            "balanced_accuracy":
                group_ba,

            "mean_p_prone":
                float(
                    np.mean(
                        probabilities[
                            mask
                        ]
                    )
                ),
        })

    worst_group = min(
        group_rows,
        key=lambda r:
            r[
                "accuracy"
            ]
    )

    # -----------------------------------------------------------------
    # DOMAIN-SPECIFIC OOF
    # -----------------------------------------------------------------

    domain_metrics = {}

    for domain_name in [
        "D3_LOCAL",
        "D4_INFACT_TRAIN",
    ]:

        mask = (
            domain
            ==
            domain_name
        )

        domain_y = (
            y[
                mask
            ]
        )

        domain_pred = (
            predictions[
                mask
            ]
        )

        domain_metrics[
            domain_name
        ] = {
            "n":
                int(
                    np.sum(
                        mask
                    )
                ),

            "balanced_accuracy":
                float(
                    balanced_accuracy_score(
                        domain_y,
                        domain_pred
                    )
                ),

            "safe_recall":
                recall_for_class(
                    domain_y,
                    domain_pred,
                    0
                ),

            "prone_recall":
                recall_for_class(
                    domain_y,
                    domain_pred,
                    1
                ),

            "accuracy":
                float(
                    np.mean(
                        domain_y
                        ==
                        domain_pred
                    )
                ),
        }

    # -----------------------------------------------------------------
    # ACCEPTANCE GATE
    # -----------------------------------------------------------------

    passed = (
        ba
        >=
        GATE[
            "combined_ba_min"
        ]
        and
        safe_recall
        >=
        GATE[
            "safe_recall_min"
        ]
        and
        prone_recall
        >=
        GATE[
            "prone_recall_min"
        ]
        and
        worst_group[
            "accuracy"
        ]
        >=
        GATE[
            "worst_group_accuracy_min"
        ]
        and
        domain_metrics[
            "D4_INFACT_TRAIN"
        ][
            "balanced_accuracy"
        ]
        >=
        GATE[
            "development_v4_ba_min"
        ]
    )

    decision = (
        "PASS_READY_FOR_ERROR_AUDIT"
        if passed
        else
        "NEEDS_FURTHER_DEVELOPMENT"
    )

    # -----------------------------------------------------------------
    # TRAIN FINAL DEVELOPMENT CANDIDATE
    # -----------------------------------------------------------------

    model_sha = None

    if passed:

        final_model = make_model()

        final_weights = (
            session_balanced_weights(
                groups
            )
        )

        final_model.fit(
            X,
            y,
            clf__sample_weight=final_weights,
        )

        artifact = {
            "candidate":
                "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1",

            "status":
                "TRAINED_NOT_YET_FROZEN",

            "model":
                final_model,

            "threshold":
                THRESHOLD,

            "sequence_length":
                SEQUENCE_LENGTH,

            "sample_hz":
                SAMPLE_HZ,

            "feature_dim":
                120,

            "feature":
                "BODY8_NORMALIZED_TEMPORAL",

            "localizer":
                (
                    "BabyV4>=0.001 -> "
                    "crop RTMPose -> "
                    "full-frame RTMPose fallback"
                ),

            "logistic_regression": {
                "C":
                    LOGREG_C,

                "class_weight":
                    "balanced",

                "solver":
                    "liblinear",

                "max_iter":
                    4000,

                "random_state":
                    RANDOM_STATE,
            },

            "training_sources": [
                "Development V3 local videos",
                "InfAct official TRAIN Development V4",
            ],

            "forbidden_sources": [
                "Fresh TEST2",
                "Fresh TEST3",
                "InfAct official TEST split",
                "InfAct REST split",
            ],

            "development_only":
                True,
        }

        joblib.dump(
            artifact,
            MODEL_OUT
        )

        model_sha = sha256(
            MODEL_OUT
        )

    # -----------------------------------------------------------------
    # SAVE EVIDENCE
    # -----------------------------------------------------------------

    save_csv(
        OUT
        / "STEP250C_OOF_RESULTS.csv",
        sorted(
            oof_rows,
            key=lambda r:
                r[
                    "index"
                ]
        )
    )

    save_csv(
        OUT
        / "STEP250C_GROUP_RESULTS.csv",
        group_rows
    )

    result = {
        "step":
            "STEP250C",

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1",

        "status":
            decision,

        "architecture": {
            "localizer":
                "C",

            "baby_threshold":
                0.001,

            "pose_fallback":
                "FULL_FRAME_RTMPOSE",

            "feature":
                "BODY8",

            "sample_hz":
                SAMPLE_HZ,

            "sequence_length":
                SEQUENCE_LENGTH,

            "classifier":
                "StandardScaler + LogisticRegression",

            "classifier_threshold":
                THRESHOLD,
        },

        "data": {
            "development_v3_sequences":
                int(
                    len(
                        X3
                    )
                ),

            "development_v4_sequences":
                int(
                    len(
                        X4
                    )
                ),

            "combined_sequences":
                int(
                    len(
                        X
                    )
                ),

            "groups":
                int(
                    len(
                        np.unique(
                            groups
                        )
                    )
                ),
        },

        "oof_metrics": {
            "balanced_accuracy":
                ba,

            "safe_recall":
                safe_recall,

            "prone_recall":
                prone_recall,

            "confusion_matrix":
                cm.tolist(),

            "worst_group":
                worst_group,

            "domains":
                domain_metrics,
        },

        "gate":
            GATE,

        "model_saved":
            bool(
                passed
            ),

        "model_path":
            (
                str(
                    MODEL_OUT
                )
                if passed
                else None
            ),

        "model_sha256":
            model_sha,

        "old_npz_mapping": {
            "X_key":
                old_x_key,

            "y_key":
                old_y_key,

            "group_key":
                old_group_key,
        },

        "fresh_test2_used":
            False,

        "fresh_test3_rerun":
            False,

        "infact_test_used":
            False,

        "infact_rest_used":
            False,

        "threshold_tuned":
            False,

        "next_action":
            (
                "STEP250D_ERROR_AUDIT_AND_FREEZE"
                if passed
                else
                "STEP250D_FAILURE_ANALYSIS"
            ),
    }

    result_path = (
        OUT
        / "STEP250C_RESULT.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # -----------------------------------------------------------------
    # TERMINAL
    # -----------------------------------------------------------------

    print()
    print("=" * 110)

    print(
        "STEP250C FINAL RESULT"
    )

    print("=" * 110)

    print(
        f"Combined sequences : {len(X)}"
    )

    print(
        f"Groups             : "
        f"{len(np.unique(groups))}"
    )

    print()

    print(
        f"OOF Balanced Accuracy : "
        f"{ba:.4f}"
    )

    print(
        f"SAFE recall           : "
        f"{safe_recall:.4f}"
    )

    print(
        f"PRONE recall          : "
        f"{prone_recall:.4f}"
    )

    print(
        "Confusion matrix      :",
        cm.tolist()
    )

    print()

    print(
        "D3 OOF BA:",
        f"{domain_metrics['D3_LOCAL']['balanced_accuracy']:.4f}"
    )

    print(
        "D4 OOF BA:",
        f"{domain_metrics['D4_INFACT_TRAIN']['balanced_accuracy']:.4f}"
    )

    print()

    print(
        "Worst group:",
        worst_group[
            "group"
        ],
        f"accuracy={worst_group['accuracy']:.4f}"
    )

    print()

    print(
        "DECISION:",
        decision
    )

    if passed:

        print(
            "MODEL:",
            MODEL_OUT
        )

        print(
            "MODEL SHA256:",
            model_sha
        )

    else:

        print(
            "MODEL NOT SAVED"
        )

    print()

    print(
        "Fresh TEST2 used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print()

    print(
        "RESULT:",
        result_path
    )


if __name__ == "__main__":
    main()
