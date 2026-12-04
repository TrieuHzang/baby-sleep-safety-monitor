#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import csv
import importlib.util
import json
import sys

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    accuracy_score,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/home/pi4/real_baby_fix_v1"
)

STEP241A = (
    ROOT
    / "runtime_step241a_official_posture.py"
)

OUT = (
    ROOT
    / "results"
    / "step241d_official_latent_binary"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

SEED = 20261004


# ============================================================
# LOAD EXISTING STEP241A MODULE
# ============================================================

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


# ============================================================
# BINARY HEAD
# ============================================================

def make_binary_head():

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
                max_iter=3000,
                random_state=SEED,
            ),
        ),
    ])


# ============================================================
# METRICS
# ============================================================

def evaluate(
    y,
    pred,
    groups,
):

    cm = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    safe_recall = (
        tn
        / max(
            1,
            tn + fp,
        )
    )

    prone_recall = (
        tp
        / max(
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
            str(session)
        ] = float(
            accuracy_score(
                y[idx],
                pred[idx],
            )
        )

    worst = min(
        per_session.items(),
        key=lambda x: x[1],
    )

    return {
        "ba":
            float(ba),

        "safe_recall":
            float(safe_recall),

        "prone_recall":
            float(prone_recall),

        "cm":
            cm.tolist(),

        "per_session":
            per_session,

        "worst_session":
            worst,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "STEP241D - OFFICIAL INFANT LATENT "
        "REPRESENTATION -> SAFE/PRONE"
    )
    print("=" * 100)

    base = load_module(
        "step241a_base",
        STEP241A,
    )

    # --------------------------------------------------------
    # Load official infant posture model.
    # --------------------------------------------------------

    model = (
        base.load_official_model()
    )

    model.eval()

    # --------------------------------------------------------
    # Find the FINAL nn.Linear dynamically.
    #
    # We capture the input TO that layer.
    # Expected:
    #
    # latent dimension = 16
    # final output      = 4 classes
    # --------------------------------------------------------

    linear_layers = [
        module
        for module in model.modules()
        if isinstance(
            module,
            nn.Linear,
        )
    ]

    if not linear_layers:

        raise RuntimeError(
            "No nn.Linear found in official model."
        )

    final_linear = (
        linear_layers[-1]
    )

    print()
    print(
        "Final Linear:"
    )

    print(
        "  in_features :",
        final_linear.in_features,
    )

    print(
        "  out_features:",
        final_linear.out_features,
    )

    if (
        final_linear.in_features
        != 16
        or
        final_linear.out_features
        != 4
    ):

        raise RuntimeError(
            "Unexpected official architecture."
        )

    latent_cache = {}

    def capture_latent(
        module,
        inputs,
    ):

        latent_cache[
            "z"
        ] = (
            inputs[0]
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
            .astype(
                np.float32
            )
        )

    hook = (
        final_linear
        .register_forward_pre_hook(
            capture_latent
        )
    )

    # --------------------------------------------------------
    # Existing RTMPose runtime.
    # --------------------------------------------------------

    worker = base.load_module(
        "worker241d",
        base.WORKER,
    )

    worker.verify_artifacts()

    runtime = (
        worker.load_runtime()
    )

    # --------------------------------------------------------
    # DEVELOPMENT ONLY.
    # TEST2 is not touched.
    # --------------------------------------------------------

    paths = sorted(
        list(
            base.DATASET.glob(
                "safe/*/*.jpg"
            )
        )
        +
        list(
            base.DATASET.glob(
                "prone/*/*.jpg"
            )
        )
    )

    print()
    print(
        "Development images:",
        len(paths),
    )

    records = []
    features = []

    invalid = 0

    for i, path in enumerate(
        paths,
        start=1,
    ):

        image = cv2.imread(
            str(path)
        )

        if image is None:

            invalid += 1
            continue

        (
            keypoints,
            scores,
        ) = base.infer_pose(
            image,
            runtime,
        )

        feature24 = (
            base.build_official_feature(
                keypoints,
                scores,
            )
        )

        if feature24 is None:

            invalid += 1
            continue

        x = (
            torch
            .from_numpy(
                feature24
            )
            .reshape(
                1,
                24,
            )
        )

        latent_cache.clear()

        with torch.no_grad():

            _ = model(
                x
            )

        if (
            "z"
            not in latent_cache
        ):

            raise RuntimeError(
                "Latent hook failed."
            )

        z = latent_cache[
            "z"
        ]

        if z.shape != (16,):

            raise RuntimeError(
                f"Unexpected latent shape: {z.shape}"
            )

        label_name = (
            path.parents[1]
            .name
            .upper()
        )

        session = (
            path.parent.name
        )

        y = (
            0
            if label_name == "SAFE"
            else 1
        )

        records.append({
            "path":
                str(path),

            "session":
                session,

            "label_name":
                label_name,

            "y":
                y,
        })

        features.append(
            z
        )

        if (
            i % 25 == 0
            or
            i == len(paths)
        ):

            print(
                f"Processed "
                f"{i}/"
                f"{len(paths)}"
            )

    hook.remove()

    X = np.asarray(
        features,
        dtype=np.float32,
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

    print()
    print(
        "Valid:",
        len(records),
    )

    print(
        "Invalid:",
        invalid,
    )

    print(
        "Feature matrix:",
        X.shape,
    )

    print(
        "SAFE:",
        int(
            np.sum(
                y == 0
            )
        ),
    )

    print(
        "PRONE:",
        int(
            np.sum(
                y == 1
            )
        ),
    )

    # ========================================================
    # GROUPED CV
    # ========================================================

    splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    indices = np.arange(
        len(records)
    )

    oof_pred = np.full(
        len(records),
        -1,
        dtype=np.int64,
    )

    oof_prob = np.full(
        len(records),
        np.nan,
        dtype=np.float64,
    )

    folds = []

    for fold, (
        train_idx,
        val_idx,
    ) in enumerate(
        splitter.split(
            indices,
            y,
            groups,
        ),
        start=1,
    ):

        binary_head = (
            make_binary_head()
        )

        binary_head.fit(
            X[
                train_idx
            ],
            y[
                train_idx
            ],
        )

        pred = binary_head.predict(
            X[
                val_idx
            ]
        )

        prob = (
            binary_head
            .predict_proba(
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

        result = evaluate(
            y[
                val_idx
            ],
            pred,
            groups[
                val_idx
            ],
        )

        val_sessions = sorted(
            np.unique(
                groups[
                    val_idx
                ]
            )
        )

        print()
        print("=" * 100)
        print(
            f"FOLD {fold}"
        )
        print("=" * 100)

        print(
            "VAL SESSIONS:",
            val_sessions,
        )

        print(
            "BA          :",
            f"{result['ba']:.4f}",
        )

        print(
            "SAFE recall :",
            f"{result['safe_recall']:.4f}",
        )

        print(
            "PRONE recall:",
            f"{result['prone_recall']:.4f}",
        )

        print(
            "CM          :",
            result["cm"],
        )

        for (
            session,
            acc,
        ) in sorted(
            result[
                "per_session"
            ].items()
        ):

            print(
                f"  {session:24s} "
                f"{acc:.4f}"
            )

        folds.append({
            "fold":
                fold,

            "val_sessions":
                [
                    str(x)
                    for x in val_sessions
                ],

            **result,
        })

    # ========================================================
    # GLOBAL OOF
    # ========================================================

    result = evaluate(
        y,
        oof_pred,
        groups,
    )

    print()
    print("=" * 100)
    print(
        "STEP241D GLOBAL OOF RESULT"
    )
    print("=" * 100)

    print(
        "Balanced Accuracy:",
        f"{result['ba']:.4f}",
    )

    print(
        "SAFE recall      :",
        f"{result['safe_recall']:.4f}",
    )

    print(
        "PRONE recall     :",
        f"{result['prone_recall']:.4f}",
    )

    print(
        "Confusion matrix :",
        result["cm"],
    )

    print()
    print(
        "PER-SESSION OOF ACCURACY"
    )

    for (
        session,
        acc,
    ) in sorted(
        result[
            "per_session"
        ].items()
    ):

        print(
            f"{session:24s} "
            f"{acc:.4f}"
        )

    print()
    print(
        "Worst session:",
        result[
            "worst_session"
        ],
    )

    # ========================================================
    # SAME DEVELOPMENT GATE
    # ========================================================

    worst_acc = float(
        result[
            "worst_session"
        ][1]
    )

    passed = (
        result["ba"] >= 0.85
        and
        result[
            "safe_recall"
        ] >= 0.80
        and
        result[
            "prone_recall"
        ] >= 0.80
        and
        worst_acc >= 0.70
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
    # SAVE FEATURES + OOF
    # ========================================================

    features_csv = (
        OUT
        / "latent_features.csv"
    )

    with features_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        fields = (
            [
                "path",
                "session",
                "true",
            ]
            +
            [
                f"z{i:02d}"
                for i in range(
                    16
                )
            ]
        )

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for i, record in enumerate(
            records
        ):

            row = {
                "path":
                    record["path"],

                "session":
                    record["session"],

                "true":
                    record[
                        "label_name"
                    ],
            }

            for j in range(
                16
            ):

                row[
                    f"z{j:02d}"
                ] = float(
                    X[i, j]
                )

            writer.writerow(
                row
            )

    oof_csv = (
        OUT
        / "oof_predictions.csv"
    )

    with oof_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "path",
                "session",
                "true",
                "p_prone",
                "pred",
            ],
        )

        writer.writeheader()

        for i, record in enumerate(
            records
        ):

            writer.writerow({
                "path":
                    record["path"],

                "session":
                    record["session"],

                "true":
                    record[
                        "label_name"
                    ],

                "p_prone":
                    float(
                        oof_prob[i]
                    ),

                "pred":
                    (
                        "PRONE"
                        if oof_pred[i] == 1
                        else "SAFE"
                    ),
            })

    # ========================================================
    # ONLY FIT FINAL MODEL IF GROUPED GATE PASSES
    # ========================================================

    final_path = None

    if passed:

        final_head = (
            make_binary_head()
        )

        final_head.fit(
            X,
            y,
        )

        final_path = (
            OUT
            / "official_latent_binary_head.joblib"
        )

        joblib.dump(
            final_head,
            final_path,
        )

    summary = {
        **result,

        "folds":
            folds,

        "gate":
            (
                "PASS"
                if passed
                else "REJECT"
            ),

        "feature_dimension":
            16,

        "final_model":
            (
                None
                if final_path is None
                else str(
                    final_path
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
    print(
        "Final binary head:",
        final_path,
    )


if __name__ == "__main__":
    main()
