#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict, Counter
import csv
import importlib.util
import sys

import cv2
import numpy as np
import torch


ROOT = Path(
    "/home/pi4/real_baby_fix_v1"
)

DATASET = Path(
    "/home/pi4/real_baby_validation_v2/"
    "data/real_infant_posture_v4"
)

WORKER = Path(
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "runtime/vision_v2_2_dual_view.py"
)

OFFICIAL_REPO = Path(
    "/home/pi4/external/"
    "Infant-Posture-Estimation"
)

CHECKPOINT = (
    OFFICIAL_REPO
    / "ckpts"
    / "2D_pose_based_model"
    / "kpts_ckpt.pth"
)

OUT = (
    ROOT
    / "results"
    / "step241a_official_posture"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

CLASSES = [
    "SUPINE",
    "PRONE",
    "SITTING",
    "STANDING",
]


def load_module(name, path):

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path,
        )
    )

    if (
        spec is None
        or spec.loader is None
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


def infer_pose(
    image,
    runtime,
):

    pose_module = (
        runtime[
            "pose_module"
        ]
    )

    pose_session = (
        runtime[
            "pose_session"
        ]
    )

    pose_w = int(
        runtime[
            "pose_w"
        ]
    )

    pose_h = int(
        runtime[
            "pose_h"
        ]
    )

    (
        pose_input,
        center,
        scale,
    ) = pose_module.preprocess(
        image,
        (
            pose_w,
            pose_h,
        ),
    )

    outputs = (
        pose_module.inference(
            pose_session,
            pose_input,
        )
    )

    (
        keypoints,
        scores,
    ) = pose_module.postprocess(
        outputs,
        (
            pose_w,
            pose_h,
        ),
        center,
        scale,
    )

    return (
        np.asarray(
            keypoints[0],
            dtype=np.float32,
        ),
        np.asarray(
            scores[0],
            dtype=np.float32,
        ),
    )


def build_official_feature(
    keypoints,
    scores,
):

    # ========================================================
    # Official SyRIP 2D classifier:
    # discard COCO joints 0..4
    # retain joints 5..16
    # => 12 joints × (x,y) = 24 values
    # ========================================================

    values = []

    for j in range(
        5,
        17,
    ):

        if (
            float(
                scores[j]
            )
            > 0.0
        ):

            values.append(
                float(
                    keypoints[
                        j,
                        0
                    ]
                )
            )

            values.append(
                float(
                    keypoints[
                        j,
                        1
                    ]
                )
            )

        else:

            values.extend(
                [
                    0.0,
                    0.0,
                ]
            )

    feature = np.asarray(
        values,
        dtype=np.float32,
    )

    xs = feature[
        0::2
    ].copy()

    ys = feature[
        1::2
    ].copy()

    len_x = float(
        np.max(xs)
        - np.min(xs)
    )

    len_y = float(
        np.max(ys)
        - np.min(ys)
    )

    if (
        len_x <= 1e-6
        or
        len_y <= 1e-6
    ):

        return None

    feature[
        0::2
    ] = (
        xs / len_x
        - 0.5
    )

    feature[
        1::2
    ] = (
        ys / len_y
        - 0.5
    )

    return feature


def load_official_model():

    sys.path.insert(
        0,
        str(
            OFFICIAL_REPO
        ),
    )

    from models import (
        Classifier_kpts
    )

    model = (
        Classifier_kpts()
    )

    try:

        checkpoint = torch.load(
            CHECKPOINT,
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:

        checkpoint = torch.load(
            CHECKPOINT,
            map_location="cpu",
        )

    if (
        isinstance(
            checkpoint,
            dict,
        )
        and
        "net" in checkpoint
    ):

        state = checkpoint[
            "net"
        ]

    else:

        state = checkpoint

    clean_state = {}

    for key, value in (
        state.items()
    ):

        if key.startswith(
            "module."
        ):

            key = key[
                len(
                    "module."
                ):
            ]

        clean_state[
            key
        ] = value

    model.load_state_dict(
        clean_state,
        strict=True,
    )

    model.eval()

    print(
        "Official Classifier_kpts loaded."
    )

    if isinstance(
        checkpoint,
        dict,
    ):

        print(
            "Official saved acc  :",
            checkpoint.get(
                "acc",
                "N/A",
            ),
        )

        print(
            "Official saved epoch:",
            checkpoint.get(
                "epoch",
                "N/A",
            ),
        )

    return model


def main():

    print("=" * 100)
    print(
        "STEP241A - OFFICIAL INFANT "
        "POSTURE CLASSIFIER BENCHMARK"
    )
    print("=" * 100)

    print(
        "Checkpoint:",
        CHECKPOINT,
    )

    print(
        "Development dataset:",
        DATASET,
    )

    if not CHECKPOINT.exists():

        raise RuntimeError(
            "Official checkpoint missing."
        )

    model = (
        load_official_model()
    )

    worker = load_module(
        "worker241a",
        WORKER,
    )

    worker.verify_artifacts()

    runtime = (
        worker.load_runtime()
    )

    paths = sorted(
        list(
            DATASET.glob(
                "safe/*/*.jpg"
            )
        )
        +
        list(
            DATASET.glob(
                "prone/*/*.jpg"
            )
        )
    )

    print(
        "Images:",
        len(paths),
    )

    rows = []

    session_correct = (
        defaultdict(list)
    )

    predictions = Counter()

    safe_total = 0
    safe_correct = 0

    prone_total = 0
    prone_correct = 0

    invalid = 0

    for i, path in enumerate(
        paths,
        start=1,
    ):

        true_label = (
            path.parents[1]
            .name
            .upper()
        )

        session = (
            path.parent.name
        )

        image = cv2.imread(
            str(path)
        )

        if image is None:

            invalid += 1
            continue

        (
            keypoints,
            scores,
        ) = infer_pose(
            image,
            runtime,
        )

        feature = (
            build_official_feature(
                keypoints,
                scores,
            )
        )

        if feature is None:

            invalid += 1
            continue

        x = (
            torch
            .from_numpy(
                feature
            )
            .reshape(
                1,
                24,
            )
        )

        with torch.no_grad():

            output = model(
                x
            )[0]

        probs = (
            output
            .detach()
            .cpu()
            .numpy()
        )

        pred_idx = int(
            np.argmax(
                probs
            )
        )

        pred_name = (
            CLASSES[
                pred_idx
            ]
        )

        predictions[
            pred_name
        ] += 1

        if true_label == "SAFE":

            safe_total += 1

            correct = (
                pred_name
                == "SUPINE"
            )

            if correct:
                safe_correct += 1

        else:

            prone_total += 1

            correct = (
                pred_name
                == "PRONE"
            )

            if correct:
                prone_correct += 1

        session_correct[
            session
        ].append(
            int(
                correct
            )
        )

        rows.append({
            "path":
                str(path),

            "true":
                true_label,

            "session":
                session,

            "pred":
                pred_name,

            "p_supine":
                float(
                    probs[0]
                ),

            "p_prone":
                float(
                    probs[1]
                ),

            "p_sitting":
                float(
                    probs[2]
                ),

            "p_standing":
                float(
                    probs[3]
                ),

            "core_min_score":
                float(
                    np.min(
                        scores[
                            [
                                5,
                                6,
                                11,
                                12,
                            ]
                        ]
                    )
                ),

            "correct":
                int(
                    correct
                ),
        })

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

    safe_recall = (
        safe_correct
        /
        max(
            safe_total,
            1,
        )
    )

    prone_recall = (
        prone_correct
        /
        max(
            prone_total,
            1,
        )
    )

    ba = (
        safe_recall
        +
        prone_recall
    ) / 2.0

    sleep_coverage = (
        (
            predictions[
                "SUPINE"
            ]
            +
            predictions[
                "PRONE"
            ]
        )
        /
        max(
            len(rows),
            1,
        )
    )

    print()
    print("=" * 100)
    print(
        "STEP241A RESULT"
    )
    print("=" * 100)

    print(
        "VALID            :",
        len(rows),
    )

    print(
        "INVALID          :",
        invalid,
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
        "Balanced Accuracy:",
        f"{ba:.4f}",
    )

    print(
        "Sleep coverage   :",
        f"{sleep_coverage:.4f}",
    )

    print()
    print(
        "PREDICTION DISTRIBUTION"
    )

    for cls in CLASSES:

        print(
            f"{cls:10s}:",
            predictions[
                cls
            ],
        )

    print()
    print(
        "PER SESSION"
    )

    session_acc = {}

    for session in sorted(
        session_correct
    ):

        values = (
            session_correct[
                session
            ]
        )

        acc = (
            sum(values)
            /
            len(values)
        )

        session_acc[
            session
        ] = acc

        print(
            f"{session:24s} "
            f"acc={acc:.4f} "
            f"n={len(values)}"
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

    csv_path = (
        OUT
        / "predictions.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    print()
    print(
        "CSV:",
        csv_path,
    )


if __name__ == "__main__":
    main()
