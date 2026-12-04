#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import csv
import importlib.util
import math
import statistics

import cv2
import numpy as np


# ============================================================
# PATHS
# ============================================================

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

OUT = (
    ROOT
    / "results"
    / "step238b_geometry_audit"
)

OVERLAY_DIR = (
    OUT
    / "overlays"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

OVERLAY_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# COCO BODY17 INDICES
# ============================================================

NOSE = 0
LEFT_EAR = 3
RIGHT_EAR = 4

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

LEFT_HIP = 11
RIGHT_HIP = 12

CORE_IDS = [
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_HIP,
    RIGHT_HIP,
]

CORE_NAMES = [
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
]


# ============================================================
# HELPERS
# ============================================================

def load_module(
    name,
    path,
):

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
            f"Cannot import: {path}"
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


def euclidean(
    a,
    b,
):

    return float(
        np.linalg.norm(
            np.asarray(a)
            - np.asarray(b)
        )
    )


def finite_point(p):

    p = np.asarray(
        p,
        dtype=np.float64,
    )

    return bool(
        p.shape == (2,)
        and np.all(
            np.isfinite(p)
        )
    )


def inside_image(
    p,
    width,
    height,
):

    if not finite_point(p):
        return False

    x = float(p[0])
    y = float(p[1])

    return (
        0 <= x < width
        and
        0 <= y < height
    )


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


def draw_overlay(
    image,
    keypoints,
    scores,
    label,
    session,
    filename,
):

    out = image.copy()

    colors = {
        LEFT_SHOULDER:
            (0, 255, 0),

        RIGHT_SHOULDER:
            (0, 255, 0),

        LEFT_HIP:
            (255, 255, 0),

        RIGHT_HIP:
            (255, 255, 0),

        NOSE:
            (0, 0, 255),

        LEFT_EAR:
            (255, 0, 255),

        RIGHT_EAR:
            (255, 0, 255),
    }

    for idx in [
        NOSE,
        LEFT_EAR,
        RIGHT_EAR,
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_HIP,
        RIGHT_HIP,
    ]:

        p = keypoints[idx]

        if finite_point(p):

            x = int(
                round(
                    float(p[0])
                )
            )

            y = int(
                round(
                    float(p[1])
                )
            )

            cv2.circle(
                out,
                (x, y),
                5,
                colors[idx],
                -1,
            )

            cv2.putText(
                out,
                f"{idx}:{scores[idx]:.2f}",
                (
                    x + 5,
                    y - 5,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                colors[idx],
                1,
                cv2.LINE_AA,
            )

    ls = keypoints[
        LEFT_SHOULDER
    ]

    rs = keypoints[
        RIGHT_SHOULDER
    ]

    lh = keypoints[
        LEFT_HIP
    ]

    rh = keypoints[
        RIGHT_HIP
    ]

    shoulder_mid = (
        ls + rs
    ) / 2.0

    hip_mid = (
        lh + rh
    ) / 2.0

    cv2.line(
        out,
        tuple(
            np.round(
                shoulder_mid
            ).astype(int)
        ),
        tuple(
            np.round(
                hip_mid
            ).astype(int)
        ),
        (0, 165, 255),
        3,
    )

    cv2.putText(
        out,
        f"{label} | {session}",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.imwrite(
        str(
            OVERLAY_DIR
            / filename
        ),
        out,
    )


def median_or_nan(values):

    values = [
        float(v)
        for v in values
        if np.isfinite(v)
    ]

    if not values:
        return float("nan")

    return float(
        statistics.median(
            values
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "STEP238B - REAL INFANT RTMPOSE GEOMETRY AUDIT"
    )
    print("=" * 100)

    if not DATASET.exists():

        raise RuntimeError(
            f"Dataset not found: {DATASET}"
        )

    # Safety rule:
    # only development crop tree is used.
    if (
        str(DATASET)
        .rstrip("/")
        ==
        "/home/pi4/real_baby_validation_v2/videos"
    ):
        raise RuntimeError(
            "REFUSING TO USE FRESH TEST2 VIDEOS"
        )

    worker = load_module(
        "vision_worker_step238b",
        WORKER,
    )

    worker.verify_artifacts()

    runtime = (
        worker.load_runtime()
    )

    image_paths = sorted(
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
        "Development images:",
        len(image_paths),
    )

    if not image_paths:
        raise RuntimeError(
            "No development images found."
        )

    csv_path = (
        OUT
        / "step238b_geometry.csv"
    )

    rows = []

    # Select first / middle / last image
    # from each session for visual overlay.
    session_files = defaultdict(
        list
    )

    for path in image_paths:

        label = (
            path.parents[1].name
            .upper()
        )

        session = (
            path.parent.name
        )

        session_files[
            (
                label,
                session,
            )
        ].append(
            path
        )

    overlay_selected = set()

    for (
        label,
        session,
    ), paths in session_files.items():

        paths = sorted(
            paths
        )

        indices = {
            0,
            len(paths) // 2,
            len(paths) - 1,
        }

        for i in indices:
            overlay_selected.add(
                paths[i]
            )

    for n, path in enumerate(
        image_paths,
        start=1,
    ):

        image = cv2.imread(
            str(path)
        )

        if image is None:

            print(
                "SKIP unreadable:",
                path,
            )

            continue

        h, w = (
            image.shape[:2]
        )

        keypoints, scores = (
            infer_pose(
                image,
                runtime,
            )
        )

        if (
            keypoints.shape[0]
            < 17
            or
            scores.shape[0]
            < 17
        ):

            raise RuntimeError(
                f"Unexpected Body17 output: "
                f"{keypoints.shape}, "
                f"{scores.shape}"
            )

        label = (
            path.parents[1]
            .name
            .upper()
        )

        session = (
            path.parent.name
        )

        core_scores = [
            float(
                scores[idx]
            )
            for idx in CORE_IDS
        ]

        ls = keypoints[
            LEFT_SHOULDER
        ]

        rs = keypoints[
            RIGHT_SHOULDER
        ]

        lh = keypoints[
            LEFT_HIP
        ]

        rh = keypoints[
            RIGHT_HIP
        ]

        shoulder_mid = (
            ls + rs
        ) / 2.0

        hip_mid = (
            lh + rh
        ) / 2.0

        torso_vector = (
            shoulder_mid
            - hip_mid
        )

        torso_length = float(
            np.linalg.norm(
                torso_vector
            )
        )

        shoulder_width = (
            euclidean(
                ls,
                rs,
            )
        )

        hip_width = (
            euclidean(
                lh,
                rh,
            )
        )

        image_diag = float(
            math.hypot(
                w,
                h,
            )
        )

        torso_norm = (
            torso_length
            / image_diag
            if image_diag > 0
            else float("nan")
        )

        shoulder_norm = (
            shoulder_width
            / image_diag
            if image_diag > 0
            else float("nan")
        )

        # angle of hip->shoulder vector.
        # -90 deg approximately means head/up axis.
        axis_angle_deg = float(
            math.degrees(
                math.atan2(
                    torso_vector[1],
                    torso_vector[0],
                )
            )
        )

        core_inside = all(
            inside_image(
                keypoints[idx],
                w,
                h,
            )
            for idx in CORE_IDS
        )

        row = {
            "path":
                str(path),

            "label":
                label,

            "session":
                session,

            "width":
                w,

            "height":
                h,

            "left_shoulder_score":
                float(
                    scores[
                        LEFT_SHOULDER
                    ]
                ),

            "right_shoulder_score":
                float(
                    scores[
                        RIGHT_SHOULDER
                    ]
                ),

            "left_hip_score":
                float(
                    scores[
                        LEFT_HIP
                    ]
                ),

            "right_hip_score":
                float(
                    scores[
                        RIGHT_HIP
                    ]
                ),

            "core_mean_score":
                float(
                    np.mean(
                        core_scores
                    )
                ),

            "core_min_score":
                float(
                    np.min(
                        core_scores
                    )
                ),

            "all4_ge_020":
                int(
                    all(
                        s >= 0.20
                        for s
                        in core_scores
                    )
                ),

            "all4_ge_030":
                int(
                    all(
                        s >= 0.30
                        for s
                        in core_scores
                    )
                ),

            "all4_ge_050":
                int(
                    all(
                        s >= 0.50
                        for s
                        in core_scores
                    )
                ),

            "core_inside_image":
                int(
                    core_inside
                ),

            "shoulder_width":
                shoulder_width,

            "hip_width":
                hip_width,

            "torso_length":
                torso_length,

            "shoulder_width_norm":
                shoulder_norm,

            "torso_length_norm":
                torso_norm,

            "axis_angle_deg":
                axis_angle_deg,

            "nose_score":
                float(
                    scores[
                        NOSE
                    ]
                ),

            "left_ear_score":
                float(
                    scores[
                        LEFT_EAR
                    ]
                ),

            "right_ear_score":
                float(
                    scores[
                        RIGHT_EAR
                    ]
                ),
        }

        rows.append(
            row
        )

        if path in overlay_selected:

            overlay_name = (
                f"{label}_"
                f"{session}_"
                f"{path.stem}.jpg"
            )

            draw_overlay(
                image,
                keypoints,
                scores,
                label,
                session,
                overlay_name,
            )

        if (
            n % 25 == 0
            or
            n == len(
                image_paths
            )
        ):

            print(
                f"Processed "
                f"{n}/"
                f"{len(image_paths)}"
            )

    # ========================================================
    # SAVE CSV
    # ========================================================

    fieldnames = list(
        rows[0].keys()
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    def print_group(
        name,
        subset,
    ):

        n = len(
            subset
        )

        if n == 0:
            return

        print()
        print(
            "-" * 100
        )

        print(
            name,
            f"(n={n})"
        )

        print(
            "-" * 100
        )

        for threshold_col in [
            "all4_ge_020",
            "all4_ge_030",
            "all4_ge_050",
        ]:

            count = sum(
                int(
                    r[
                        threshold_col
                    ]
                )
                for r in subset
            )

            print(
                f"{threshold_col:20s}: "
                f"{count:4d}/{n} "
                f"({count/n:.3f})"
            )

        inside = sum(
            int(
                r[
                    "core_inside_image"
                ]
            )
            for r in subset
        )

        print(
            f"{'core_inside_image':20s}: "
            f"{inside:4d}/{n} "
            f"({inside/n:.3f})"
        )

        for key in [
            "core_mean_score",
            "core_min_score",
            "torso_length_norm",
            "shoulder_width_norm",
            "axis_angle_deg",
            "nose_score",
        ]:

            values = [
                float(
                    r[key]
                )
                for r in subset
            ]

            print(
                f"{key:20s}: "
                f"median="
                f"{median_or_nan(values):.4f}"
            )

    print()
    print("=" * 100)
    print(
        "GLOBAL SUMMARY"
    )
    print("=" * 100)

    print_group(
        "ALL",
        rows,
    )

    print_group(
        "SAFE",
        [
            r
            for r in rows
            if r[
                "label"
            ] == "SAFE"
        ],
    )

    print_group(
        "PRONE",
        [
            r
            for r in rows
            if r[
                "label"
            ] == "PRONE"
        ],
    )

    print()
    print("=" * 100)
    print(
        "SESSION SUMMARY"
    )
    print("=" * 100)

    grouped = defaultdict(
        list
    )

    for row in rows:

        grouped[
            (
                row[
                    "label"
                ],
                row[
                    "session"
                ],
            )
        ].append(
            row
        )

    session_summary_path = (
        OUT
        / "step238b_session_summary.csv"
    )

    session_summary = []

    for (
        label,
        session,
    ), subset in sorted(
        grouped.items()
    ):

        n = len(
            subset
        )

        ge30 = sum(
            r[
                "all4_ge_030"
            ]
            for r in subset
        )

        ge50 = sum(
            r[
                "all4_ge_050"
            ]
            for r in subset
        )

        inside = sum(
            r[
                "core_inside_image"
            ]
            for r in subset
        )

        record = {
            "label":
                label,

            "session":
                session,

            "n":
                n,

            "all4_ge_030_rate":
                ge30 / n,

            "all4_ge_050_rate":
                ge50 / n,

            "inside_rate":
                inside / n,

            "median_core_min":
                median_or_nan([
                    r[
                        "core_min_score"
                    ]
                    for r in subset
                ]),

            "median_torso_norm":
                median_or_nan([
                    r[
                        "torso_length_norm"
                    ]
                    for r in subset
                ]),

            "median_axis_angle":
                median_or_nan([
                    r[
                        "axis_angle_deg"
                    ]
                    for r in subset
                ]),
        }

        session_summary.append(
            record
        )

        print(
            f"{label:5s} "
            f"{session:24s} "
            f"n={n:3d} "
            f"all4>=.30="
            f"{ge30/n:.3f} "
            f"all4>=.50="
            f"{ge50/n:.3f} "
            f"inside="
            f"{inside/n:.3f} "
            f"core_min_med="
            f"{record['median_core_min']:.3f}"
        )

    with session_summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                session_summary[0]
                .keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            session_summary
        )

    print()
    print("=" * 100)
    print(
        "STEP238B COMPLETE"
    )
    print("=" * 100)

    print(
        "Geometry CSV :",
        csv_path,
    )

    print(
        "Session CSV  :",
        session_summary_path,
    )

    print(
        "Overlays     :",
        OVERLAY_DIR,
    )

    print(
        "Overlay count:",
        len(
            list(
                OVERLAY_DIR.glob(
                    "*.jpg"
                )
            )
        ),
    )


if __name__ == "__main__":
    main()
