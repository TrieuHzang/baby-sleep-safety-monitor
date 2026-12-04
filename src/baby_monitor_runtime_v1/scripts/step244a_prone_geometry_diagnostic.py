#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path("/home/pi4/baby_monitor_runtime_v1")
DATASET = Path(
    "/home/pi4/real_baby_validation_v2/"
    "data/real_infant_posture_v4"
)

OUT = (
    ROOT
    / "evidence"
    / "posture"
    / "step244a_prone_geometry_diagnostic"
)

OUT.mkdir(parents=True, exist_ok=True)

RUNTIME = ROOT / "runtime"
sys.path.insert(0, str(RUNTIME))

from vision_engine import VisionEngine, official_feature


CLASSES = [
    "SUPINE",
    "PRONE",
    "SITTING",
    "STANDING",
]

EXCLUDED_SESSION = "old_prone_tummy"


def midpoint(kpts, a, b):
    return (
        np.asarray(kpts[a], dtype=np.float64)
        +
        np.asarray(kpts[b], dtype=np.float64)
    ) / 2.0


def distance(a, b):
    return float(
        np.linalg.norm(
            np.asarray(a) - np.asarray(b)
        )
    )


def vector_angle_deg(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na < 1e-9 or nb < 1e-9:
        return None

    cosine = float(
        np.dot(a, b) / (na * nb)
    )

    cosine = max(-1.0, min(1.0, cosine))

    return float(
        np.degrees(
            np.arccos(cosine)
        )
    )


def axis_angle_deg(v):
    v = np.asarray(v, dtype=np.float64)

    if np.linalg.norm(v) < 1e-9:
        return None

    angle = math.degrees(
        math.atan2(
            float(v[1]),
            float(v[0])
        )
    )

    return float(angle)


def safe_corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    valid = (
        np.isfinite(a)
        &
        np.isfinite(b)
    )

    if np.sum(valid) < 3:
        return None

    aa = a[valid]
    bb = b[valid]

    if (
        np.std(aa) < 1e-12
        or
        np.std(bb) < 1e-12
    ):
        return None

    return float(
        np.corrcoef(
            aa,
            bb
        )[0, 1]
    )


def geometry_features(kpts, scores, width, height):
    shoulder = midpoint(kpts, 5, 6)
    hip = midpoint(kpts, 11, 12)
    knee = midpoint(kpts, 13, 14)
    ankle = midpoint(kpts, 15, 16)

    torso = hip - shoulder
    thigh = knee - hip
    shin = ankle - knee

    diag = math.sqrt(
        width * width
        +
        height * height
    )

    shoulder_width = distance(
        kpts[5],
        kpts[6]
    )

    hip_width = distance(
        kpts[11],
        kpts[12]
    )

    torso_length = distance(
        shoulder,
        hip
    )

    thigh_length = distance(
        hip,
        knee
    )

    knee_fold_angle = vector_angle_deg(
        -thigh,
        shin
    )

    torso_thigh_angle = vector_angle_deg(
        torso,
        thigh
    )

    return {
        "core_min":
            float(
                np.min(
                    np.asarray(scores)[
                        [5, 6, 11, 12]
                    ]
                )
            ),

        "knee_min":
            float(
                np.min(
                    np.asarray(scores)[
                        [13, 14]
                    ]
                )
            ),

        "ankle_min":
            float(
                np.min(
                    np.asarray(scores)[
                        [15, 16]
                    ]
                )
            ),

        "shoulder_mid_x_norm":
            float(
                shoulder[0] / width
            ),

        "shoulder_mid_y_norm":
            float(
                shoulder[1] / height
            ),

        "hip_mid_x_norm":
            float(
                hip[0] / width
            ),

        "hip_mid_y_norm":
            float(
                hip[1] / height
            ),

        "knee_mid_x_norm":
            float(
                knee[0] / width
            ),

        "knee_mid_y_norm":
            float(
                knee[1] / height
            ),

        "torso_length_norm":
            float(
                torso_length / diag
            ),

        "thigh_length_norm":
            float(
                thigh_length / diag
            ),

        "shoulder_width_norm":
            float(
                shoulder_width / diag
            ),

        "hip_width_norm":
            float(
                hip_width / diag
            ),

        "body_axis_deg":
            axis_angle_deg(
                torso
            ),

        "thigh_axis_deg":
            axis_angle_deg(
                thigh
            ),

        "torso_thigh_angle_deg":
            torso_thigh_angle,

        "knee_fold_angle_deg":
            knee_fold_angle,

        # Signed relative geometry.
        "hip_minus_shoulder_y_norm":
            float(
                (
                    hip[1]
                    -
                    shoulder[1]
                )
                / height
            ),

        "knee_minus_hip_y_norm":
            float(
                (
                    knee[1]
                    -
                    hip[1]
                )
                / height
            ),

        "knee_minus_hip_x_norm":
            float(
                (
                    knee[0]
                    -
                    hip[0]
                )
                / width
            ),
    }


def draw_pose(image, kpts, scores):
    out = image.copy()

    edges = [
        (5, 6),
        (5, 11),
        (6, 12),
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
    ]

    for a, b in edges:
        if (
            scores[a] >= 0.02
            and
            scores[b] >= 0.02
        ):
            pa = tuple(
                np.round(
                    kpts[a]
                ).astype(int)
            )

            pb = tuple(
                np.round(
                    kpts[b]
                ).astype(int)
            )

            cv2.line(
                out,
                pa,
                pb,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

    for idx in [
        5, 6,
        11, 12,
        13, 14,
        15, 16,
    ]:
        if scores[idx] >= 0.02:
            point = tuple(
                np.round(
                    kpts[idx]
                ).astype(int)
            )

            cv2.circle(
                out,
                point,
                4,
                (0, 0, 255),
                -1,
                cv2.LINE_AA
            )

    return out


def make_contact_sheet(items, output):
    if not items:
        return

    tiles = []

    for item in items:
        image = cv2.imread(
            item["path"]
        )

        if image is None:
            continue

        overlay = draw_pose(
            image,
            item["_kpts"],
            item["_scores"]
        )

        h, w = overlay.shape[:2]

        tile_w = 360
        tile_h = max(
            1,
            int(
                h * tile_w / w
            )
        )

        overlay = cv2.resize(
            overlay,
            (tile_w, tile_h)
        )

        header_h = 72

        tile = np.zeros(
            (
                tile_h + header_h,
                tile_w,
                3
            ),
            dtype=np.uint8
        )

        tile[
            header_h:,
            :
        ] = overlay

        lines = [
            (
                f"{item['session']}  "
                f"STANDING={item['p_standing']:.3f}"
            ),
            (
                f"PRONE={item['p_prone']:.3f}  "
                f"BIN={item['calibrated_p_prone']:.3f}"
            ),
            (
                f"torso-thigh="
                f"{item['torso_thigh_angle_deg']:.1f}"
                if item[
                    "torso_thigh_angle_deg"
                ] is not None
                else "torso-thigh=NA"
            ),
        ]

        y = 19

        for text in lines:
            cv2.putText(
                tile,
                text,
                (6, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            y += 21

        tiles.append(tile)

    if not tiles:
        return

    cols = 4
    tile_h = max(
        x.shape[0]
        for x in tiles
    )

    rows = (
        len(tiles)
        +
        cols
        -
        1
    ) // cols

    sheet = np.full(
        (
            rows * tile_h,
            cols * 360,
            3
        ),
        255,
        dtype=np.uint8
    )

    for i, tile in enumerate(tiles):
        row = i // cols
        col = i % cols

        y = row * tile_h
        x = col * 360

        sheet[
            y:y + tile.shape[0],
            x:x + tile.shape[1]
        ] = tile

    cv2.imwrite(
        str(output),
        sheet
    )


def main():
    print("=" * 100)
    print(
        "STEP244A - DEVELOPMENT PRONE GEOMETRY DIAGNOSTIC"
    )
    print("=" * 100)

    print(
        "DATASET:",
        DATASET
    )

    print(
        "IMPORTANT: Fresh TEST2 videos are NOT read by this script."
    )

    engine = VisionEngine(
        ROOT
        / "config"
        / "system_config.json"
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
        "Development images:",
        len(paths)
    )

    records = []
    internal = []

    for i, path in enumerate(
        paths,
        start=1
    ):
        image = cv2.imread(
            str(path)
        )

        if image is None:
            print(
                "READ FAIL:",
                path
            )
            continue

        height, width = (
            image.shape[:2]
        )

        keypoints, scores = (
            engine._pose(
                image
            )
        )

        feature = official_feature(
            keypoints,
            scores
        )

        if feature is None:
            print(
                "FEATURE FAIL:",
                path
            )
            continue

        with torch.no_grad():
            probabilities = (
                engine.official(
                    torch.from_numpy(
                        feature
                    ).reshape(
                        1,
                        24
                    )
                )[0]
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float64
                )
            )

        p_supine = float(
            probabilities[0]
        )

        p_prone = float(
            probabilities[1]
        )

        p_sitting = float(
            probabilities[2]
        )

        p_standing = float(
            probabilities[3]
        )

        official_argmax = (
            CLASSES[
                int(
                    np.argmax(
                        probabilities
                    )
                )
            ]
        )

        calibration_feature = (
            probabilities
            .reshape(
                1,
                -1
            )
        )

        calibrated_p_prone = float(
            engine.posture.model.predict_proba(
                calibration_feature
            )[0, 1]
        )

        calibrated_label = (
            "PRONE"
            if calibrated_p_prone
            >= engine.posture.threshold
            else "SAFE"
        )

        label = (
            path.parents[1]
            .name
            .upper()
        )

        session = (
            path.parent.name
        )

        geometry = geometry_features(
            keypoints,
            scores,
            width,
            height
        )

        row = {
            "path":
                str(path),

            "session":
                session,

            "true_label":
                label,

            "included_dev_v2":
                (
                    session
                    != EXCLUDED_SESSION
                ),

            "p_supine":
                p_supine,

            "p_prone":
                p_prone,

            "p_sitting":
                p_sitting,

            "p_standing":
                p_standing,

            "official_argmax":
                official_argmax,

            "calibrated_p_prone":
                calibrated_p_prone,

            "calibrated_label":
                calibrated_label,

            **geometry,
        }

        records.append(
            row
        )

        internal.append({
            **row,
            "_kpts":
                keypoints.copy(),
            "_scores":
                scores.copy(),
        })

        if (
            i % 25 == 0
            or
            i == len(paths)
        ):
            print(
                f"Processed "
                f"{i}/{len(paths)}"
            )

    if not records:
        raise RuntimeError(
            "No valid development records."
        )

    # ------------------------------------------------------
    # Save all frame diagnostics
    # ------------------------------------------------------

    csv_path = (
        OUT
        / "development_geometry_predictions.csv"
    )

    fieldnames = list(
        records[0].keys()
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)

    # ------------------------------------------------------
    # Session summary
    # ------------------------------------------------------

    sessions = sorted(
        {
            row["session"]
            for row in records
        }
    )

    session_rows = []

    for session in sessions:
        rr = [
            r
            for r in records
            if r["session"] == session
        ]

        label = rr[0][
            "true_label"
        ]

        n = len(rr)

        standing_rate = float(
            np.mean([
                r[
                    "official_argmax"
                ]
                == "STANDING"
                for r in rr
            ])
        )

        prone_argmax_rate = float(
            np.mean([
                r[
                    "official_argmax"
                ]
                == "PRONE"
                for r in rr
            ])
        )

        binary_accuracy = float(
            np.mean([
                r[
                    "calibrated_label"
                ]
                == label
                for r in rr
            ])
        )

        session_rows.append({
            "session":
                session,

            "true_label":
                label,

            "included_dev_v2":
                rr[0][
                    "included_dev_v2"
                ],

            "n":
                n,

            "mean_p_supine":
                float(
                    np.mean([
                        r["p_supine"]
                        for r in rr
                    ])
                ),

            "mean_p_prone":
                float(
                    np.mean([
                        r["p_prone"]
                        for r in rr
                    ])
                ),

            "mean_p_sitting":
                float(
                    np.mean([
                        r["p_sitting"]
                        for r in rr
                    ])
                ),

            "mean_p_standing":
                float(
                    np.mean([
                        r["p_standing"]
                        for r in rr
                    ])
                ),

            "standing_argmax_rate":
                standing_rate,

            "prone_argmax_rate":
                prone_argmax_rate,

            "mean_calibrated_p_prone":
                float(
                    np.mean([
                        r[
                            "calibrated_p_prone"
                        ]
                        for r in rr
                    ])
                ),

            "binary_accuracy":
                binary_accuracy,

            "mean_torso_thigh_angle":
                float(
                    np.mean([
                        r[
                            "torso_thigh_angle_deg"
                        ]
                        for r in rr
                        if r[
                            "torso_thigh_angle_deg"
                        ]
                        is not None
                    ])
                ),
        })

    session_csv = (
        OUT
        / "session_summary.csv"
    )

    with session_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                session_rows[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(
            session_rows
        )

    # ------------------------------------------------------
    # Analyze only in-scope DEV V2 true PRONE
    # ------------------------------------------------------

    prone = [
        r
        for r in records
        if (
            r["true_label"]
            == "PRONE"
            and
            r["included_dev_v2"]
        )
    ]

    geometry_names = [
        "core_min",
        "knee_min",
        "torso_length_norm",
        "thigh_length_norm",
        "body_axis_deg",
        "thigh_axis_deg",
        "torso_thigh_angle_deg",
        "knee_fold_angle_deg",
        "hip_minus_shoulder_y_norm",
        "knee_minus_hip_y_norm",
        "knee_minus_hip_x_norm",
    ]

    correlations = {}

    for name in geometry_names:
        x = []
        y = []

        for row in prone:
            value = row[name]

            if value is None:
                continue

            x.append(
                float(value)
            )

            y.append(
                float(
                    row[
                        "p_standing"
                    ]
                )
            )

        correlations[
            name
        ] = safe_corr(
            x,
            y
        )

    # ------------------------------------------------------
    # Top true-PRONE development frames by p_standing
    # ------------------------------------------------------

    top_internal = sorted(
        [
            r
            for r in internal
            if (
                r["true_label"]
                == "PRONE"
                and
                r[
                    "included_dev_v2"
                ]
            )
        ],
        key=lambda r:
            r["p_standing"],
        reverse=True
    )[:24]

    top_csv = (
        OUT
        / "top_prone_by_p_standing.csv"
    )

    with top_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        top_fields = [
            k
            for k in records[0].keys()
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=top_fields
        )

        writer.writeheader()

        for item in top_internal:
            writer.writerow({
                k: item[k]
                for k in top_fields
            })

    contact_sheet = (
        OUT
        / "top_prone_by_p_standing_contact_sheet.jpg"
    )

    make_contact_sheet(
        top_internal,
        contact_sheet
    )

    # ------------------------------------------------------
    # JSON summary
    # ------------------------------------------------------

    prone_p_standing = np.asarray([
        r["p_standing"]
        for r in prone
    ])

    summary = {
        "step":
            "STEP244A",

        "purpose":
            (
                "Development-only diagnostic of "
                "PRONE->STANDING geometry confusion"
            ),

        "fresh_test2_used":
            False,

        "dataset":
            str(DATASET),

        "development_records":
            len(records),

        "in_scope_prone_records":
            len(prone),

        "excluded_session":
            EXCLUDED_SESSION,

        "prone_p_standing": {
            "mean":
                float(
                    np.mean(
                        prone_p_standing
                    )
                ),

            "median":
                float(
                    np.median(
                        prone_p_standing
                    )
                ),

            "max":
                float(
                    np.max(
                        prone_p_standing
                    )
                ),

            "fraction_ge_0_5":
                float(
                    np.mean(
                        prone_p_standing
                        >= 0.5
                    )
                ),
        },

        "correlation_with_p_standing":
            correlations,

        "session_summary":
            session_rows,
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

    # ------------------------------------------------------
    # Terminal report
    # ------------------------------------------------------

    print()
    print("=" * 100)
    print(
        "IN-SCOPE PRONE -> STANDING DIAGNOSTIC"
    )
    print("=" * 100)

    print(
        "PRONE samples:",
        len(prone)
    )

    print(
        "mean p_standing:",
        f"{np.mean(prone_p_standing):.4f}"
    )

    print(
        "median p_standing:",
        f"{np.median(prone_p_standing):.4f}"
    )

    print(
        "max p_standing:",
        f"{np.max(prone_p_standing):.4f}"
    )

    print(
        "p_standing >= 0.5:",
        f"{np.mean(prone_p_standing >= 0.5):.4f}"
    )

    print()
    print(
        "CORRELATION WITH p_standing"
    )

    for name, value in sorted(
        correlations.items(),
        key=lambda x:
            abs(x[1])
            if x[1] is not None
            else -1,
        reverse=True
    ):
        if value is None:
            text = "NA"
        else:
            text = f"{value:+.4f}"

        print(
            f"{name:30s} {text}"
        )

    print()
    print(
        "SESSION SUMMARY"
    )

    for row in session_rows:
        print(
            f"{row['session']:24s} "
            f"true={row['true_label']:5s} "
            f"n={row['n']:3d} "
            f"pSTD={row['mean_p_standing']:.3f} "
            f"STDarg={row['standing_argmax_rate']:.3f} "
            f"pBIN={row['mean_calibrated_p_prone']:.3f} "
            f"acc={row['binary_accuracy']:.3f} "
            f"inV2={row['included_dev_v2']}"
        )

    print()
    print(
        "TOP TRUE-PRONE FRAMES BY p_standing"
    )

    for rank, row in enumerate(
        top_internal[:12],
        start=1
    ):
        print(
            f"{rank:02d}. "
            f"{row['session']:20s} "
            f"pSTD={row['p_standing']:.4f} "
            f"pPRO={row['p_prone']:.4f} "
            f"pBIN={row['calibrated_p_prone']:.4f} "
            f"torso-thigh="
            f"{row['torso_thigh_angle_deg']}"
        )

    print()
    print(
        "CSV     :",
        csv_path
    )

    print(
        "SESSIONS:",
        session_csv
    )

    print(
        "TOP CSV :",
        top_csv
    )

    print(
        "CONTACT :",
        contact_sheet
    )

    print(
        "SUMMARY :",
        summary_path
    )


if __name__ == "__main__":
    main()
