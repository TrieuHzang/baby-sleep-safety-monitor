#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import time

import cv2
import numpy as np


ROOT = Path(
    "/home/pi4/real_baby_unified_v31"
)

RUNTIME_PATH = (
    ROOT
    / "runtime"
    / "pi_live_runtime_v31_face_v2.py"
)

STEP257C_LOCK = (
    ROOT
    / "locks"
    / "STEP257C_MAIN_RUNTIME_LOCK.json"
)

EXPECTED_STEP257C_SHA = (
    "47fff420c0165c712db02e5320a31d35d"
    "50f8cdd877b506bdf482770ce93a17d"
)

OUT = (
    ROOT
    / "evidence"
    / "step257d2"
)

CSV_PATH = (
    OUT
    / "live_camera_log.csv"
)

RESULT_PATH = (
    OUT
    / "STEP257D2_RESULT.json"
)

LOCK_PATH = (
    ROOT
    / "locks"
    / "STEP257D2_LIVE_CAMERA_LOCK.json"
)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            b = f.read(
                1024 * 1024
            )

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def load_module(
    name,
    path,
):

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path
        )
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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds",
        type=float,
        default=20.0
    )

    args = parser.parse_args()

    print("=" * 120)

    print(
        "STEP257D2 - LIVE CAMERA "
        "POSTURE V3.1 + FACE V2"
    )

    print("=" * 120)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    if RESULT_PATH.exists():

        raise RuntimeError(
            "STEP257D2 result already exists."
        )

    if sha256(
        STEP257C_LOCK
    ) != EXPECTED_STEP257C_SHA:

        raise RuntimeError(
            "STEP257C lock SHA mismatch."
        )

    # -----------------------------------------------------------------
    # Load integrated runtime
    # -----------------------------------------------------------------

    runtime_module = load_module(
        "main_runtime_v31",
        RUNTIME_PATH
    )

    runtime = (
        runtime_module
        .LiveRuntime()
    )

    # -----------------------------------------------------------------
    # Camera
    # -----------------------------------------------------------------

    system_packages = (
        "/usr/lib/python3/dist-packages"
    )

    if system_packages not in sys.path:

        sys.path.append(
            system_packages
        )

    from picamera2 import Picamera2

    camera = Picamera2()

    camera.configure(
        camera.create_video_configuration(
            main={
                "size":
                    (
                        1280,
                        960
                    ),

                "format":
                    "RGB888",
            },

            buffer_count=3,

            queue=False,
        )
    )

    camera.start()

    print(
        "Camera warm-up 3s..."
    )

    time.sleep(
        3.0
    )

    print()
    print(
        "LIVE TEST START"
    )
    print(
        "Trong 20 giây có thể:"
    )
    print(
        "- đổi SAFE / PRONE"
    )
    print(
        "- để mặt CLEAR / che mặt"
    )
    print(
        "- alerts vẫn OFF"
    )
    print()

    rows = []

    t_start = time.monotonic()

    frame_index = 0

    try:

        while (
            time.monotonic()
            -
            t_start
            <
            args.seconds
        ):

            request = (
                camera.capture_request(
                    flush=True
                )
            )

            try:

                frame = (
                    request.make_array(
                        "main"
                    )
                )

            finally:

                request.release()

            # Frozen live-camera orientation.
            frame = cv2.rotate(
                frame,
                cv2.ROTATE_90_CLOCKWISE
            )

            t0 = time.monotonic()

            result = runtime.process(
                frame
            )

            elapsed = (
                time.monotonic()
                -
                t0
            ) * 1000.0

            vision = (
                result[
                    "vision"
                ]
            )

            posture = (
                vision[
                    "posture"
                ]
            )

            face = (
                vision[
                    "face"
                ]
            )

            cadence = (
                result[
                    "cadence"
                ]
            )

            row = {
                "frame":
                    frame_index,

                "time_sec":
                    time.monotonic()
                    -
                    t_start,

                "posture_original":
                    result[
                        "posture_original_state"
                    ],

                "posture_live":
                    result[
                        "posture_live_state"
                    ],

                "p_prone":
                    posture.get(
                        "p_prone"
                    ),

                "posture_valid_features":
                    posture.get(
                        "valid_features"
                    ),

                "face_raw":
                    face.get(
                        "raw_label"
                    ),

                "p_covered":
                    face.get(
                        "p_covered"
                    ),

                "face_confirmed":
                    face.get(
                        "confirmed"
                    ),

                "head_roi":
                    (
                        face.get(
                            "head_roi"
                        )
                        is not None
                    ),

                "unified":
                    result[
                        "unified_live_state"
                    ],

                "cadence_ready":
                    cadence.get(
                        "ready"
                    ),

                "cadence_ok":
                    cadence.get(
                        "satisfied"
                    ),

                "effective_hz":
                    cadence.get(
                        "effective_hz"
                    ),

                "processing_ms":
                    elapsed,

                "alert_prone":
                    result[
                        "alerts"
                    ][
                        "PRONE"
                    ],

                "alert_face":
                    result[
                        "alerts"
                    ][
                        "FACE_COVERED"
                    ],

                "alert_multi":
                    result[
                        "alerts"
                    ][
                        "MULTI_RISK"
                    ],

                "telegram_allowed":
                    result[
                        "telegram_allowed"
                    ],
            }

            rows.append(
                row
            )

            pp = row[
                "p_prone"
            ]

            pc = row[
                "p_covered"
            ]

            pp_text = (
                "-"
                if pp is None
                else
                f"{pp:.3f}"
            )

            pc_text = (
                "-"
                if pc is None
                else
                f"{pc:.3f}"
            )

            hz = row[
                "effective_hz"
            ]

            hz_text = (
                "-"
                if hz is None
                else
                f"{hz:.2f}"
            )

            print(
                f"[{frame_index:03d}] "
                f"P={row['posture_original']:8s} "
                f"live={row['posture_live']:20s} "
                f"pP={pp_text:5s} | "
                f"FACE={str(row['face_raw']):7s} "
                f"pC={pc_text:5s} "
                f"confirm={row['face_confirmed']} | "
                f"STATE={row['unified']:20s} "
                f"Hz={hz_text:5s} "
                f"{elapsed:7.1f}ms"
            )

            frame_index += 1

    finally:

        camera.stop()

    # -----------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------

    with CSV_PATH.open(
        "w",
        encoding="utf-8-sig",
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

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------

    posture_decisions = sum(
        r[
            "posture_original"
        ]
        in {
            "SAFE",
            "PRONE"
        }
        for r in rows
    )

    face_evaluated = sum(
        r[
            "p_covered"
        ]
        is not None
        for r in rows
    )

    head_roi_frames = sum(
        bool(
            r[
                "head_roi"
            ]
        )
        for r in rows
    )

    cadence_values = [
        r[
            "effective_hz"
        ]
        for r in rows
        if r[
            "effective_hz"
        ]
        is not None
    ]

    mean_hz = (
        float(
            np.mean(
                cadence_values
            )
        )
        if cadence_values
        else None
    )

    processing = [
        float(
            r[
                "processing_ms"
            ]
        )
        for r in rows
    ]

    alert_leaks = sum(
        bool(
            r[
                "alert_prone"
            ]
        )
        or
        bool(
            r[
                "alert_face"
            ]
        )
        or
        bool(
            r[
                "alert_multi"
            ]
        )
        or
        bool(
            r[
                "telegram_allowed"
            ]
        )
        for r in rows
    )

    posture_counts = {}

    face_counts = {}

    unified_counts = {}

    for r in rows:

        posture_counts[
            r[
                "posture_original"
            ]
        ] = (
            posture_counts.get(
                r[
                    "posture_original"
                ],
                0
            )
            +
            1
        )

        face_counts[
            r[
                "face_raw"
            ]
        ] = (
            face_counts.get(
                r[
                    "face_raw"
                ],
                0
            )
            +
            1
        )

        unified_counts[
            r[
                "unified"
            ]
        ] = (
            unified_counts.get(
                r[
                    "unified"
                ],
                0
            )
            +
            1
        )

    checks = {
        "camera_processed_frames":
            len(
                rows
            )
            >
            0,

        "posture_branch_live":
            posture_decisions
            >
            0,

        "face_branch_live":
            face_evaluated
            >
            0,

        "dynamic_head_roi_live":
            head_roi_frames
            >
            0,

        "alerts_off":
            alert_leaks
            ==
            0,
    }

    functional_pass = all(
        checks.values()
    )

    cadence_met = (
        mean_hz
        is not None
        and
        mean_hz
        >=
        3.5
    )

    result = {
        "step":
            "STEP257D2",

        "status":
            (
                "LIVE_POSTURE_FACE_FUNCTIONAL_PASS"
                if functional_pass
                else
                "LIVE_POSTURE_FACE_REVIEW"
            ),

        "scope":
            "LIVE_CAMERA_FUNCTIONAL_SMOKE",

        "frames":
            len(
                rows
            ),

        "posture_decision_frames":
            posture_decisions,

        "face_evaluated_frames":
            face_evaluated,

        "dynamic_head_roi_frames":
            head_roi_frames,

        "posture_counts":
            posture_counts,

        "face_counts":
            face_counts,

        "unified_counts":
            unified_counts,

        "mean_processing_ms":
            float(
                np.mean(
                    processing
                )
            ),

        "mean_effective_posture_hz":
            mean_hz,

        "frozen_4hz_contract_met":
            cadence_met,

        "checks":
            checks,

        "alerts_enabled":
            False,

        "telegram_enabled":
            False,

        "training_performed":
            False,

        "model_mutated":
            False,

        "threshold_tuned":
            False,

        "accuracy_measured":
            False,

        "next_action":
            (
                "USE_LIVE_RUNTIME_FOR_FUNCTIONAL_DEMO"
                if functional_pass
                else
                "REVIEW_LIVE_FUNCTIONAL_BLOCKER"
            ),
    }

    RESULT_PATH.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    lock = {
        "step":
            "STEP257D2",

        "status":
            "STEP257D2_LIVE_CAMERA_EVIDENCE_LOCKED",

        "result_sha256":
            sha256(
                RESULT_PATH
            ),

        "csv_sha256":
            sha256(
                CSV_PATH
            ),

        "model_mutated":
            False,

        "alerts_sent":
            False,
    }

    LOCK_PATH.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 120)

    print(
        "STEP257D2 RESULT"
    )

    print("=" * 120)

    print(
        "STATUS:",
        result[
            "status"
        ]
    )

    print(
        "Frames:",
        len(
            rows
        )
    )

    print(
        "Posture decision frames:",
        posture_decisions
    )

    print(
        "Face evaluated frames:",
        face_evaluated
    )

    print(
        "Dynamic head ROI frames:",
        head_roi_frames
    )

    print()

    print(
        "Posture counts:",
        posture_counts
    )

    print(
        "Face counts:",
        face_counts
    )

    print(
        "Unified counts:",
        unified_counts
    )

    print()

    print(
        "Mean processing ms:",
        f"{result['mean_processing_ms']:.2f}"
    )

    print(
        "Mean effective posture Hz:",
        (
            "N/A"
            if mean_hz is None
            else
            f"{mean_hz:.3f}"
        )
    )

    print(
        "Frozen 4 Hz contract met:",
        cadence_met
    )

    print()

    print(
        "CHECKS:",
        checks
    )

    print(
        "Alerts sent: FALSE"
    )

    print(
        "Accuracy measured: FALSE"
    )

    print()

    print(
        "RESULT SHA256:",
        sha256(
            RESULT_PATH
        )
    )

    print(
        "LOCK SHA256:",
        sha256(
            LOCK_PATH
        )
    )

    print(
        "NEXT ACTION:",
        result[
            "next_action"
        ]
    )


if __name__ == "__main__":
    main()
