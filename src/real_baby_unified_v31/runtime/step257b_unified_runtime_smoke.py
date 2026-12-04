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


ROOT = Path(
    "/home/pi4/real_baby_unified_v31"
)

ENGINE_PATH = (
    ROOT
    / "runtime"
    / "vision_engine_v31_face_v2.py"
)

A2_LOCK = (
    ROOT
    / "locks"
    / "STEP257A2_UNIFIED_RUNTIME_LOCK.json"
)

EXPECTED_A2_LOCK_SHA = (
    "9294337f7e2213938996fbdf94257bab"
    "5efc4c316decdce9c4b59ce9a137162f"
)

DEFAULT_VIDEO = Path(
    "/home/pi4/posture_candidate_v3/"
    "raw/infact_train_010.mp4"
)

OUT = (
    ROOT
    / "evidence"
    / "step257b"
)

CSV_PATH = (
    OUT
    / "STEP257B_FRAME_LOG.csv"
)

RESULT_PATH = (
    OUT
    / "STEP257B_RESULT.json"
)

LOCK_PATH = (
    ROOT
    / "locks"
    / "STEP257B_CONTROLLED_UNIFIED_SMOKE_LOCK.json"
)

SAMPLE_HZ = 4.0

MIN_SAMPLED_FRAMES = 20


def sha256(path):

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

    if (
        spec is None
        or
        spec.loader is None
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


def serializable_meta(
    obj,
):

    if obj is None:
        return None

    if isinstance(
        obj,
        (
            str,
            int,
            float,
            bool,
        )
    ):

        return obj

    return str(
        obj
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        default=str(
            DEFAULT_VIDEO
        )
    )

    parser.add_argument(
        "--max-seconds",
        type=float,
        default=15.0
    )

    args = parser.parse_args()

    print("=" * 120)

    print(
        "STEP257B - CONTROLLED UNIFIED "
        "POSTURE V3.1 + FACE V2 RUNTIME SMOKE"
    )

    print("=" * 120)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------------------
    # Prevent overwrite
    # -----------------------------------------------------------------

    if (
        RESULT_PATH.exists()
        or
        LOCK_PATH.exists()
    ):

        raise RuntimeError(
            "STEP257B evidence already exists. "
            "No overwrite permitted."
        )

    # -----------------------------------------------------------------
    # Verify STEP257A-2
    # -----------------------------------------------------------------

    if not A2_LOCK.exists():

        raise FileNotFoundError(
            A2_LOCK
        )

    a2_sha = sha256(
        A2_LOCK
    )

    if (
        a2_sha
        !=
        EXPECTED_A2_LOCK_SHA
    ):

        raise RuntimeError(
            "\nSTEP257A-2 LOCK SHA mismatch.\n"
            f"Expected: "
            f"{EXPECTED_A2_LOCK_SHA}\n"
            f"Actual  : "
            f"{a2_sha}"
        )

    a2 = json.loads(
        A2_LOCK.read_text(
            encoding="utf-8"
        )
    )

    if (
        a2[
            "status"
        ]
        !=
        "REAL_INFANT_V31_FACE_V2_UNIFIED_RUNTIME_READY"
    ):

        raise RuntimeError(
            "STEP257A-2 status invalid."
        )

    # Hard safety check.
    policy = a2[
        "alert_policy"
    ]

    if (
        policy[
            "PRONE"
        ]
        is not False
        or
        policy[
            "FACE_COVERED"
        ]
        is not False
        or
        policy[
            "MULTI_RISK"
        ]
        is not False
        or
        policy[
            "telegram_allowed"
        ]
        is not False
    ):

        raise RuntimeError(
            "Alert policy is not hard-OFF."
        )

    if not ENGINE_PATH.exists():

        raise FileNotFoundError(
            ENGINE_PATH
        )

    runtime_sha = sha256(
        ENGINE_PATH
    )

    if (
        runtime_sha
        !=
        a2[
            "runtime"
        ][
            "sha256"
        ]
    ):

        raise RuntimeError(
            "Unified runtime changed "
            "after STEP257A-2 lock."
        )

    # -----------------------------------------------------------------
    # Input
    # -----------------------------------------------------------------

    video = Path(
        args.video
    ).resolve()

    if not video.exists():

        raise FileNotFoundError(
            video
        )

    video_text = str(
        video
    ).lower()

    forbidden_tokens = [
        "fresh_test",
        "test2",
        "test3",
        "test4",
        "infact_rest",
    ]

    if any(
        token in video_text
        for token in forbidden_tokens
    ):

        raise RuntimeError(
            "\nSTEP257B accepts DEVELOPMENT "
            "source only.\n"
            f"Rejected: {video}"
        )

    # -----------------------------------------------------------------
    # Runtime
    # -----------------------------------------------------------------

    engine_module = load_module(
        "unified_v31_face_v2",
        ENGINE_PATH
    )

    engine = (
        engine_module
        .UnifiedRealInfantVisionV31()
    )

    cap = cv2.VideoCapture(
        str(
            video
        )
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open video: {video}"
        )

    fps = float(
        cap.get(
            cv2.CAP_PROP_FPS
        )
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    if fps <= 0:

        raise RuntimeError(
            f"Invalid FPS: {fps}"
        )

    duration = (
        total_frames
        /
        fps
        if total_frames > 0
        else None
    )

    sample_interval_frames = max(
        1,
        int(
            round(
                fps
                /
                SAMPLE_HZ
            )
        )
    )

    max_source_frames = int(
        round(
            args.max_seconds
            *
            fps
        )
    )

    print(
        "VIDEO:",
        video
    )

    print(
        "VIDEO SHA256:",
        sha256(
            video
        )
    )

    print(
        "FPS:",
        fps
    )

    print(
        "TOTAL SOURCE FRAMES:",
        total_frames
    )

    print(
        "DURATION SEC:",
        duration
    )

    print(
        "SMOKE WINDOW SEC:",
        args.max_seconds
    )

    print(
        "SAMPLE HZ:",
        SAMPLE_HZ
    )

    print(
        "SOURCE FRAME STRIDE:",
        sample_interval_frames
    )

    print()

    rows = []

    source_index = 0
    sampled_index = 0

    runtime_errors = []

    start_wall = time.monotonic()

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            if (
                source_index
                >=
                max_source_frames
            ):

                break

            if (
                source_index
                %
                sample_interval_frames
                !=
                0
            ):

                source_index += 1
                continue

            t0 = time.monotonic()

            try:

                # force_posture=True:
                # source video itself has already been sampled
                # at the frozen 4 Hz cadence.
                result = engine.infer(
                    frame,
                    force_posture=True
                )

            except Exception as exc:

                runtime_errors.append({
                    "source_frame":
                        source_index,

                    "sample_index":
                        sampled_index,

                    "error":
                        repr(
                            exc
                        ),
                })

                print(
                    "\nRUNTIME ERROR:"
                )

                print(
                    repr(
                        exc
                    )
                )

                break

            elapsed_ms = (
                time.monotonic()
                -
                t0
            ) * 1000.0

            posture = (
                result[
                    "posture"
                ]
            )

            face = (
                result[
                    "face"
                ]
            )

            alerts = (
                result[
                    "alerts"
                ]
            )

            row = {
                "sample_index":
                    sampled_index,

                "source_frame":
                    source_index,

                "source_time_sec":
                    source_index
                    /
                    fps,

                "unified_state":
                    result[
                        "unified_state"
                    ],

                "posture_state":
                    posture.get(
                        "state"
                    ),

                "p_prone":
                    posture.get(
                        "p_prone"
                    ),

                "posture_valid_features":
                    posture.get(
                        "valid_features"
                    ),

                "posture_updated":
                    posture.get(
                        "updated"
                    ),

                "posture_localizer_meta":
                    json.dumps(
                        posture.get(
                            "localizer_meta",
                            {}
                        ),
                        ensure_ascii=False,
                        default=str
                    ),

                "face_baby_present":
                    face.get(
                        "baby_present"
                    ),

                "face_baby_confidence":
                    face.get(
                        "baby_confidence"
                    ),

                "face_raw_label":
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

                "head_roi_available":
                    (
                        face.get(
                            "head_roi"
                        )
                        is not None
                    ),

                "alert_prone":
                    alerts[
                        "PRONE"
                    ],

                "alert_face":
                    alerts[
                        "FACE_COVERED"
                    ],

                "alert_multi":
                    alerts[
                        "MULTI_RISK"
                    ],

                "telegram_allowed":
                    result[
                        "telegram_allowed"
                    ],

                "processing_ms":
                    elapsed_ms,
            }

            rows.append(
                row
            )

            print(
                f"[{sampled_index:03d}] "
                f"t={row['source_time_sec']:6.2f}s "
                f"posture="
                f"{str(row['posture_state']):8s} "
                f"pP="
                f"{str(row['p_prone'])[:7]:7s} "
                f"face="
                f"{str(row['face_raw_label']):7s} "
                f"pC="
                f"{str(row['p_covered'])[:7]:7s} "
                f"unified="
                f"{row['unified_state']:12s} "
                f"{elapsed_ms:7.1f}ms"
            )

            sampled_index += 1

            source_index += 1

    finally:

        cap.release()

    wall_sec = (
        time.monotonic()
        -
        start_wall
    )

    if not rows:

        raise RuntimeError(
            "No sampled frames were processed."
        )

    # -----------------------------------------------------------------
    # Save frame log
    # -----------------------------------------------------------------

    with CSV_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[
                    0
                ].keys()
            )
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    # -----------------------------------------------------------------
    # Summaries
    # -----------------------------------------------------------------

    posture_decisions = [
        row
        for row in rows
        if row[
            "posture_state"
        ]
        in {
            "SAFE",
            "PRONE",
        }
    ]

    face_evaluated = [
        row
        for row in rows
        if row[
            "p_covered"
        ]
        is not None
    ]

    head_roi_frames = sum(
        bool(
            row[
                "head_roi_available"
            ]
        )
        for row in rows
    )

    alert_leaks = sum(
        bool(
            row[
                "alert_prone"
            ]
        )
        or
        bool(
            row[
                "alert_face"
            ]
        )
        or
        bool(
            row[
                "alert_multi"
            ]
        )
        for row in rows
    )

    telegram_leaks = sum(
        bool(
            row[
                "telegram_allowed"
            ]
        )
        for row in rows
    )

    posture_counts = {}

    face_counts = {}

    unified_counts = {}

    for row in rows:

        posture_counts[
            row[
                "posture_state"
            ]
        ] = (
            posture_counts.get(
                row[
                    "posture_state"
                ],
                0
            )
            +
            1
        )

        face_counts[
            row[
                "face_raw_label"
            ]
        ] = (
            face_counts.get(
                row[
                    "face_raw_label"
                ],
                0
            )
            +
            1
        )

        unified_counts[
            row[
                "unified_state"
            ]
        ] = (
            unified_counts.get(
                row[
                    "unified_state"
                ],
                0
            )
            +
            1
        )

    mean_ms = sum(
        float(
            row[
                "processing_ms"
            ]
        )
        for row in rows
    ) / len(
        rows
    )

    checks = {
        "minimum_sampled_frames":
            (
                len(
                    rows
                )
                >=
                MIN_SAMPLED_FRAMES
            ),

        "runtime_no_exception":
            (
                len(
                    runtime_errors
                )
                ==
                0
            ),

        "posture_branch_produced_decision":
            (
                len(
                    posture_decisions
                )
                >
                0
            ),

        "face_branch_evaluated":
            (
                len(
                    face_evaluated
                )
                >
                0
            ),

        "dynamic_head_roi_observed":
            (
                head_roi_frames
                >
                0
            ),

        "no_alert_leak":
            (
                alert_leaks
                ==
                0
            ),

        "telegram_hard_off":
            (
                telegram_leaks
                ==
                0
            ),

        "source_is_development":
            True,

        "fresh_test_used":
            False,

        "accuracy_gate_used":
            False,
    }

    passed = all(
        checks.values()
    )

    status = (
        "STEP257B_UNIFIED_RUNTIME_SMOKE_PASS"
        if passed
        else
        "STEP257B_UNIFIED_RUNTIME_SMOKE_REVIEW"
    )

    result = {
        "step":
            "STEP257B",

        "status":
            status,

        "purpose":
            (
                "Functional integration smoke only. "
                "No accuracy/generalization claim."
            ),

        "source": {
            "path":
                str(
                    video
                ),

            "sha256":
                sha256(
                    video
                ),

            "role":
                "DEVELOPMENT_ONLY",

            "fresh":
                False,

            "fps":
                fps,

            "sample_hz":
                SAMPLE_HZ,

            "max_seconds":
                args.max_seconds,
        },

        "runtime": {
            "path":
                str(
                    ENGINE_PATH
                ),

            "sha256":
                runtime_sha,

            "step257a2_lock_sha256":
                a2_sha,
        },

        "summary": {
            "sampled_frames":
                len(
                    rows
                ),

            "posture_decision_frames":
                len(
                    posture_decisions
                ),

            "face_evaluated_frames":
                len(
                    face_evaluated
                ),

            "dynamic_head_roi_frames":
                head_roi_frames,

            "posture_counts":
                posture_counts,

            "face_counts":
                face_counts,

            "unified_counts":
                unified_counts,

            "alert_leaks":
                alert_leaks,

            "telegram_leaks":
                telegram_leaks,

            "mean_processing_ms":
                mean_ms,

            "wall_seconds":
                wall_sec,
        },

        "runtime_errors":
            runtime_errors,

        "checks":
            checks,

        "alert_policy": {
            "PRONE":
                False,

            "FACE_COVERED":
                False,

            "MULTI_RISK":
                False,

            "telegram_allowed":
                False,
        },

        "methodology": {
            "training_performed":
                False,

            "model_mutated":
                False,

            "threshold_tuned":
                False,

            "fresh_test_used":
                False,

            "accuracy_measured":
                False,

            "real_infant_generalization_claim":
                False,
        },

        "next_action":
            (
                "STEP257C_INTEGRATE_INTO_MAIN_RUNTIME"
                if passed
                else
                "REVIEW_STEP257B_FUNCTIONAL_BLOCKER"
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

    result_sha = sha256(
        RESULT_PATH
    )

    lock = {
        "step":
            "STEP257B",

        "status":
            "STEP257B_EVIDENCE_LOCKED",

        "decision":
            status,

        "result":
            str(
                RESULT_PATH
            ),

        "result_sha256":
            result_sha,

        "frame_log":
            str(
                CSV_PATH
            ),

        "frame_log_sha256":
            sha256(
                CSV_PATH
            ),

        "step257a2_lock_sha256":
            a2_sha,

        "training_performed":
            False,

        "model_mutated":
            False,

        "fresh_test_used":
            False,

        "alert_sent":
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
        "STEP257B RESULT"
    )

    print("=" * 120)

    print(
        "STATUS:",
        status
    )

    print()

    print(
        "Sampled frames        :",
        len(
            rows
        )
    )

    print(
        "Posture decision frames:",
        len(
            posture_decisions
        )
    )

    print(
        "Face evaluated frames :",
        len(
            face_evaluated
        )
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
        "Face counts   :",
        face_counts
    )

    print(
        "Unified counts:",
        unified_counts
    )

    print()

    print(
        "Mean processing ms:",
        f"{mean_ms:.2f}"
    )

    print(
        "Alert leaks       :",
        alert_leaks
    )

    print(
        "Telegram leaks    :",
        telegram_leaks
    )

    print()

    print(
        "CHECKS:",
        checks
    )

    print()

    print(
        "Training performed : FALSE"
    )

    print(
        "Model mutated      : FALSE"
    )

    print(
        "Fresh test used    : FALSE"
    )

    print(
        "Accuracy measured  : FALSE"
    )

    print(
        "Alert sent         : FALSE"
    )

    print()

    print(
        "RESULT SHA256:",
        result_sha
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
