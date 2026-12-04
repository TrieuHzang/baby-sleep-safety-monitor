#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
import time

import cv2
import joblib
import numpy as np


# =============================================================================
# PATHS
# =============================================================================

V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

CANDIDATE = (
    V3
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v3_1.joblib"
)

REGRESSION_LOCK = (
    V3
    / "evidence"
    / "step252b_historical_regression_lock"
    / "CANDIDATE_V3_1_HISTORICAL_REGRESSION_LOCK.json"
)

STEP250B_RUNTIME = (
    V3
    / "runtime"
    / "step250b_evaluate_full_pipeline.py"
)

OUT_ROOT = (
    V3
    / "evidence"
    / "step253a_controlled_camera"
)


EXPECTED_CANDIDATE_SHA = (
    "91d1f1907c7636405dad04f12b1e8356"
    "629441a21ffabb46c9629ddec4aae828"
)

EXPECTED_REGRESSION_LOCK_SHA = (
    "f2dd496f165bad4d8ce82f3443809e39"
    "333dae5a9172762dffc1c50d7199cde0"
)


SEQUENCE_LENGTH = 5
POSTURE_THRESHOLD = 0.5

WIDTH = 1280
HEIGHT = 960

DEFAULT_SAMPLE_HZ = 4.0
DEFAULT_SECONDS = 6.0


def sha256(path: Path):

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


def require(path: Path):

    if not path.exists():

        raise FileNotFoundError(
            path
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


def countdown(seconds):

    for value in range(
        seconds,
        0,
        -1
    ):

        print(
            f"Capture starts in {value}...",
            flush=True
        )

        time.sleep(1)


def capture_frames(
    seconds,
    sample_hz,
):

    system_packages = (
        "/usr/lib/python3/dist-packages"
    )

    if (
        system_packages
        not in sys.path
    ):

        sys.path.append(
            system_packages
        )

    from picamera2 import Picamera2

    tuning_dir = (
        "/usr/share/libcamera/ipa/rpi/vc4"
    )

    tuning_path = (
        Path(tuning_dir)
        /
        "imx219_noir.json"
    )

    if tuning_path.exists():

        tuning = (
            Picamera2
            .load_tuning_file(
                "imx219_noir.json",
                dir=tuning_dir,
            )
        )

        camera = Picamera2(
            tuning=tuning
        )

        tuning_name = (
            "imx219_noir.json"
        )

    else:

        camera = Picamera2()

        tuning_name = (
            "system_default"
        )

    camera.configure(
        camera.create_video_configuration(
            main={
                "size": (
                    WIDTH,
                    HEIGHT
                ),
                "format":
                    "RGB888",
            },
            buffer_count=3,
            queue=False,
        )
    )

    camera.start()

    # AE/AWB settle.
    time.sleep(3.0)

    interval = (
        1.0
        /
        sample_hz
    )

    target_count = (
        int(
            round(
                seconds
                *
                sample_hz
            )
        )
        +
        1
    )

    frames = []
    timestamps = []

    start = time.monotonic()

    try:

        for i in range(
            target_count
        ):

            target = (
                start
                +
                i
                *
                interval
            )

            delay = (
                target
                -
                time.monotonic()
            )

            if delay > 0:
                time.sleep(delay)

            request = (
                camera.capture_request(
                    flush=True
                )
            )

            try:

                rgb = (
                    request
                    .make_array(
                        "main"
                    )
                )

            finally:

                request.release()

            # Step250B operates on OpenCV-style BGR frames.
            frame = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )

            # Match current unified camera orientation.
            frame = cv2.rotate(
                frame,
                cv2.ROTATE_90_CLOCKWISE
            )

            frames.append(
                frame
            )

            timestamps.append(
                time.monotonic()
                -
                start
            )

            print(
                f"\rCaptured "
                f"{i + 1}/{target_count}",
                end="",
                flush=True
            )

    finally:

        camera.stop()

    print()

    return (
        frames,
        timestamps,
        tuning_name,
    )


def save_visual_samples(
    trial_dir,
    frames
):

    if not frames:
        return []

    indices = sorted(
        set(
            [
                0,
                len(frames) // 2,
                len(frames) - 1,
            ]
        )
    )

    outputs = []

    for index in indices:

        path = (
            trial_dir
            /
            f"camera_frame_{index:03d}.jpg"
        )

        cv2.imwrite(
            str(path),
            frames[index],
            [
                cv2.IMWRITE_JPEG_QUALITY,
                95
            ]
        )

        outputs.append(
            str(path)
        )

    return outputs


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--expected",
        required=True,
        choices=[
            "SAFE",
            "PRONE",
            "EMPTY",
        ],
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=DEFAULT_SECONDS,
    )

    parser.add_argument(
        "--sample-hz",
        type=float,
        default=DEFAULT_SAMPLE_HZ,
    )

    parser.add_argument(
        "--countdown",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    expected = args.expected

    trial_name = (
        f"{expected.lower()}_trial"
    )

    trial_dir = (
        OUT_ROOT
        /
        trial_name
    )

    trial_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 118)

    print(
        "STEP253A - CONTROLLED PI CAMERA POSTURE VALIDATION"
    )

    print("=" * 118)

    print(
        "Expected condition:",
        expected
    )

    print(
        "Capture seconds:",
        args.seconds
    )

    print(
        "Sampling Hz:",
        args.sample_hz
    )

    print()

    print(
        "Independent validation claim: FALSE"
    )

    print(
        "Controlled camera validation: TRUE"
    )

    print(
        "Candidate mutation: FALSE"
    )

    print(
        "Telegram PRONE alert enabled: FALSE"
    )

    print()

    # =========================================================================
    # PREFLIGHT
    # =========================================================================

    for path in [
        CANDIDATE,
        REGRESSION_LOCK,
        STEP250B_RUNTIME,
    ]:

        require(path)

    candidate_sha = sha256(
        CANDIDATE
    )

    regression_sha = sha256(
        REGRESSION_LOCK
    )

    if (
        candidate_sha
        !=
        EXPECTED_CANDIDATE_SHA
    ):

        raise RuntimeError(
            "\nCandidate SHA mismatch.\n"
            f"Expected: "
            f"{EXPECTED_CANDIDATE_SHA}\n"
            f"Actual  : "
            f"{candidate_sha}"
        )

    if (
        regression_sha
        !=
        EXPECTED_REGRESSION_LOCK_SHA
    ):

        raise RuntimeError(
            "\nRegression lock SHA mismatch.\n"
            f"Expected: "
            f"{EXPECTED_REGRESSION_LOCK_SHA}\n"
            f"Actual  : "
            f"{regression_sha}"
        )

    artifact = joblib.load(
        CANDIDATE
    )

    if (
        artifact.get(
            "status"
        )
        !=
        "FROZEN_FOR_FRESH_TEST4"
    ):

        raise RuntimeError(
            "Frozen Candidate V3.1 artifact status mismatch."
        )

    model = artifact[
        "model"
    ]

    threshold = float(
        artifact[
            "threshold"
        ]
    )

    if (
        abs(
            threshold
            -
            POSTURE_THRESHOLD
        )
        >
        1e-12
    ):

        raise RuntimeError(
            "Frozen posture threshold mismatch."
        )

    print(
        "Candidate preflight: PASS"
    )

    print(
        "Candidate SHA256:",
        candidate_sha
    )

    print(
        "Regression lock preflight: PASS"
    )

    # =========================================================================
    # LOAD EXACT V3 LOCALIZER C
    # =========================================================================

    runtime = load_module(
        "step250b_camera_runtime",
        STEP250B_RUNTIME
    )

    print()
    print(
        "Loading Baby V4..."
    )

    detector = runtime.YOLO(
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
            "rtmpose_camera_runtime",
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

    # =========================================================================
    # CAMERA CAPTURE FIRST
    #
    # Frames are captured at 4 Hz before inference so slow Pi inference does
    # not change temporal spacing.
    # =========================================================================

    print()
    print(
        "Place the demo target now."
    )

    if expected == "SAFE":

        print(
            "Required scene: target lying in the intended SAFE position."
        )

    elif expected == "PRONE":

        print(
            "Required scene: target in clear face-down/prone position."
        )

    else:

        print(
            "Required scene: EMPTY sleeping area; no person/doll in frame."
        )

    print()

    countdown(
        args.countdown
    )

    (
        frames,
        capture_times,
        tuning_name,
    ) = capture_frames(
        args.seconds,
        args.sample_hz,
    )

    visual_paths = (
        save_visual_samples(
            trial_dir,
            frames
        )
    )

    print(
        "Camera capture complete."
    )

    print(
        "Frames:",
        len(frames)
    )

    print(
        "NoIR tuning:",
        tuning_name
    )

    # =========================================================================
    # INFERENCE
    # =========================================================================

    print()
    print(
        "Running frozen Candidate V3.1..."
    )

    features = []
    frame_rows = []

    source_counts = {
        "LOWBOX": 0,
        "FULLFRAME": 0,
        "NONE": 0,
    }

    for i, frame in enumerate(
        frames
    ):

        result = (
            runtime.extract_feature_c(
                detector,
                pose_module,
                pose_session,
                frame,
            )
        )

        feature = result[
            "feature"
        ]

        source = result[
            "source"
        ]

        source_counts[
            source
        ] = (
            source_counts.get(
                source,
                0
            )
            +
            1
        )

        features.append(
            feature
        )

        frame_rows.append({
            "frame_index":
                i,

            "capture_time_sec":
                float(
                    capture_times[i]
                ),

            "valid":
                feature is not None,

            "source":
                source,

            "baby_conf":
                float(
                    result[
                        "baby_conf"
                    ]
                ),

            "core_min":
                float(
                    result[
                        "core_min"
                    ]
                ),

            "reason":
                result[
                    "reason"
                ],
        })

        print(
            f"[{i + 1:02d}/{len(frames):02d}] "
            f"source={source:9s} "
            f"baby={result['baby_conf']:.4f} "
            f"core={result['core_min']:.3f} "
            f"valid={feature is not None}"
        )

    # =========================================================================
    # TEMPORAL WINDOWS
    # =========================================================================

    window_rows = []

    total_windows = max(
        0,
        len(features)
        -
        SEQUENCE_LENGTH
        +
        1
    )

    for start in range(
        total_windows
    ):

        selected = features[
            start:
            start + SEQUENCE_LENGTH
        ]

        if not all(
            x is not None
            for x in selected
        ):

            window_rows.append({
                "window_index":
                    start,

                "prediction":
                    "UNKNOWN",

                "p_prone":
                    None,

                "correct":
                    (
                        True
                        if expected == "EMPTY"
                        else False
                    ),
            })

            continue

        vector = np.concatenate(
            selected
        ).astype(
            np.float64
        )

        if vector.shape != (
            120,
        ):

            raise RuntimeError(
                f"Unexpected temporal feature shape: "
                f"{vector.shape}"
            )

        p_prone = float(
            model.predict_proba(
                vector.reshape(
                    1,
                    -1
                )
            )[0, 1]
        )

        prediction = (
            "PRONE"
            if p_prone
            >=
            threshold
            else
            "SAFE"
        )

        if expected == "EMPTY":

            correct = False

        else:

            correct = (
                prediction
                ==
                expected
            )

        window_rows.append({
            "window_index":
                start,

            "prediction":
                prediction,

            "p_prone":
                p_prone,

            "correct":
                correct,
        })

    valid_frames = sum(
        row[
            "valid"
        ]
        for row in frame_rows
    )

    valid_windows = sum(
        row[
            "prediction"
        ]
        !=
        "UNKNOWN"
        for row in window_rows
    )

    unknown_windows = (
        total_windows
        -
        valid_windows
    )

    frame_coverage = (
        valid_frames
        /
        len(
            frame_rows
        )
        if frame_rows
        else 0.0
    )

    window_coverage = (
        valid_windows
        /
        total_windows
        if total_windows
        else 0.0
    )

    if expected in {
        "SAFE",
        "PRONE",
    }:

        correct_windows = sum(
            bool(
                row[
                    "correct"
                ]
            )
            for row in window_rows
        )

        effective_accuracy = (
            correct_windows
            /
            total_windows
            if total_windows
            else 0.0
        )

    else:

        correct_windows = None
        effective_accuracy = None

    valid_probs = [
        float(
            row[
                "p_prone"
            ]
        )
        for row in window_rows
        if row[
            "p_prone"
        ]
        is not None
    ]

    mean_p_prone = (
        float(
            np.mean(
                valid_probs
            )
        )
        if valid_probs
        else None
    )

    safe_windows = sum(
        row[
            "prediction"
        ]
        ==
        "SAFE"
        for row in window_rows
    )

    prone_windows = sum(
        row[
            "prediction"
        ]
        ==
        "PRONE"
        for row in window_rows
    )

    # Controlled-functional interpretation only.
    if expected in {
        "SAFE",
        "PRONE",
    }:

        if (
            window_coverage >= 0.80
            and
            effective_accuracy >= 0.80
        ):

            assessment = (
                "CONTROLLED_TRIAL_PASS"
            )

        else:

            assessment = (
                "CONTROLLED_TRIAL_NEEDS_REVIEW"
            )

    else:

        if valid_windows == 0:

            assessment = (
                "EMPTY_SCENE_CLEAN"
            )

        else:

            assessment = (
                "EMPTY_SCENE_FALSE_PRESENCE_REVIEW"
            )

    result = {
        "step":
            "STEP253A",

        "trial":
            expected,

        "assessment":
            assessment,

        "candidate":
            (
                "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1"
            ),

        "candidate_sha256":
            candidate_sha,

        "regression_lock_sha256":
            regression_sha,

        "camera": {
            "resolution_before_rotation":
                [
                    WIDTH,
                    HEIGHT,
                ],

            "rotation":
                "90_CLOCKWISE",

            "pixel_conversion":
                "RGB888_TO_BGR",

            "tuning":
                tuning_name,

            "sample_hz":
                args.sample_hz,

            "capture_seconds":
                args.seconds,

            "captured_frames":
                len(frames),
        },

        "metrics": {
            "valid_frames":
                valid_frames,

            "frame_coverage":
                frame_coverage,

            "total_windows":
                total_windows,

            "valid_windows":
                valid_windows,

            "unknown_windows":
                unknown_windows,

            "window_coverage":
                window_coverage,

            "safe_windows":
                safe_windows,

            "prone_windows":
                prone_windows,

            "effective_accuracy":
                effective_accuracy,

            "mean_p_prone":
                mean_p_prone,

            "localizer_sources":
                source_counts,
        },

        "frame_results":
            frame_rows,

        "window_results":
            window_rows,

        "visual_samples":
            visual_paths,

        "methodology": {
            "controlled_demo":
                True,

            "independent_validation":
                False,

            "candidate_mutated":
                False,

            "telegram_posture_alert_enabled":
                False,
        },
    }

    result_path = (
        trial_dir
        /
        "STEP253A_RESULT.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    result_sha = sha256(
        result_path
    )

    (
        trial_dir
        /
        "STEP253A_RESULT_SHA256.txt"
    ).write_text(
        f"{result_sha}  {result_path}\n",
        encoding="utf-8"
    )

    # =========================================================================
    # TERMINAL SUMMARY
    # =========================================================================

    print()
    print("=" * 118)

    print(
        f"STEP253A {expected} RESULT"
    )

    print("=" * 118)

    print(
        "Assessment:",
        assessment
    )

    print()

    print(
        f"Valid frames     : "
        f"{valid_frames}/{len(frame_rows)}"
    )

    print(
        f"Frame coverage   : "
        f"{frame_coverage:.4f}"
    )

    print(
        f"Valid windows    : "
        f"{valid_windows}/{total_windows}"
    )

    print(
        f"Window coverage  : "
        f"{window_coverage:.4f}"
    )

    print(
        f"SAFE windows     : "
        f"{safe_windows}"
    )

    print(
        f"PRONE windows    : "
        f"{prone_windows}"
    )

    print(
        f"UNKNOWN windows  : "
        f"{unknown_windows}"
    )

    if effective_accuracy is not None:

        print(
            f"Effective acc    : "
            f"{effective_accuracy:.4f}"
        )

    print(
        "Mean p_prone     :",
        (
            f"{mean_p_prone:.6f}"
            if mean_p_prone is not None
            else "N/A"
        )
    )

    print()

    print(
        "Localizer sources:"
    )

    for key in sorted(
        source_counts
    ):

        print(
            f"  {key:10s}: "
            f"{source_counts[key]}"
        )

    print()

    print(
        "Result:",
        result_path
    )

    print(
        "Result SHA256:",
        result_sha
    )

    print()

    print(
        "Independent validation claim: FALSE"
    )

    print(
        "Candidate mutation: FALSE"
    )

    print(
        "Telegram PRONE alert enabled: FALSE"
    )


if __name__ == "__main__":
    main()
