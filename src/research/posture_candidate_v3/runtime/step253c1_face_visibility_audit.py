#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


# =============================================================================
# PATHS / LOCKED ARTIFACTS
# =============================================================================

V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

STEP250B = (
    V3
    / "runtime"
    / "step250b_evaluate_full_pipeline.py"
)

OUT_ROOT = (
    V3
    / "evidence"
    / "step253c_face_visibility"
)

FACE_CANDIDATES = [
    Path(
        "/home/pi4/baby_monitor_runtime_v1/"
        "models/face_coverage_classifier_v2.onnx"
    ),

    Path(
        "/home/pi4/baby_monitor_v2_2_candidate/"
        "models/face_coverage_classifier_v2.onnx"
    ),
]

EXPECTED_FACE_SHA = (
    "5965e7a95eb9c966a183684bcf7da162"
    "550971d62ced82490dae767d44b9f08a"
)

BABY_MAIN_THRESHOLD = 0.020

WIDTH = 1280
HEIGHT = 960

CORE_MIN = 0.15

DEFAULT_SECONDS = 6.0
DEFAULT_SAMPLE_HZ = 4.0

FACE_IDS = [
    0,  # nose
    1,  # left eye
    2,  # right eye
    3,  # left ear
    4,  # right ear
]

CORE_IDS = [
    5, 6,
    11, 12,
]


# =============================================================================
# UTILS
# =============================================================================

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


def load_module(
    name,
    path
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


def resolve_face_model():

    for path in FACE_CANDIDATES:

        if not path.exists():
            continue

        actual = sha256(path)

        if actual == EXPECTED_FACE_SHA:

            return path

    raise RuntimeError(
        "Frozen Face V2 model with expected SHA not found."
    )


def exact_crop(
    frame,
    bbox
):

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = [
        float(v)
        for v in bbox
    ]

    x1 = max(
        0,
        min(
            w - 1,
            int(
                math.floor(x1)
            )
        )
    )

    y1 = max(
        0,
        min(
            h - 1,
            int(
                math.floor(y1)
            )
        )
    )

    x2 = max(
        x1 + 1,
        min(
            w,
            int(
                math.ceil(x2)
            )
        )
    )

    y2 = max(
        y1 + 1,
        min(
            h,
            int(
                math.ceil(y2)
            )
        )
    )

    return (
        frame[
            y1:y2,
            x1:x2
        ].copy(),
        (
            x1,
            y1,
            x2,
            y2,
        )
    )


# =============================================================================
# HEAD ROI
#
# Clothing-independent design:
#
#   hip midpoint -> shoulder midpoint -> extrapolate toward head
#
# No shirt/dress color, no clothing texture, no whole-body appearance feature
# is used to decide face visibility.
# =============================================================================

def dynamic_head_roi(
    frame,
    baby_box,
    keypoints,
    scores
):

    x1, y1, x2, y2 = (
        baby_box
    )

    scores = np.asarray(
        scores,
        dtype=np.float32
    )

    keypoints = np.asarray(
        keypoints,
        dtype=np.float32
    )

    core_min = float(
        np.min(
            scores[
                CORE_IDS
            ]
        )
    )

    if core_min < CORE_MIN:

        return (
            None,
            None,
            core_min,
            "LOW_CORE"
        )

    # Keypoints are relative to baby crop.
    mapped = (
        keypoints.copy()
    )

    mapped[:, 0] += x1
    mapped[:, 1] += y1

    shoulders = (
        mapped[[5, 6]]
    )

    hips = (
        mapped[[11, 12]]
    )

    shoulder_mid = np.mean(
        shoulders,
        axis=0
    )

    hip_mid = np.mean(
        hips,
        axis=0
    )

    torso_vec = (
        shoulder_mid
        -
        hip_mid
    )

    torso_len = float(
        np.linalg.norm(
            torso_vec
        )
    )

    shoulder_width = float(
        np.linalg.norm(
            shoulders[0]
            -
            shoulders[1]
        )
    )

    if torso_len < 15:

        return (
            None,
            None,
            core_min,
            "SHORT_TORSO"
        )

    direction = (
        torso_vec
        /
        torso_len
    )

    # Head is beyond the shoulder midpoint, away from the hip.
    center = (
        shoulder_mid
        +
        0.62
        *
        torso_len
        *
        direction
    )

    # Square intended to contain head while minimizing clothing.
    half = max(
        45.0,
        0.72
        *
        shoulder_width,
        0.48
        *
        torso_len,
    )

    h, w = frame.shape[:2]

    hx1 = int(
        round(
            center[0]
            -
            half
        )
    )

    hy1 = int(
        round(
            center[1]
            -
            half
        )
    )

    hx2 = int(
        round(
            center[0]
            +
            half
        )
    )

    hy2 = int(
        round(
            center[1]
            +
            half
        )
    )

    hx1 = max(
        0,
        min(
            w - 1,
            hx1
        )
    )

    hy1 = max(
        0,
        min(
            h - 1,
            hy1
        )
    )

    hx2 = max(
        hx1 + 1,
        min(
            w,
            hx2
        )
    )

    hy2 = max(
        hy1 + 1,
        min(
            h,
            hy2
        )
    )

    crop = frame[
        hy1:hy2,
        hx1:hx2
    ].copy()

    return (
        crop,
        (
            hx1,
            hy1,
            hx2,
            hy2,
        ),
        core_min,
        "OK"
    )


# =============================================================================
# FACE V2
# =============================================================================

MEAN = np.asarray(
    [
        0.485,
        0.456,
        0.406
    ],
    dtype=np.float32
).reshape(
    1,
    1,
    3
)

STD = np.asarray(
    [
        0.229,
        0.224,
        0.225
    ],
    dtype=np.float32
).reshape(
    1,
    1,
    3
)


def face_v2_probability(
    session,
    input_name,
    head_crop
):

    image = cv2.resize(
        head_crop,
        (
            224,
            224
        )
    )

    # OpenCV BGR -> model RGB.
    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    tensor = (
        rgb.astype(
            np.float32
        )
        /
        255.0
    )

    tensor = (
        tensor
        -
        MEAN
    ) / STD

    tensor = np.transpose(
        tensor,
        (
            2,
            0,
            1
        )
    )[None].astype(
        np.float32
    )

    logits = np.asarray(
        session.run(
            None,
            {
                input_name:
                    tensor
            }
        )[0],
        dtype=np.float32
    )

    logits = (
        logits
        -
        np.max(
            logits,
            axis=1,
            keepdims=True
        )
    )

    ex = np.exp(
        logits
    )

    probs = (
        ex
        /
        np.sum(
            ex,
            axis=1,
            keepdims=True
        )
    )

    return float(
        probs[
            0,
            1
        ]
    )


# =============================================================================
# CAMERA
# =============================================================================

def countdown(n):

    for i in range(
        n,
        0,
        -1
    ):

        print(
            f"Capture starts in {i}...",
            flush=True
        )

        time.sleep(1)


def capture_frames(
    seconds,
    sample_hz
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
        "/usr/share/libcamera/ipa/"
        "rpi/vc4"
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
                dir=tuning_dir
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
                "size":
                    (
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

    time.sleep(3)

    interval = (
        1.0
        /
        sample_hz
    )

    count = (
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

    start = time.monotonic()

    try:

        for i in range(
            count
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

                time.sleep(
                    delay
                )

            request = (
                camera.capture_request(
                    flush=True
                )
            )

            try:

                frame = (
                    request
                    .make_array(
                        "main"
                    )
                )

            finally:

                request.release()

            # IMPORTANT:
            # keep the finalized camera BGR handling.
            # Do NOT swap R/B here.
            frame = cv2.rotate(
                frame,
                cv2.ROTATE_90_CLOCKWISE
            )

            frames.append(
                frame
            )

            print(
                f"\rCaptured "
                f"{i + 1}/{count}",
                end="",
                flush=True
            )

    finally:

        camera.stop()

    print()

    return (
        frames,
        tuning_name
    )


# =============================================================================
# DETECT + POSE
# =============================================================================

def detect_baby(
    detector,
    frame
):

    result = detector.predict(
        source=frame,
        imgsz=416,
        conf=0.001,
        verbose=False,
        device="cpu",
    )[0]

    if (
        result.boxes is None
        or
        len(
            result.boxes
        )
        ==
        0
    ):

        return (
            False,
            0.0,
            None
        )

    confs = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    index = int(
        np.argmax(
            confs
        )
    )

    conf = float(
        confs[
            index
        ]
    )

    bbox = (
        result.boxes.xyxy[
            index
        ]
        .detach()
        .cpu()
        .numpy()
    )

    return (
        conf
        >=
        BABY_MAIN_THRESHOLD,
        conf,
        bbox
    )


def infer_pose(
    runtime,
    pose_module,
    pose_session,
    crop
):

    return runtime.infer_pose(
        pose_module,
        pose_session,
        crop
    )


# =============================================================================
# VISUALIZATION
# =============================================================================

def draw_overlay(
    frame,
    baby_box,
    head_box,
    label,
    outfit,
    metrics
):

    vis = frame.copy()

    bx1, by1, bx2, by2 = (
        baby_box
    )

    cv2.rectangle(
        vis,
        (
            bx1,
            by1
        ),
        (
            bx2,
            by2
        ),
        (
            255,
            255,
            255
        ),
        2
    )

    if head_box is not None:

        hx1, hy1, hx2, hy2 = (
            head_box
        )

        cv2.rectangle(
            vis,
            (
                hx1,
                hy1
            ),
            (
                hx2,
                hy2
            ),
            (
                0,
                255,
                255
            ),
            3
        )

    header = np.zeros(
        (
            110,
            vis.shape[1],
            3
        ),
        dtype=np.uint8
    )

    line1 = (
        f"{label} | outfit={outfit}"
    )

    line2 = (
        f"face5={metrics.get('face5_mean', -1):.3f} "
        f"eye+nose={metrics.get('eye_nose_mean', -1):.3f} "
        f"p_cov={metrics.get('p_covered', -1):.3f}"
    )

    cv2.putText(
        header,
        line1,
        (
            10,
            38
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (
            255,
            255,
            255
        ),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        header,
        line2,
        (
            10,
            82
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (
            255,
            255,
            255
        ),
        2,
        cv2.LINE_AA
    )

    return np.vstack(
        [
            header,
            vis
        ]
    )


# =============================================================================
# STATS
# =============================================================================

def stats(values):

    values = [
        float(v)
        for v in values
        if v is not None
        and
        np.isfinite(v)
    ]

    if not values:

        return None

    a = np.asarray(
        values,
        dtype=np.float64
    )

    return {
        "n":
            len(values),

        "min":
            float(
                np.min(a)
            ),

        "mean":
            float(
                np.mean(a)
            ),

        "median":
            float(
                np.median(a)
            ),

        "max":
            float(
                np.max(a)
            ),

        "std":
            float(
                np.std(a)
            ),
    }


# =============================================================================
# TRIAL
# =============================================================================

def run_trial(args):

    outfit = args.outfit
    expected = args.expected

    trial_dir = (
        OUT_ROOT
        /
        f"outfit_{outfit.lower()}_{expected.lower()}"
    )

    heads_dir = (
        trial_dir
        /
        "head_crops"
    )

    overlay_dir = (
        trial_dir
        /
        "overlays"
    )

    heads_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    overlay_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 118)

    print(
        "STEP253C-1 - CLOTHING-INDEPENDENT "
        "HEAD/FACE VISIBILITY AUDIT"
    )

    print("=" * 118)

    print(
        "Outfit:",
        outfit
    )

    print(
        "Expected:",
        expected
    )

    print()

    print(
        "Whole-body color/texture feature used: FALSE"
    )

    print(
        "Posture Candidate V3.1 modified: FALSE"
    )

    print(
        "Decision rule frozen: FALSE"
    )

    print(
        "This is DEVELOPMENT audit."
    )

    print()

    if not STEP250B.exists():

        raise FileNotFoundError(
            STEP250B
        )

    runtime = load_module(
        "step250b_runtime_253c",
        STEP250B
    )

    face_model = (
        resolve_face_model()
    )

    print(
        "Face V2:",
        face_model
    )

    print(
        "Face V2 SHA:",
        sha256(
            face_model
        )
    )

    print()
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
            "rtmpose_253c",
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

    print(
        "Loading Face V2..."
    )

    face_session = (
        ort.InferenceSession(
            str(
                face_model
            ),
            providers=[
                "CPUExecutionProvider"
            ]
        )
    )

    face_input = (
        face_session
        .get_inputs()[0]
        .name
    )

    print()
    print(
        "Place doll now."
    )

    if expected == "SAFE":

        print(
            "SAFE = face-up / "
            "face clearly visible."
        )

    else:

        print(
            "PRONE = face-down / "
            "back of head toward camera."
        )

    countdown(
        args.countdown
    )

    (
        frames,
        tuning_name
    ) = capture_frames(
        args.seconds,
        args.sample_hz
    )

    rows = []

    for i, frame in enumerate(
        frames
    ):

        (
            baby_present,
            baby_conf,
            bbox
        ) = detect_baby(
            detector,
            frame
        )

        if (
            not baby_present
            or
            bbox is None
        ):

            rows.append({
                "frame_index":
                    i,

                "valid":
                    False,

                "reason":
                    "NO_BABY",

                "baby_conf":
                    baby_conf,

                "core_min":
                    None,

                "face5_mean":
                    None,

                "eye_nose_mean":
                    None,

                "face5_min":
                    None,

                "face_kpt_ge_030":
                    None,

                "p_covered":
                    None,

                "face_v2_visible_proxy":
                    None,
            })

            print(
                f"[{i + 1:02d}/{len(frames):02d}] "
                f"NO_BABY "
                f"conf={baby_conf:.4f}"
            )

            continue

        crop, box = exact_crop(
            frame,
            bbox
        )

        (
            keypoints,
            scores
        ) = infer_pose(
            runtime,
            pose_module,
            pose_session,
            crop
        )

        (
            head_crop,
            head_box,
            core_min,
            reason
        ) = dynamic_head_roi(
            frame,
            box,
            keypoints,
            scores
        )

        if head_crop is None:

            rows.append({
                "frame_index":
                    i,

                "valid":
                    False,

                "reason":
                    reason,

                "baby_conf":
                    baby_conf,

                "core_min":
                    core_min,

                "face5_mean":
                    None,

                "eye_nose_mean":
                    None,

                "face5_min":
                    None,

                "face_kpt_ge_030":
                    None,

                "p_covered":
                    None,

                "face_v2_visible_proxy":
                    None,
            })

            print(
                f"[{i + 1:02d}/{len(frames):02d}] "
                f"{reason} "
                f"baby={baby_conf:.4f} "
                f"core={core_min:.3f}"
            )

            continue

        face_scores = np.asarray(
            scores[
                FACE_IDS
            ],
            dtype=np.float64
        )

        face5_mean = float(
            np.mean(
                face_scores
            )
        )

        eye_nose_mean = float(
            np.mean(
                face_scores[
                    0:3
                ]
            )
        )

        face5_min = float(
            np.min(
                face_scores
            )
        )

        face_kpt_ge_030 = int(
            np.sum(
                face_scores
                >=
                0.30
            )
        )

        p_covered = (
            face_v2_probability(
                face_session,
                face_input,
                head_crop
            )
        )

        visible_proxy = (
            1.0
            -
            p_covered
        )

        metrics = {
            "face5_mean":
                face5_mean,

            "eye_nose_mean":
                eye_nose_mean,

            "face5_min":
                face5_min,

            "face_kpt_ge_030":
                face_kpt_ge_030,

            "p_covered":
                p_covered,

            "face_v2_visible_proxy":
                visible_proxy,
        }

        rows.append({
            "frame_index":
                i,

            "valid":
                True,

            "reason":
                "OK",

            "baby_conf":
                baby_conf,

            "core_min":
                core_min,

            **metrics,
        })

        head_path = (
            heads_dir
            /
            f"head_{i:03d}.jpg"
        )

        cv2.imwrite(
            str(
                head_path
            ),
            head_crop
        )

        # Save only a few visual audits.
        if (
            i
            in
            {
                0,
                len(frames) // 2,
                len(frames) - 1,
            }
        ):

            overlay = draw_overlay(
                frame,
                box,
                head_box,
                expected,
                outfit,
                metrics,
            )

            cv2.imwrite(
                str(
                    overlay_dir
                    /
                    f"overlay_{i:03d}.jpg"
                ),
                overlay
            )

        print(
            f"[{i + 1:02d}/{len(frames):02d}] "
            f"baby={baby_conf:.3f} "
            f"core={core_min:.3f} "
            f"face5={face5_mean:.3f} "
            f"eye+nose={eye_nose_mean:.3f} "
            f"p_cov={p_covered:.3f}"
        )

    valid = [
        r
        for r in rows
        if r[
            "valid"
        ]
    ]

    summary = {
        "face5_mean":
            stats([
                r[
                    "face5_mean"
                ]
                for r in valid
            ]),

        "eye_nose_mean":
            stats([
                r[
                    "eye_nose_mean"
                ]
                for r in valid
            ]),

        "face5_min":
            stats([
                r[
                    "face5_min"
                ]
                for r in valid
            ]),

        "face_kpt_ge_030":
            stats([
                r[
                    "face_kpt_ge_030"
                ]
                for r in valid
            ]),

        "p_covered":
            stats([
                r[
                    "p_covered"
                ]
                for r in valid
            ]),

        "face_v2_visible_proxy":
            stats([
                r[
                    "face_v2_visible_proxy"
                ]
                for r in valid
            ]),
    }

    result = {
        "step":
            "STEP253C_1",

        "phase":
            "DEVELOPMENT_CLOTHING_AUDIT",

        "outfit":
            outfit,

        "expected":
            expected,

        "frames":
            len(
                frames
            ),

        "valid_frames":
            len(
                valid
            ),

        "coverage":
            (
                len(valid)
                /
                len(frames)
                if frames
                else 0.0
            ),

        "camera_tuning":
            tuning_name,

        "head_roi_policy":
            (
                "pose_geometry_only_"
                "shoulder_to_hip_extrapolation"
            ),

        "whole_body_appearance_used":
            False,

        "clothing_color_used":
            False,

        "clothing_texture_used":
            False,

        "face_model_sha256":
            EXPECTED_FACE_SHA,

        "summary":
            summary,

        "frames_detail":
            rows,

        "methodology": {
            "candidate_v3_1_mutated":
                False,

            "telegram_prone_enabled":
                False,

            "development_outfits_only":
                True,

            "holdout_outfit_used":
                False,
        },
    }

    result_path = (
        trial_dir
        /
        "STEP253C1_RESULT.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 118)

    print(
        f"STEP253C-1 {outfit} {expected} RESULT"
    )

    print("=" * 118)

    print(
        f"Valid frames : "
        f"{len(valid)}/{len(frames)}"
    )

    print(
        f"Coverage     : "
        f"{result['coverage']:.4f}"
    )

    for metric in [
        "face5_mean",
        "eye_nose_mean",
        "p_covered",
        "face_v2_visible_proxy",
    ]:

        value = summary[
            metric
        ]

        if value is None:

            print(
                f"{metric:23s}: N/A"
            )

        else:

            print(
                f"{metric:23s}: "
                f"min={value['min']:.4f} "
                f"mean={value['mean']:.4f} "
                f"median={value['median']:.4f} "
                f"max={value['max']:.4f}"
            )

    print()
    print(
        "Whole-body appearance used: FALSE"
    )

    print(
        "Candidate V3.1 mutated: FALSE"
    )

    print(
        "Decision threshold frozen: FALSE"
    )

    print(
        "Result:",
        result_path
    )


# =============================================================================
# DEVELOPMENT SUMMARY — OUTFIT A + B ONLY
# =============================================================================

def run_summary():

    print("=" * 118)

    print(
        "STEP253C-1 DEVELOPMENT SUMMARY "
        "- OUTFIT A + B ONLY"
    )

    print("=" * 118)

    expected_files = []

    for outfit in [
        "a",
        "b",
    ]:

        for state in [
            "safe",
            "prone",
        ]:

            expected_files.append(
                OUT_ROOT
                /
                f"outfit_{outfit}_{state}"
                /
                "STEP253C1_RESULT.json"
            )

    missing = [
        str(p)
        for p in expected_files
        if not p.exists()
    ]

    if missing:

        print(
            "MISSING TRIALS:"
        )

        for p in missing:
            print(
                " ",
                p
            )

        raise SystemExit(2)

    docs = [
        json.loads(
            p.read_text(
                encoding="utf-8"
            )
        )
        for p in expected_files
    ]

    metrics = [
        "eye_nose_mean",
        "face5_mean",
    ]

    candidates = []

    for metric in metrics:

        safe_values = []

        prone_values = []

        per_outfit = {}

        for doc in docs:

            values = [
                float(
                    row[
                        metric
                    ]
                )
                for row in doc[
                    "frames_detail"
                ]
                if (
                    row[
                        "valid"
                    ]
                    and
                    row[
                        metric
                    ]
                    is not None
                )
            ]

            key = (
                f"{doc['outfit']}_"
                f"{doc['expected']}"
            )

            per_outfit[
                key
            ] = stats(
                values
            )

            if (
                doc[
                    "expected"
                ]
                ==
                "SAFE"
            ):

                safe_values.extend(
                    values
                )

            else:

                prone_values.extend(
                    values
                )

        # Face visibility should be larger in SAFE.
        safe_min = min(
            safe_values
        )

        prone_max = max(
            prone_values
        )

        worst_margin = (
            safe_min
            -
            prone_max
        )

        threshold = (
            safe_min
            +
            prone_max
        ) / 2.0

        candidates.append({
            "metric":
                metric,

            "safe_min":
                safe_min,

            "prone_max":
                prone_max,

            "worst_margin":
                worst_margin,

            "candidate_threshold":
                threshold,

            "clean_separation":
                worst_margin
                >
                0.0,

            "per_outfit":
                per_outfit,
        })

    candidates.sort(
        key=lambda x:
            x[
                "worst_margin"
            ],
        reverse=True
    )

    best = candidates[
        0
    ]

    if best[
        "clean_separation"
    ]:

        status = (
            "HEAD_VISIBILITY_RULE_CANDIDATE_FOUND"
        )

    else:

        status = (
            "NO_CLEAN_CLOTHING_INDEPENDENT_SEPARATION"
        )

    result = {
        "step":
            "STEP253C_1_SUMMARY",

        "status":
            status,

        "development_outfits":
            [
                "A",
                "B",
            ],

        "holdout_outfit":
            "C",

        "holdout_outfit_used":
            False,

        "candidate_metrics":
            candidates,

        "recommended_candidate":
            best,

        "important":
            (
                "Candidate threshold is development-only. "
                "It is NOT frozen until STEP253C-2. "
                "Outfit C must remain unseen until after freeze."
            ),
    }

    path = (
        OUT_ROOT
        /
        "STEP253C1_DEVELOPMENT_SUMMARY.json"
    )

    path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "STATUS:",
        status
    )

    print()

    for item in candidates:

        print(
            f"{item['metric']}:"
        )

        print(
            f"  SAFE min    = "
            f"{item['safe_min']:.4f}"
        )

        print(
            f"  PRONE max   = "
            f"{item['prone_max']:.4f}"
        )

        print(
            f"  worst margin= "
            f"{item['worst_margin']:+.4f}"
        )

        print(
            f"  candidate T = "
            f"{item['candidate_threshold']:.4f}"
        )

        print(
            f"  clean sep   = "
            f"{item['clean_separation']}"
        )

    print()
    print(
        "Recommended candidate metric:",
        best[
            "metric"
        ]
    )

    print(
        "Development threshold:",
        f"{best['candidate_threshold']:.6f}"
    )

    print()
    print(
        "OUTFIT C HAS NOT BEEN USED."
    )

    print(
        "DO NOT TEST OUTFIT C UNTIL "
        "STEP253C-2 FREEZE."
    )

    print(
        "Summary:",
        path
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--outfit",
        choices=[
            "A",
            "B",
        ]
    )

    parser.add_argument(
        "--expected",
        choices=[
            "SAFE",
            "PRONE",
        ]
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=DEFAULT_SECONDS
    )

    parser.add_argument(
        "--sample-hz",
        type=float,
        default=DEFAULT_SAMPLE_HZ
    )

    parser.add_argument(
        "--countdown",
        type=int,
        default=5
    )

    parser.add_argument(
        "--summary",
        action="store_true"
    )

    args = parser.parse_args()

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.summary:

        run_summary()
        return

    if (
        args.outfit is None
        or
        args.expected is None
    ):

        parser.error(
            "--outfit and --expected "
            "are required unless --summary is used"
        )

    run_trial(
        args
    )


if __name__ == "__main__":
    main()
