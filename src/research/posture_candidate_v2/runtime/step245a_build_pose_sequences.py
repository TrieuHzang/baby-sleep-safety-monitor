#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path("/home/pi4/posture_candidate_v2")

RUNTIME_ROOT = Path(
    "/home/pi4/baby_monitor_runtime_v1"
)

MANIFEST = (
    ROOT
    / "data"
    / "development_v3"
    / "manifest.csv"
)

OUT = (
    ROOT
    / "data"
    / "pose_sequences"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

BABY_MODEL = (
    RUNTIME_ROOT
    / "models"
    / "baby_detector_v4.onnx"
)

POSE_MODEL = (
    RUNTIME_ROOT
    / "models"
    / "rtmpose_m_body17_256x192.onnx"
)

POSE_HELPER = (
    RUNTIME_ROOT
    / "models"
    / "rtmpose_helper.py"
)


# =============================================================================
# FROZEN EXTRACTION POLICY
# =============================================================================

SAMPLE_HZ = 4.0

SEQUENCE_LENGTH = 5

BABY_THRESHOLD = 0.020

CORE_MIN_THRESHOLD = 0.15

JOINT_IDS = [
    5, 6,       # shoulders
    11, 12,     # hips
    13, 14,     # knees
    15, 16,     # ankles
]

CORE_IDS = [
    5, 6,
    11, 12,
]

FORBIDDEN_TEST_ROOT = Path(
    "/home/pi4/real_baby_validation_v2/videos"
).resolve()


# =============================================================================
# HELPERS
# =============================================================================

def load_module(name, path):

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot load module: {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def exact_crop(frame, bbox):

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = [
        float(v)
        for v in bbox
    ]

    x1 = max(
        0,
        min(
            w - 1,
            int(math.floor(x1))
        )
    )

    y1 = max(
        0,
        min(
            h - 1,
            int(math.floor(y1))
        )
    )

    x2 = max(
        x1 + 1,
        min(
            w,
            int(math.ceil(x2))
        )
    )

    y2 = max(
        y1 + 1,
        min(
            h,
            int(math.ceil(y2))
        )
    )

    crop = frame[
        y1:y2,
        x1:x2
    ].copy()

    return crop


def detect_baby(detector, frame):

    result = detector.predict(
        source=frame,
        imgsz=416,
        conf=0.001,
        verbose=False,
        device="cpu"
    )[0]

    if (
        result.boxes is None
        or
        len(result.boxes) == 0
    ):
        return None, 0.0

    conf = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    idx = int(
        np.argmax(conf)
    )

    score = float(
        conf[idx]
    )

    if score < BABY_THRESHOLD:
        return None, score

    box = (
        result.boxes.xyxy[idx]
        .detach()
        .cpu()
        .numpy()
    )

    return box, score


def infer_pose(
    pose_module,
    pose_session,
    crop
):

    shape = (
        pose_session
        .get_inputs()[0]
        .shape
    )

    model_h = int(
        shape[2]
    )

    model_w = int(
        shape[3]
    )

    tensor, center, scale = (
        pose_module.preprocess(
            crop,
            (
                model_w,
                model_h
            )
        )
    )

    output = (
        pose_module.inference(
            pose_session,
            tensor
        )
    )

    keypoints, scores = (
        pose_module.postprocess(
            output,
            (
                model_w,
                model_h
            ),
            center,
            scale
        )
    )

    return (
        np.asarray(
            keypoints[0],
            dtype=np.float32
        ),
        np.asarray(
            scores[0],
            dtype=np.float32
        ),
    )


def normalize_pose(
    keypoints,
    scores
):

    """
    Produce a 24-D per-frame representation:

        8 body joints × [x_norm, y_norm, confidence]

    Normalization:
    - center at trunk center;
    - scale by shoulder-mid -> hip-mid torso length;
    - rotate body axis to a common vertical orientation.

    No SAFE/PRONE label is used here.
    """

    kp = np.asarray(
        keypoints,
        dtype=np.float64
    )

    sc = np.asarray(
        scores,
        dtype=np.float64
    )

    core_min = float(
        np.min(
            sc[CORE_IDS]
        )
    )

    if core_min < CORE_MIN_THRESHOLD:
        return None, {
            "reason":
                "LOW_CORE_CONFIDENCE",

            "core_min":
                core_min,
        }

    shoulder_mid = (
        kp[5]
        +
        kp[6]
    ) / 2.0

    hip_mid = (
        kp[11]
        +
        kp[12]
    ) / 2.0

    torso = (
        hip_mid
        -
        shoulder_mid
    )

    torso_length = float(
        np.linalg.norm(
            torso
        )
    )

    if (
        not np.isfinite(
            torso_length
        )
        or
        torso_length < 1e-6
    ):
        return None, {
            "reason":
                "INVALID_TORSO",

            "core_min":
                core_min,
        }

    trunk_center = (
        shoulder_mid
        +
        hip_mid
    ) / 2.0

    # Current torso direction.
    theta = math.atan2(
        float(torso[1]),
        float(torso[0])
    )

    # Align shoulder -> hip with positive Y.
    rotation = (
        math.pi / 2.0
        -
        theta
    )

    c = math.cos(
        rotation
    )

    s = math.sin(
        rotation
    )

    R = np.asarray(
        [
            [c, -s],
            [s,  c],
        ],
        dtype=np.float64
    )

    features = []

    canonical_xy = []

    for joint_id in JOINT_IDS:

        point = (
            kp[joint_id]
            -
            trunk_center
        )

        point = (
            R
            @ point
        )

        point = (
            point
            / torso_length
        )

        canonical_xy.append(
            point
        )

        features.extend([
            float(
                point[0]
            ),
            float(
                point[1]
            ),
            float(
                sc[joint_id]
            ),
        ])

    feature = np.asarray(
        features,
        dtype=np.float32
    )

    if not np.all(
        np.isfinite(
            feature
        )
    ):
        return None, {
            "reason":
                "NONFINITE_FEATURE",

            "core_min":
                core_min,
        }

    return feature, {
        "reason":
            "VALID",

        "core_min":
            core_min,

        "torso_length_px":
            torso_length,

        "body_axis_deg":
            float(
                math.degrees(
                    theta
                )
            ),
    }


def verify_not_test2(path):

    p = Path(
        path
    ).resolve()

    try:
        p.relative_to(
            FORBIDDEN_TEST_ROOT
        )

        raise RuntimeError(
            "FATAL TEST2 LEAK: "
            + str(p)
        )

    except ValueError:
        return


# =============================================================================
# MAIN
# =============================================================================

def main():

    print(
        "=" * 100
    )

    print(
        "STEP245A - BUILD DEVELOPMENT V3 TEMPORAL POSE SEQUENCES"
    )

    print(
        "=" * 100
    )

    print(
        "Sample rate       :",
        SAMPLE_HZ,
        "Hz"
    )

    print(
        "Sequence length   :",
        SEQUENCE_LENGTH,
        "frames"
    )

    print(
        "Sequence duration :",
        (
            SEQUENCE_LENGTH
            - 1
        ) / SAMPLE_HZ,
        "s"
    )

    print(
        "Baby threshold    :",
        BABY_THRESHOLD
    )

    print(
        "Core pose gate    :",
        CORE_MIN_THRESHOLD
    )

    print(
        "TEST2             : FORBIDDEN"
    )

    # -------------------------------------------------------------------------
    # Read manifest
    # -------------------------------------------------------------------------

    with MANIFEST.open(
        encoding="utf-8"
    ) as f:

        rows = [
            row
            for row
            in csv.DictReader(f)
            if row[
                "status"
            ] == "INCLUDE"
        ]

    for row in rows:
        verify_not_test2(
            row["path"]
        )

    print()
    print(
        "Manifest sessions:",
        len(rows)
    )

    # -------------------------------------------------------------------------
    # Models
    # -------------------------------------------------------------------------

    print()
    print(
        "Loading Baby Detector V4..."
    )

    detector = YOLO(
        str(
            BABY_MODEL
        ),
        task="detect"
    )

    print(
        "Loading RTMPose..."
    )

    pose_module = load_module(
        "rtmpose_helper_v2",
        POSE_HELPER
    )

    pose_session = (
        pose_module.build_session(
            str(
                POSE_MODEL
            ),
            "cpu"
        )
    )

    # -------------------------------------------------------------------------
    # Outputs
    # -------------------------------------------------------------------------

    frame_records = []

    sequence_records = []

    all_X = []

    all_y = []

    all_groups = []

    all_sequence_ids = []

    stats = {}

    # -------------------------------------------------------------------------
    # Process one video at a time
    # -------------------------------------------------------------------------

    for row in rows:

        session = row[
            "session"
        ]

        label = row[
            "label"
        ]

        path = Path(
            row["path"]
        )

        print()
        print(
            "-" * 100
        )

        print(
            session,
            label
        )

        print(
            path
        )

        cap = cv2.VideoCapture(
            str(
                path
            )
        )

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open video: {path}"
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
                f"Invalid FPS: {path}"
            )

        duration = (
            total_frames
            / fps
        )

        sample_step = (
            1.0
            / SAMPLE_HZ
        )

        next_sample_time = 0.0

        frame_index = 0

        sampled = 0
        baby_valid = 0
        pose_valid = 0

        valid_samples = []

        previous_valid_time = None

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            time_sec = (
                frame_index
                / fps
            )

            frame_index += 1

            if (
                time_sec
                +
                1e-9
                <
                next_sample_time
            ):
                continue

            next_sample_time += (
                sample_step
            )

            sampled += 1

            bbox, baby_conf = (
                detect_baby(
                    detector,
                    frame
                )
            )

            base_record = {
                "session":
                    session,

                "label":
                    label,

                "source_video":
                    str(
                        path
                    ),

                "time_sec":
                    float(
                        time_sec
                    ),

                "source_frame":
                    int(
                        frame_index
                        - 1
                    ),

                "baby_confidence":
                    float(
                        baby_conf
                    ),
            }

            if bbox is None:

                frame_records.append({
                    **base_record,

                    "pose_valid":
                        False,

                    "invalid_reason":
                        "NO_BABY",
                })

                previous_valid_time = (
                    None
                )

                continue

            baby_valid += 1

            crop = exact_crop(
                frame,
                bbox
            )

            if (
                crop.size == 0
            ):

                frame_records.append({
                    **base_record,

                    "pose_valid":
                        False,

                    "invalid_reason":
                        "EMPTY_BABY_CROP",
                })

                previous_valid_time = (
                    None
                )

                continue

            keypoints, scores = (
                infer_pose(
                    pose_module,
                    pose_session,
                    crop
                )
            )

            pose_feature, meta = (
                normalize_pose(
                    keypoints,
                    scores
                )
            )

            if pose_feature is None:

                frame_records.append({
                    **base_record,

                    "pose_valid":
                        False,

                    "invalid_reason":
                        meta[
                            "reason"
                        ],

                    "core_min":
                        meta.get(
                            "core_min"
                        ),
                })

                previous_valid_time = (
                    None
                )

                continue

            pose_valid += 1

            # If sampling continuity was broken,
            # start a new sequence run.
            continuous = True

            if (
                previous_valid_time
                is not None
            ):

                expected = (
                    1.0
                    / SAMPLE_HZ
                )

                delta = (
                    time_sec
                    -
                    previous_valid_time
                )

                if delta > (
                    expected
                    * 1.75
                ):
                    continuous = False

            if not continuous:
                valid_samples = []

            previous_valid_time = (
                time_sec
            )

            valid_samples.append({
                "time_sec":
                    float(
                        time_sec
                    ),

                "feature":
                    pose_feature,

                "core_min":
                    float(
                        meta[
                            "core_min"
                        ]
                    ),
            })

            frame_row = {
                **base_record,

                "pose_valid":
                    True,

                "invalid_reason":
                    "",

                "core_min":
                    float(
                        meta[
                            "core_min"
                        ]
                    ),

                "torso_length_px":
                    float(
                        meta[
                            "torso_length_px"
                        ]
                    ),

                "body_axis_deg":
                    float(
                        meta[
                            "body_axis_deg"
                        ]
                    ),
            }

            for j, value in enumerate(
                pose_feature
            ):

                frame_row[
                    f"f{j:02d}"
                ] = float(
                    value
                )

            frame_records.append(
                frame_row
            )

            # Sliding temporal sequence.
            if len(
                valid_samples
            ) >= SEQUENCE_LENGTH:

                window = (
                    valid_samples[
                        -SEQUENCE_LENGTH:
                    ]
                )

                X = np.concatenate(
                    [
                        item[
                            "feature"
                        ]
                        for item
                        in window
                    ]
                ).astype(
                    np.float32
                )

                sequence_id = (
                    f"{session}_"
                    f"{len(sequence_records):06d}"
                )

                y = (
                    1
                    if label
                    == "PRONE"
                    else 0
                )

                all_X.append(
                    X
                )

                all_y.append(
                    y
                )

                all_groups.append(
                    session
                )

                all_sequence_ids.append(
                    sequence_id
                )

                sequence_records.append({
                    "sequence_id":
                        sequence_id,

                    "session":
                        session,

                    "label":
                        label,

                    "y":
                        y,

                    "source_video":
                        str(
                            path
                        ),

                    "start_sec":
                        float(
                            window[0][
                                "time_sec"
                            ]
                        ),

                    "end_sec":
                        float(
                            window[-1][
                                "time_sec"
                            ]
                        ),

                    "mean_core_min":
                        float(
                            np.mean([
                                x[
                                    "core_min"
                                ]
                                for x
                                in window
                            ])
                        ),
                })

        cap.release()

        n_sequences = sum(
            1
            for x
            in sequence_records
            if x[
                "session"
            ] == session
        )

        stats[
            session
        ] = {
            "label":
                label,

            "duration_sec":
                float(
                    duration
                ),

            "fps":
                float(
                    fps
                ),

            "sampled_frames":
                int(
                    sampled
                ),

            "baby_valid":
                int(
                    baby_valid
                ),

            "pose_valid":
                int(
                    pose_valid
                ),

            "baby_detection_rate":
                float(
                    baby_valid
                    /
                    max(
                        1,
                        sampled
                    )
                ),

            "pose_valid_rate":
                float(
                    pose_valid
                    /
                    max(
                        1,
                        sampled
                    )
                ),

            "sequences":
                int(
                    n_sequences
                ),
        }

        print(
            f"sampled={sampled} "
            f"baby={baby_valid} "
            f"pose={pose_valid} "
            f"sequences={n_sequences}"
        )

        print(
            f"baby_rate="
            f"{stats[session]['baby_detection_rate']:.3f} "
            f"pose_rate="
            f"{stats[session]['pose_valid_rate']:.3f}"
        )

    # =========================================================================
    # Save frame CSV
    # =========================================================================

    frame_csv = (
        OUT
        / "frames.csv"
    )

    frame_fields = sorted(
        {
            key
            for row in frame_records
            for key in row.keys()
        }
    )

    with frame_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=frame_fields
        )

        writer.writeheader()

        writer.writerows(
            frame_records
        )

    # =========================================================================
    # Save sequence manifest
    # =========================================================================

    seq_csv = (
        OUT
        / "sequences.csv"
    )

    with seq_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sequence_id",
                "session",
                "label",
                "y",
                "source_video",
                "start_sec",
                "end_sec",
                "mean_core_min",
            ]
        )

        writer.writeheader()

        writer.writerows(
            sequence_records
        )

    # =========================================================================
    # NPZ
    # =========================================================================

    if not all_X:
        raise RuntimeError(
            "No pose sequences produced."
        )

    X = np.stack(
        all_X
    ).astype(
        np.float32
    )

    y = np.asarray(
        all_y,
        dtype=np.int64
    )

    groups = np.asarray(
        all_groups
    )

    sequence_ids = np.asarray(
        all_sequence_ids
    )

    npz_path = (
        OUT
        / "development_v3_pose_sequences.npz"
    )

    np.savez_compressed(
        npz_path,
        X=X,
        y=y,
        groups=groups,
        sequence_ids=sequence_ids,
    )

    # =========================================================================
    # Summary
    # =========================================================================

    summary = {
        "step":
            "STEP245A",

        "purpose":
            (
                "Build direct SAFE/PRONE temporal "
                "pose representation from development videos"
            ),

        "fresh_test2_used":
            False,

        "official_4class_used":
            False,

        "sample_hz":
            SAMPLE_HZ,

        "sequence_length":
            SEQUENCE_LENGTH,

        "sequence_span_sec":
            (
                SEQUENCE_LENGTH
                - 1
            )
            / SAMPLE_HZ,

        "joint_ids":
            JOINT_IDS,

        "per_frame_feature_dimension":
            (
                len(
                    JOINT_IDS
                )
                * 3
            ),

        "sequence_feature_dimension":
            int(
                X.shape[1]
            ),

        "total_sequences":
            int(
                len(
                    X
                )
            ),

        "safe_sequences":
            int(
                np.sum(
                    y == 0
                )
            ),

        "prone_sequences":
            int(
                np.sum(
                    y == 1
                )
            ),

        "sessions":
            int(
                len(
                    set(
                        all_groups
                    )
                )
            ),

        "session_stats":
            stats,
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

    # =========================================================================
    # Terminal report
    # =========================================================================

    print()
    print(
        "=" * 100
    )

    print(
        "STEP245A SUMMARY"
    )

    print(
        "=" * 100
    )

    print(
        "X shape:",
        X.shape
    )

    print(
        "SAFE sequences:",
        int(
            np.sum(
                y == 0
            )
        )
    )

    print(
        "PRONE sequences:",
        int(
            np.sum(
                y == 1
            )
        )
    )

    print(
        "Sessions:",
        len(
            set(
                all_groups
            )
        )
    )

    print()

    for session, item in stats.items():

        print(
            f"{session:20s} "
            f"{item['label']:5s} "
            f"sampled={item['sampled_frames']:4d} "
            f"baby={item['baby_detection_rate']:.3f} "
            f"pose={item['pose_valid_rate']:.3f} "
            f"seq={item['sequences']:4d}"
        )

    print()
    print(
        "NPZ    :",
        npz_path
    )

    print(
        "FRAMES :",
        frame_csv
    )

    print(
        "SEQ CSV:",
        seq_csv
    )

    print(
        "SUMMARY:",
        summary_path
    )

    print()
    print(
        "FRESH TEST2 USED: FALSE"
    )


if __name__ == "__main__":
    main()
