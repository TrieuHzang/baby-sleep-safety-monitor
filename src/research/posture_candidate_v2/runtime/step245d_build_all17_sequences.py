#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path("/home/pi4/posture_candidate_v2")
BASE = Path("/home/pi4/baby_monitor_runtime_v1")

MANIFEST = (
    ROOT / "data"
    / "development_v3"
    / "manifest.csv"
)

OUT = (
    ROOT / "data"
    / "pose_sequences_all17"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

BABY_MODEL = (
    BASE / "models"
    / "baby_detector_v4.onnx"
)

POSE_MODEL = (
    BASE / "models"
    / "rtmpose_m_body17_256x192.onnx"
)

POSE_HELPER = (
    BASE / "models"
    / "rtmpose_helper.py"
)

FORBIDDEN_TEST_ROOT = Path(
    "/home/pi4/real_baby_validation_v2/videos"
).resolve()


SAMPLE_HZ = 4.0
SEQUENCE_LENGTH = 5

BABY_THRESHOLD = 0.020
CORE_MIN_THRESHOLD = 0.15

# ALL COCO BODY17 JOINTS
JOINT_IDS = list(range(17))

CORE_IDS = [5, 6, 11, 12]


def load_module(name, path):
    import importlib.util

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot load: {path}"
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


def verify_not_test2(path):
    p = Path(path).resolve()

    try:
        p.relative_to(
            FORBIDDEN_TEST_ROOT
        )

        raise RuntimeError(
            "FATAL TEST2 LEAK: "
            + str(p)
        )

    except ValueError:
        pass


def detect_baby(detector, frame):
    output = detector.predict(
        source=frame,
        imgsz=416,
        conf=0.001,
        verbose=False,
        device="cpu"
    )[0]

    if (
        output.boxes is None
        or len(output.boxes) == 0
    ):
        return None, 0.0

    confidence = (
        output.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    index = int(
        np.argmax(
            confidence
        )
    )

    score = float(
        confidence[index]
    )

    if score < BABY_THRESHOLD:
        return None, score

    box = (
        output.boxes.xyxy[index]
        .detach()
        .cpu()
        .numpy()
    )

    return box, score


def crop_bbox(frame, bbox):
    h, w = frame.shape[:2]

    x1, y1, x2, y2 = [
        float(x)
        for x in bbox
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

    return frame[
        y1:y2,
        x1:x2
    ].copy()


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
        )
    )


def normalize_all17(
    keypoints,
    scores
):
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
                core_min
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
                core_min
        }

    center = (
        shoulder_mid
        +
        hip_mid
    ) / 2.0

    theta = math.atan2(
        float(torso[1]),
        float(torso[0])
    )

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
            [s,  c]
        ],
        dtype=np.float64
    )

    features = []

    for joint_id in JOINT_IDS:
        point = (
            kp[joint_id]
            -
            center
        )

        point = (
            R @ point
        )

        point = (
            point
            / torso_length
        )

        features.extend([
            float(point[0]),
            float(point[1]),
            float(sc[joint_id])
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
                "NONFINITE"
        }

    return feature, {
        "reason":
            "VALID",

        "core_min":
            core_min
    }


def main():
    print("=" * 100)
    print(
        "STEP245D - BUILD ALL17 TEMPORAL POSE DEVELOPMENT DATA"
    )
    print("=" * 100)

    print(
        "Hypothesis: head/face keypoints improve SAFE/PRONE orientation information."
    )

    print(
        "Official 4-class classifier used: FALSE"
    )

    print(
        "Fresh TEST2 used: FALSE"
    )

    with MANIFEST.open(
        encoding="utf-8"
    ) as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["status"]
            == "INCLUDE"
        ]

    for row in rows:
        verify_not_test2(
            row["path"]
        )

    detector = YOLO(
        str(BABY_MODEL),
        task="detect"
    )

    pose_module = load_module(
        "rtmpose_helper_all17",
        POSE_HELPER
    )

    pose_session = (
        pose_module.build_session(
            str(POSE_MODEL),
            "cpu"
        )
    )

    X_all = []
    y_all = []
    groups_all = []
    ids_all = []

    sequence_rows = []
    session_stats = {}

    for row in rows:
        session = row["session"]
        label = row["label"]
        path = Path(row["path"])

        print()
        print("-" * 100)
        print(
            session,
            label
        )

        cap = cv2.VideoCapture(
            str(path)
        )

        if not cap.isOpened():
            raise RuntimeError(
                str(path)
            )

        fps = float(
            cap.get(
                cv2.CAP_PROP_FPS
            )
        )

        frame_count = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        sample_step = (
            1.0
            / SAMPLE_HZ
        )

        next_time = 0.0
        frame_index = 0

        sampled = 0
        baby_valid = 0
        pose_valid = 0

        valid_buffer = []
        previous_time = None

        session_sequence_count = 0

        while True:
            ok, frame = cap.read()

            if not ok:
                break

            t = (
                frame_index
                / fps
            )

            frame_index += 1

            if (
                t + 1e-9
                <
                next_time
            ):
                continue

            next_time += (
                sample_step
            )

            sampled += 1

            bbox, baby_conf = (
                detect_baby(
                    detector,
                    frame
                )
            )

            if bbox is None:
                valid_buffer = []
                previous_time = None
                continue

            baby_valid += 1

            crop = crop_bbox(
                frame,
                bbox
            )

            if crop.size == 0:
                valid_buffer = []
                previous_time = None
                continue

            keypoints, scores = (
                infer_pose(
                    pose_module,
                    pose_session,
                    crop
                )
            )

            feature, meta = (
                normalize_all17(
                    keypoints,
                    scores
                )
            )

            if feature is None:
                valid_buffer = []
                previous_time = None
                continue

            pose_valid += 1

            if previous_time is not None:
                delta = (
                    t
                    -
                    previous_time
                )

                expected = (
                    1.0
                    /
                    SAMPLE_HZ
                )

                if delta > (
                    expected
                    * 1.75
                ):
                    valid_buffer = []

            previous_time = t

            valid_buffer.append({
                "time":
                    float(t),

                "feature":
                    feature,

                "core_min":
                    float(
                        meta["core_min"]
                    )
            })

            if len(
                valid_buffer
            ) >= SEQUENCE_LENGTH:

                window = (
                    valid_buffer[
                        -SEQUENCE_LENGTH:
                    ]
                )

                X = np.concatenate(
                    [
                        x["feature"]
                        for x in window
                    ]
                ).astype(
                    np.float32
                )

                sequence_id = (
                    f"{session}_"
                    f"{session_sequence_count:06d}"
                )

                y = (
                    1
                    if label == "PRONE"
                    else 0
                )

                X_all.append(X)
                y_all.append(y)
                groups_all.append(
                    session
                )
                ids_all.append(
                    sequence_id
                )

                sequence_rows.append({
                    "sequence_id":
                        sequence_id,

                    "session":
                        session,

                    "label":
                        label,

                    "y":
                        y,

                    "source_video":
                        str(path),

                    "start_sec":
                        float(
                            window[0][
                                "time"
                            ]
                        ),

                    "end_sec":
                        float(
                            window[-1][
                                "time"
                            ]
                        ),

                    "mean_core_min":
                        float(
                            np.mean([
                                x["core_min"]
                                for x in window
                            ])
                        )
                })

                session_sequence_count += 1

        cap.release()

        session_stats[
            session
        ] = {
            "label":
                label,

            "sampled":
                sampled,

            "baby_valid":
                baby_valid,

            "pose_valid":
                pose_valid,

            "sequences":
                session_sequence_count
        }

        print(
            f"sampled={sampled} "
            f"baby={baby_valid} "
            f"pose={pose_valid} "
            f"seq={session_sequence_count}"
        )

    X = np.stack(
        X_all
    ).astype(
        np.float32
    )

    y = np.asarray(
        y_all,
        dtype=np.int64
    )

    groups = np.asarray(
        groups_all
    )

    ids = np.asarray(
        ids_all
    )

    npz_path = (
        OUT
        / "development_v3_all17_sequences.npz"
    )

    np.savez_compressed(
        npz_path,
        X=X,
        y=y,
        groups=groups,
        sequence_ids=ids
    )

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
            fieldnames=list(
                sequence_rows[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(
            sequence_rows
        )

    summary = {
        "step":
            "STEP245D",

        "representation":
            "ALL17_TEMPORAL_NORMALIZED_POSE",

        "fresh_test2_used":
            False,

        "official_4class_used":
            False,

        "sample_hz":
            SAMPLE_HZ,

        "sequence_length":
            SEQUENCE_LENGTH,

        "per_frame_dimension":
            51,

        "sequence_dimension":
            255,

        "shape":
            list(
                X.shape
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

        "session_stats":
            session_stats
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

    print()
    print("=" * 100)
    print("STEP245D EXTRACTION SUMMARY")
    print("=" * 100)

    print(
        "X shape:",
        X.shape
    )

    print(
        "SAFE:",
        int(
            np.sum(y == 0)
        )
    )

    print(
        "PRONE:",
        int(
            np.sum(y == 1)
        )
    )

    print(
        "Sessions:",
        len(
            np.unique(
                groups
            )
        )
    )

    print(
        "Fresh TEST2 used: FALSE"
    )

    print(
        "NPZ:",
        npz_path
    )


if __name__ == "__main__":
    main()
