#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import numpy as np
from ultralytics import YOLO


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(
    "/home/pi4/posture_candidate_v2"
)

TEST3 = (
    ROOT
    / "fresh_test3"
)

OUT = (
    TEST3
    / "evidence"
    / "step247_one_time_evaluation"
)

MODEL = (
    ROOT
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v2.joblib"
)

GT = (
    TEST3
    / "evidence"
    / "step246e_final_gt_lock"
    / "FINAL_TEST3_GT.json"
)

GT_LOCK = (
    TEST3
    / "evidence"
    / "step246e_final_gt_lock"
    / "FINAL_TEST3_GT_LOCK.json"
)

HASH_LOCK = (
    TEST3
    / "evidence"
    / "step246e_final_gt_lock"
    / "FINAL_TEST3_SHA256SUMS.json"
)

POLICY = (
    OUT
    / "STEP247_ACCEPTANCE_POLICY.json"
)

START_LOCK = (
    OUT
    / "TEST3_EVALUATION_STARTED.json"
)

COMPLETE_LOCK = (
    OUT
    / "TEST3_EVALUATION_COMPLETE.json"
)

BABY_MODEL = Path(
    "/home/pi4/baby_monitor_runtime_v1/"
    "models/baby_detector_v4.onnx"
)

POSE_MODEL = Path(
    "/home/pi4/baby_monitor_runtime_v1/"
    "models/rtmpose_m_body17_256x192.onnx"
)

POSE_HELPER = Path(
    "/home/pi4/baby_monitor_runtime_v1/"
    "models/rtmpose_helper.py"
)


EXPECTED_CANDIDATE_SHA = (
    "e38f9d99bb743fab97ce3d2bd315230d6"
    "b922219f00d6b565ebeec68b58e36f8"
)

EXPECTED_BABY_SHA = (
    "8d0437ff61781a7c4db7a22794c3ae966"
    "27c39553bdc74ed4690011e02d187dd"
)

EXPECTED_POSE_SHA = (
    "5c0a4bf67953e6d2ac43ce15e77dc9d5"
    "d354ae18430a47d2c5963a7bc5683e3c"
)


# =============================================================================
# FROZEN CANDIDATE POLICY
# =============================================================================

SAMPLE_HZ = 4.0
SEQUENCE_LENGTH = 5

BABY_THRESHOLD = 0.020
CORE_MIN_THRESHOLD = 0.15

THRESHOLD = 0.5

JOINT_IDS = [
    5, 6,
    11, 12,
    13, 14,
    15, 16,
]

CORE_IDS = [
    5, 6,
    11, 12,
]


# =============================================================================
# UTILITIES
# =============================================================================

def sha256(path: Path) -> str:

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


def require(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            path
        )


def load_json(path: Path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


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
            f"Cannot load module: {path}"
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


# =============================================================================
# EXACT STEP245A PREPROCESSING
# =============================================================================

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
                math.floor(
                    x1
                )
            )
        )
    )

    y1 = max(
        0,
        min(
            h - 1,
            int(
                math.floor(
                    y1
                )
            )
        )
    )

    x2 = max(
        x1 + 1,
        min(
            w,
            int(
                math.ceil(
                    x2
                )
            )
        )
    )

    y2 = max(
        y1 + 1,
        min(
            h,
            int(
                math.ceil(
                    y2
                )
            )
        )
    )

    return frame[
        y1:y2,
        x1:x2
    ].copy()


def detect_baby(
    detector,
    frame
):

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

    confidence = (
        result.boxes.conf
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
        confidence[
            index
        ]
    )

    if score < BABY_THRESHOLD:

        return None, score

    bbox = (
        result.boxes.xyxy[
            index
        ]
        .detach()
        .cpu()
        .numpy()
    )

    return bbox, score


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


def normalize_body8(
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
            sc[
                CORE_IDS
            ]
        )
    )

    if (
        core_min
        <
        CORE_MIN_THRESHOLD
    ):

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

    theta = math.atan2(
        float(
            torso[1]
        ),
        float(
            torso[0]
        )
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

    matrix = np.asarray(
        [
            [c, -s],
            [s,  c],
        ],
        dtype=np.float64
    )

    feature = []

    for joint_id in JOINT_IDS:

        point = (
            kp[
                joint_id
            ]
            -
            trunk_center
        )

        point = (
            matrix
            @ point
        )

        point = (
            point
            /
            torso_length
        )

        feature.extend([
            float(
                point[0]
            ),
            float(
                point[1]
            ),
            float(
                sc[
                    joint_id
                ]
            ),
        ])

    feature = np.asarray(
        feature,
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

        "torso_length":
            torso_length,
    }


def frame_at_time(
    cap,
    sec
):

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        float(sec)
        * 1000.0
    )

    ok, frame = cap.read()

    if not ok:

        return None

    return frame


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 110)

    print(
        "STEP247 - ONE-TIME FRESH TEST3 EVALUATION"
    )

    print("=" * 110)

    # -----------------------------------------------------------------
    # Never silently rerun
    # -----------------------------------------------------------------

    if START_LOCK.exists():

        raise RuntimeError(
            "\nONE-TIME TEST3 EVALUATION HAS ALREADY BEEN STARTED.\n"
            f"Lock: {START_LOCK}\n"
            "Do NOT delete this lock or rerun blindly."
        )

    # -----------------------------------------------------------------
    # Preflight
    # -----------------------------------------------------------------

    required = [
        MODEL,
        GT,
        GT_LOCK,
        HASH_LOCK,
        POLICY,
        BABY_MODEL,
        POSE_MODEL,
        POSE_HELPER,
    ]

    for path in required:
        require(
            path
        )

    gt = load_json(
        GT
    )

    gt_lock = load_json(
        GT_LOCK
    )

    policy = load_json(
        POLICY
    )

    if (
        gt_lock[
            "status"
        ]
        !=
        "READY_FOR_ONE_TIME_EVALUATION"
    ):

        raise RuntimeError(
            "TEST3 GT lock is not ready."
        )

    if (
        gt_lock[
            "candidate"
        ]
        !=
        "POSTURE_DIRECT_TEMPORAL_BODY8_V2"
    ):

        raise RuntimeError(
            "Unexpected candidate."
        )

    if (
        policy[
            "status"
        ]
        !=
        "LOCKED_BEFORE_TEST3_INFERENCE"
    ):

        raise RuntimeError(
            "Acceptance policy not locked."
        )

    # Verify all STEP246E payload hashes.
    locked_hashes = load_json(
        HASH_LOCK
    )

    for path_text, expected in (
        locked_hashes.items()
    ):

        path = Path(
            path_text
        )

        require(
            path
        )

        actual = sha256(
            path
        )

        if actual != expected:

            raise RuntimeError(
                "STEP246E HASH MISMATCH:\n"
                f"{path}\n"
                f"expected={expected}\n"
                f"actual  ={actual}"
            )

    # Verify candidate and upstream models.
    if (
        sha256(
            MODEL
        )
        !=
        EXPECTED_CANDIDATE_SHA
    ):

        raise RuntimeError(
            "Candidate V2 SHA mismatch."
        )

    if (
        sha256(
            BABY_MODEL
        )
        !=
        EXPECTED_BABY_SHA
    ):

        raise RuntimeError(
            "Baby Detector V4 SHA mismatch."
        )

    if (
        sha256(
            POSE_MODEL
        )
        !=
        EXPECTED_POSE_SHA
    ):

        raise RuntimeError(
            "RTMPose SHA mismatch."
        )

    if (
        gt[
            "candidate_v2_inference_performed_before_gt_lock"
        ]
        is not False
    ):

        raise RuntimeError(
            "GT independence failure."
        )

    # -----------------------------------------------------------------
    # Load models BEFORE creating start lock.
    # Loading alone does not inspect TEST3.
    # -----------------------------------------------------------------

    print(
        "Preflight hashes: PASS"
    )

    print(
        "Loading frozen classifier..."
    )

    artifact = joblib.load(
        MODEL
    )

    classifier = artifact[
        "model"
    ]

    artifact_threshold = float(
        artifact[
            "threshold"
        ]
    )

    if (
        abs(
            artifact_threshold
            -
            THRESHOLD
        )
        > 1e-12
    ):

        raise RuntimeError(
            "Frozen classifier threshold mismatch."
        )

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
        "rtmpose_helper_step247",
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

    # -----------------------------------------------------------------
    # ONE-TIME boundary
    # -----------------------------------------------------------------

    started = {
        "step":
            "STEP247",

        "event":
            "ONE_TIME_FRESH_TEST3_EVALUATION_STARTED",

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V2",

        "candidate_model_sha256":
            sha256(
                MODEL
            ),

        "gt_lock_sha256":
            sha256(
                GT_LOCK
            ),

        "acceptance_policy_sha256":
            sha256(
                POLICY
            ),

        "started_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "fresh_test2_used":
            False,
    }

    START_LOCK.write_text(
        json.dumps(
            started,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "================================================================"
    )

    print(
        "ONE-TIME TEST3 INFERENCE STARTED"
    )

    print(
        "================================================================"
    )

    # -----------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------

    sample_rows = []
    window_rows = []
    segment_results = []

    for segment in gt[
        "segments"
    ]:

        segment_id = segment[
            "segment_id"
        ]

        label = segment[
            "binary_label"
        ]

        y_true = (
            1
            if label == "PRONE"
            else 0
        )

        video = Path(
            segment[
                "raw_video"
            ]
        )

        start = float(
            segment[
                "raw_start_sec"
            ]
        )

        end = float(
            segment[
                "raw_end_sec"
            ]
        )

        print()
        print(
            "-" * 110
        )

        print(
            f"{segment_id} "
            f"GT={label} "
            f"{start:.2f}..{end:.2f}s"
        )

        cap = cv2.VideoCapture(
            str(
                video
            )
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Cannot open {video}"
            )

        sample_times = []

        index = 0

        while True:

            t = (
                start
                +
                index
                /
                SAMPLE_HZ
            )

            if t > (
                end
                +
                1e-9
            ):
                break

            sample_times.append(
                t
            )

            index += 1

        samples = []

        for sample_index, t in enumerate(
            sample_times
        ):

            frame = frame_at_time(
                cap,
                t
            )

            if frame is None:

                sample = {
                    "valid":
                        False,

                    "reason":
                        "FRAME_READ_FAILURE",

                    "feature":
                        None,

                    "baby_confidence":
                        0.0,

                    "core_min":
                        None,
                }

            else:

                bbox, baby_conf = (
                    detect_baby(
                        detector,
                        frame
                    )
                )

                if bbox is None:

                    sample = {
                        "valid":
                            False,

                        "reason":
                            "NO_BABY",

                        "feature":
                            None,

                        "baby_confidence":
                            baby_conf,

                        "core_min":
                            None,
                    }

                else:

                    crop = exact_crop(
                        frame,
                        bbox
                    )

                    if crop.size == 0:

                        sample = {
                            "valid":
                                False,

                            "reason":
                                "EMPTY_BABY_CROP",

                            "feature":
                                None,

                            "baby_confidence":
                                baby_conf,

                            "core_min":
                                None,
                        }

                    else:

                        keypoints, scores = (
                            infer_pose(
                                pose_module,
                                pose_session,
                                crop
                            )
                        )

                        feature, meta = (
                            normalize_body8(
                                keypoints,
                                scores
                            )
                        )

                        if feature is None:

                            sample = {
                                "valid":
                                    False,

                                "reason":
                                    meta[
                                        "reason"
                                    ],

                                "feature":
                                    None,

                                "baby_confidence":
                                    baby_conf,

                                "core_min":
                                    meta.get(
                                        "core_min"
                                    ),
                            }

                        else:

                            sample = {
                                "valid":
                                    True,

                                "reason":
                                    "VALID",

                                "feature":
                                    feature,

                                "baby_confidence":
                                    baby_conf,

                                "core_min":
                                    meta[
                                        "core_min"
                                    ],
                            }

            samples.append(
                sample
            )

            sample_rows.append({
                "segment_id":
                    segment_id,

                "true_label":
                    label,

                "sample_index":
                    sample_index,

                "raw_time_sec":
                    t,

                "valid":
                    sample[
                        "valid"
                    ],

                "reason":
                    sample[
                        "reason"
                    ],

                "baby_confidence":
                    sample[
                        "baby_confidence"
                    ],

                "core_min":
                    sample[
                        "core_min"
                    ],
            })

        cap.release()

        # -------------------------------------------------------------
        # Temporal windows
        # -------------------------------------------------------------

        total_windows = max(
            0,
            len(samples)
            -
            SEQUENCE_LENGTH
            +
            1
        )

        correct = 0
        valid_windows = 0

        safe_pred = 0
        prone_pred = 0
        unknown_pred = 0

        probabilities = []

        for i in range(
            total_windows
        ):

            chunk = samples[
                i:
                i
                +
                SEQUENCE_LENGTH
            ]

            start_t = sample_times[
                i
            ]

            end_t = sample_times[
                i
                +
                SEQUENCE_LENGTH
                -
                1
            ]

            if not all(
                item[
                    "valid"
                ]
                for item in chunk
            ):

                prediction = -1
                p_prone = None
                status = "UNKNOWN"

                unknown_pred += 1

            else:

                x = np.concatenate(
                    [
                        item[
                            "feature"
                        ]
                        for item in chunk
                    ]
                ).astype(
                    np.float64
                )

                if x.shape != (
                    120,
                ):

                    raise RuntimeError(
                        f"Unexpected feature shape: {x.shape}"
                    )

                p_prone = float(
                    classifier.predict_proba(
                        x.reshape(
                            1,
                            -1
                        )
                    )[0, 1]
                )

                prediction = (
                    1
                    if p_prone
                    >= THRESHOLD
                    else 0
                )

                status = (
                    "PRONE"
                    if prediction == 1
                    else "SAFE"
                )

                valid_windows += 1

                probabilities.append(
                    p_prone
                )

                if prediction == 0:
                    safe_pred += 1
                else:
                    prone_pred += 1

            is_correct = (
                prediction
                ==
                y_true
            )

            if is_correct:
                correct += 1

            window_rows.append({
                "segment_id":
                    segment_id,

                "true_label":
                    label,

                "window_index":
                    i,

                "window_start_sec":
                    start_t,

                "window_end_sec":
                    end_t,

                "prediction":
                    status,

                "p_prone":
                    (
                        ""
                        if p_prone is None
                        else p_prone
                    ),

                "correct":
                    is_correct,
            })

        coverage = (
            valid_windows
            /
            total_windows
            if total_windows
            else 0.0
        )

        effective_accuracy = (
            correct
            /
            total_windows
            if total_windows
            else 0.0
        )

        mean_p = (
            float(
                np.mean(
                    probabilities
                )
            )
            if probabilities
            else None
        )

        result = {
            "segment_id":
                segment_id,

            "true_label":
                label,

            "sample_count":
                len(samples),

            "total_windows":
                total_windows,

            "valid_windows":
                valid_windows,

            "unknown_windows":
                unknown_pred,

            "coverage":
                coverage,

            "correct_windows":
                correct,

            "effective_accuracy":
                effective_accuracy,

            "safe_predictions":
                safe_pred,

            "prone_predictions":
                prone_pred,

            "mean_p_prone_valid":
                mean_p,
        }

        segment_results.append(
            result
        )

        print(
            f"samples={len(samples)} "
            f"windows={total_windows} "
            f"valid={valid_windows} "
            f"unknown={unknown_pred}"
        )

        print(
            f"coverage={coverage:.4f} "
            f"effective_acc={effective_accuracy:.4f} "
            f"mean_p_prone="
            f"{mean_p if mean_p is not None else 'NA'}"
        )

    # =========================================================================
    # Aggregate metrics
    # =========================================================================

    safe_segments = [
        x
        for x in segment_results
        if x[
            "true_label"
        ] == "SAFE"
    ]

    prone_segments = [
        x
        for x in segment_results
        if x[
            "true_label"
        ] == "PRONE"
    ]

    total_safe = sum(
        x[
            "total_windows"
        ]
        for x in safe_segments
    )

    correct_safe = sum(
        x[
            "correct_windows"
        ]
        for x in safe_segments
    )

    total_prone = sum(
        x[
            "total_windows"
        ]
        for x in prone_segments
    )

    correct_prone = sum(
        x[
            "correct_windows"
        ]
        for x in prone_segments
    )

    safe_recall = (
        correct_safe
        /
        total_safe
        if total_safe
        else 0.0
    )

    prone_recall = (
        correct_prone
        /
        total_prone
        if total_prone
        else 0.0
    )

    effective_ba = (
        safe_recall
        +
        prone_recall
    ) / 2.0

    total_windows = sum(
        x[
            "total_windows"
        ]
        for x in segment_results
    )

    total_valid = sum(
        x[
            "valid_windows"
        ]
        for x in segment_results
    )

    overall_coverage = (
        total_valid
        /
        total_windows
        if total_windows
        else 0.0
    )

    worst_segment = min(
        segment_results,
        key=lambda x:
            x[
                "effective_accuracy"
            ]
    )

    # Valid-only confusion matrix
    tn = fp = fn = tp = unknown_safe = unknown_prone = 0

    for row in window_rows:

        true_label = row[
            "true_label"
        ]

        prediction = row[
            "prediction"
        ]

        if prediction == "UNKNOWN":

            if true_label == "SAFE":
                unknown_safe += 1
            else:
                unknown_prone += 1

            continue

        if (
            true_label == "SAFE"
            and
            prediction == "SAFE"
        ):
            tn += 1

        elif (
            true_label == "SAFE"
            and
            prediction == "PRONE"
        ):
            fp += 1

        elif (
            true_label == "PRONE"
            and
            prediction == "SAFE"
        ):
            fn += 1

        elif (
            true_label == "PRONE"
            and
            prediction == "PRONE"
        ):
            tp += 1

    gate = policy[
        "gate"
    ]

    passed = (
        effective_ba
        >=
        gate[
            "effective_balanced_accuracy_min"
        ]
        and
        safe_recall
        >=
        gate[
            "safe_effective_recall_min"
        ]
        and
        prone_recall
        >=
        gate[
            "prone_effective_recall_min"
        ]
        and
        worst_segment[
            "effective_accuracy"
        ]
        >=
        gate[
            "worst_segment_effective_accuracy_min"
        ]
        and
        overall_coverage
        >=
        gate[
            "sequence_coverage_min"
        ]
    )

    decision = (
        "ACCEPT"
        if passed
        else "REJECT"
    )

    # =========================================================================
    # Save CSVs
    # =========================================================================

    samples_csv = (
        OUT
        / "test3_samples.csv"
    )

    with samples_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                sample_rows[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(
            sample_rows
        )

    windows_csv = (
        OUT
        / "test3_windows.csv"
    )

    with windows_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                window_rows[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(
            window_rows
        )

    result = {
        "step":
            "STEP247",

        "test":
            "FRESH_TEST3",

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V2",

        "decision":
            decision,

        "candidate_model_sha256":
            sha256(
                MODEL
            ),

        "fresh_test2_used":
            False,

        "test3_membership_changed_after_inference":
            False,

        "metrics": {
            "effective_balanced_accuracy":
                effective_ba,

            "safe_effective_recall":
                safe_recall,

            "prone_effective_recall":
                prone_recall,

            "overall_sequence_coverage":
                overall_coverage,

            "worst_segment": {
                "segment_id":
                    worst_segment[
                        "segment_id"
                    ],

                "effective_accuracy":
                    worst_segment[
                        "effective_accuracy"
                    ],
            },

            "valid_only_confusion_matrix":
                [
                    [
                        tn,
                        fp
                    ],
                    [
                        fn,
                        tp
                    ]
                ],

            "unknown_safe_windows":
                unknown_safe,

            "unknown_prone_windows":
                unknown_prone,
        },

        "gate":
            gate,

        "segments":
            segment_results,

        "methodology": {
            "sample_hz":
                SAMPLE_HZ,

            "sequence_length":
                SEQUENCE_LENGTH,

            "threshold":
                THRESHOLD,

            "unknown_counts_as_incorrect":
                True,

            "candidate_modified_after_freeze":
                False,

            "threshold_tuned_on_test3":
                False,

            "one_time_test":
                True,
        },
    }

    result_json = (
        OUT
        / "STEP247_FRESH_TEST3_RESULT.json"
    )

    result_json.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # =========================================================================
    # Completion lock
    # =========================================================================

    complete = {
        "event":
            "ONE_TIME_FRESH_TEST3_EVALUATION_COMPLETE",

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V2",

        "decision":
            decision,

        "result_sha256":
            sha256(
                result_json
            ),

        "samples_sha256":
            sha256(
                samples_csv
            ),

        "windows_sha256":
            sha256(
                windows_csv
            ),

        "completed_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "rerun_for_tuning_allowed":
            False,

        "fresh_test2_used":
            False,
    }

    COMPLETE_LOCK.write_text(
        json.dumps(
            complete,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # =========================================================================
    # Terminal
    # =========================================================================

    print()
    print("=" * 110)

    print(
        "STEP247 FRESH TEST3 FINAL RESULT"
    )

    print("=" * 110)

    print(
        f"Effective Balanced Accuracy : {effective_ba:.4f}"
    )

    print(
        f"SAFE effective recall       : {safe_recall:.4f}"
    )

    print(
        f"PRONE effective recall      : {prone_recall:.4f}"
    )

    print(
        f"Sequence coverage           : {overall_coverage:.4f}"
    )

    print(
        f"Worst segment               : "
        f"{worst_segment['segment_id']} "
        f"({worst_segment['effective_accuracy']:.4f})"
    )

    print()

    print(
        "Valid-only confusion matrix:",
        [
            [
                tn,
                fp
            ],
            [
                fn,
                tp
            ]
        ]
    )

    print(
        "UNKNOWN SAFE windows :",
        unknown_safe
    )

    print(
        "UNKNOWN PRONE windows:",
        unknown_prone
    )

    print()

    print(
        "FINAL DECISION:",
        decision
    )

    print(
        "FRESH TEST2 USED: FALSE"
    )

    print(
        "TEST3 RERUN FOR TUNING: FORBIDDEN"
    )

    print()

    print(
        "RESULT :",
        result_json
    )

    print(
        "WINDOWS:",
        windows_csv
    )

    print(
        "SAMPLES:",
        samples_csv
    )

    print(
        "LOCK   :",
        COMPLETE_LOCK
    )


if __name__ == "__main__":
    main()
