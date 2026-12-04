#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
from ultralytics import YOLO


# =============================================================================
# PATHS
# =============================================================================

V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

DATASET = (
    V3
    / "data"
    / "development_v4"
    / "dataset_v1"
)

FRAME_MANIFEST = (
    DATASET
    / "frame_manifest.csv"
)

LOCALIZER_SELECTION = (
    V3
    / "evidence"
    / "step250b_full_pipeline"
    / "STEP250A_LOCALIZER_SELECTION.json"
)

OUT = (
    V3
    / "evidence"
    / "step250b_full_pipeline"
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

CLASSIFIER_ARTIFACT = Path(
    "/home/pi4/posture_candidate_v2/"
    "models/frozen/"
    "posture_direct_temporal_body8_candidate_v2.joblib"
)


# =============================================================================
# LOCKED SETTINGS
# =============================================================================

BABY_THRESHOLD = 0.001
CORE_THRESHOLD = 0.15

SEQUENCE_LENGTH = 5
POSTURE_THRESHOLD = 0.5

BODY8 = [
    5, 6,
    11, 12,
    13, 14,
    15, 16,
]

CORE = [
    5, 6,
    11, 12,
]

EXPECTED_CLASSIFIER_SHA = (
    "e38f9d99bb743fab97ce3d2bd315230d6"
    "b922219f00d6b565ebeec68b58e36f8"
)


# =============================================================================
# UTILITIES
# =============================================================================

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def require(path):

    if not path.exists():
        raise FileNotFoundError(
            path
        )


def load_json(path):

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
            f"Cannot load {path}"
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


def read_csv(path):

    with path.open(
        encoding="utf-8",
        newline=""
    ) as f:

        return list(
            csv.DictReader(f)
        )


def write_csv(
    path,
    rows
):

    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8",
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


# =============================================================================
# BABY DETECTOR
# =============================================================================

def detect_baby(
    detector,
    frame
):

    result = detector.predict(
        source=frame,
        imgsz=416,
        conf=BABY_THRESHOLD,
        verbose=False,
        device="cpu"
    )[0]

    if (
        result.boxes is None
        or
        len(result.boxes) == 0
    ):

        return (
            None,
            0.0
        )

    confs = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    idx = int(
        np.argmax(
            confs
        )
    )

    bbox = (
        result.boxes.xyxy[idx]
        .detach()
        .cpu()
        .numpy()
    )

    return (
        bbox,
        float(
            confs[idx]
        )
    )


def crop_bbox(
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

    return frame[
        y1:y2,
        x1:x2
    ].copy()


# =============================================================================
# POSE
# =============================================================================

def infer_pose(
    pose_module,
    pose_session,
    image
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
            image,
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


# =============================================================================
# EXACT BODY8 NORMALIZATION
# =============================================================================

def body8_feature(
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
                CORE
            ]
        )
    )

    if (
        core_min
        <
        CORE_THRESHOLD
    ):

        return (
            None,
            core_min,
            "LOW_CORE_CONFIDENCE"
        )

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

        return (
            None,
            core_min,
            "INVALID_TORSO"
        )

    center = (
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

    for joint_id in BODY8:

        point = (
            kp[joint_id]
            -
            center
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

        return (
            None,
            core_min,
            "NONFINITE_FEATURE"
        )

    return (
        feature,
        core_min,
        "VALID"
    )


# =============================================================================
# LOCALIZER C
# =============================================================================

def extract_feature_c(
    detector,
    pose_module,
    pose_session,
    frame
):

    bbox, baby_conf = (
        detect_baby(
            detector,
            frame
        )
    )

    # -----------------------------------------------------------------
    # First: low-threshold Baby V4 crop
    # -----------------------------------------------------------------

    if bbox is not None:

        crop = crop_bbox(
            frame,
            bbox
        )

        if crop.size:

            kp, sc = infer_pose(
                pose_module,
                pose_session,
                crop
            )

            feature, core, reason = (
                body8_feature(
                    kp,
                    sc
                )
            )

            if feature is not None:

                return {
                    "feature":
                        feature,

                    "source":
                        "LOWBOX",

                    "baby_conf":
                        baby_conf,

                    "core_min":
                        core,

                    "reason":
                        "VALID_LOWBOX",
                }

    # -----------------------------------------------------------------
    # Fallback: full frame
    # -----------------------------------------------------------------

    kp, sc = infer_pose(
        pose_module,
        pose_session,
        frame
    )

    feature, core, reason = (
        body8_feature(
            kp,
            sc
        )
    )

    if feature is not None:

        return {
            "feature":
                feature,

            "source":
                "FULLFRAME",

            "baby_conf":
                baby_conf,

            "core_min":
                core,

            "reason":
                "VALID_FULLFRAME",
        }

    return {
        "feature":
            None,

        "source":
            "NONE",

        "baby_conf":
            baby_conf,

        "core_min":
            core,

        "reason":
            reason,
    }


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 112)

    print(
        "STEP250B - CANDIDATE V3 FULL POSTURE PIPELINE DEVELOPMENT EVALUATION"
    )

    print("=" * 112)

    print(
        "Localizer: C"
    )

    print(
        "Classifier: frozen BODY8 LogisticRegression V2"
    )

    print(
        "Posture threshold: 0.5"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print()

    for path in [
        FRAME_MANIFEST,
        LOCALIZER_SELECTION,
        BABY_MODEL,
        POSE_MODEL,
        POSE_HELPER,
        CLASSIFIER_ARTIFACT,
    ]:

        require(
            path
        )

    selection = load_json(
        LOCALIZER_SELECTION
    )

    if (
        selection[
            "selected_localizer"
        ]
        !=
        "C"
    ):

        raise RuntimeError(
            "Localizer C is not selected."
        )

    classifier_hash = sha256(
        CLASSIFIER_ARTIFACT
    )

    if (
        classifier_hash
        !=
        EXPECTED_CLASSIFIER_SHA
    ):

        raise RuntimeError(
            "\nFrozen classifier SHA mismatch.\n"
            f"Expected: {EXPECTED_CLASSIFIER_SHA}\n"
            f"Actual  : {classifier_hash}"
        )

    artifact = joblib.load(
        CLASSIFIER_ARTIFACT
    )

    model = artifact[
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
            POSTURE_THRESHOLD
        )
        >
        1e-12
    ):

        raise RuntimeError(
            "Frozen posture threshold mismatch."
        )

    print(
        "Frozen classifier preflight: PASS"
    )

    print(
        "Loading Baby V4..."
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
        "rtmpose_helper_step250b",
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

    rows = read_csv(
        FRAME_MANIFEST
    )

    rows.sort(
        key=lambda r:
            (
                r[
                    "segment_id"
                ],
                int(
                    r[
                        "sample_index"
                    ]
                )
            )
    )

    grouped = defaultdict(
        list
    )

    print()
    print(
        "Extracting Candidate V3 features..."
    )

    for i, row in enumerate(
        rows,
        start=1
    ):

        frame_path = (
            DATASET
            /
            row[
                "frame_path"
            ]
        )

        frame = cv2.imread(
            str(
                frame_path
            )
        )

        if frame is None:

            raise RuntimeError(
                f"Cannot read {frame_path}"
            )

        result = extract_feature_c(
            detector,
            pose_module,
            pose_session,
            frame
        )

        item = {
            "segment_id":
                row[
                    "segment_id"
                ],

            "label":
                row[
                    "label"
                ],

            "label_id":
                int(
                    row[
                        "label_id"
                    ]
                ),

            "sample_index":
                int(
                    row[
                        "sample_index"
                    ]
                ),

            "feature":
                result[
                    "feature"
                ],

            "source":
                result[
                    "source"
                ],

            "baby_conf":
                result[
                    "baby_conf"
                ],

            "core_min":
                result[
                    "core_min"
                ],

            "reason":
                result[
                    "reason"
                ],
        }

        grouped[
            row[
                "segment_id"
            ]
        ].append(
            item
        )

        if (
            i % 10 == 0
            or
            i == len(rows)
        ):

            print(
                f"[{i:3d}/{len(rows):3d}] "
                f"{row['segment_id']} "
                f"#{row['sample_index']} "
                f"source={result['source']}"
            )

    # =========================================================================
    # TEMPORAL CLASSIFICATION
    # =========================================================================

    window_rows = []
    segment_results = []

    for segment_id in sorted(
        grouped
    ):

        segment = grouped[
            segment_id
        ]

        segment.sort(
            key=lambda x:
                x[
                    "sample_index"
                ]
        )

        label = (
            segment[0][
                "label"
            ]
        )

        y_true = (
            1
            if label == "PRONE"
            else 0
        )

        total_windows = max(
            0,
            len(segment)
            -
            SEQUENCE_LENGTH
            +
            1
        )

        correct = 0
        unknown = 0

        probabilities = []

        for i in range(
            total_windows
        ):

            window = (
                segment[
                    i:
                    i
                    +
                    SEQUENCE_LENGTH
                ]
            )

            if not all(
                item[
                    "feature"
                ]
                is not None
                for item in window
            ):

                prediction = "UNKNOWN"
                p_prone = None
                is_correct = False

                unknown += 1

            else:

                x = np.concatenate(
                    [
                        item[
                            "feature"
                        ]
                        for item in window
                    ]
                ).astype(
                    np.float64
                )

                if x.shape != (
                    120,
                ):

                    raise RuntimeError(
                        f"Unexpected feature shape {x.shape}"
                    )

                p_prone = float(
                    model.predict_proba(
                        x.reshape(
                            1,
                            -1
                        )
                    )[0, 1]
                )

                y_pred = (
                    1
                    if p_prone
                    >=
                    POSTURE_THRESHOLD
                    else 0
                )

                prediction = (
                    "PRONE"
                    if y_pred == 1
                    else "SAFE"
                )

                is_correct = (
                    y_pred
                    ==
                    y_true
                )

                probabilities.append(
                    p_prone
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

                "prediction":
                    prediction,

                "p_prone":
                    (
                        ""
                        if p_prone is None
                        else
                        p_prone
                    ),

                "correct":
                    is_correct,

                "source0":
                    window[0][
                        "source"
                    ],

                "source1":
                    window[1][
                        "source"
                    ],

                "source2":
                    window[2][
                        "source"
                    ],

                "source3":
                    window[3][
                        "source"
                    ],

                "source4":
                    window[4][
                        "source"
                    ],
            })

        accuracy = (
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

        predicted_labels = [
            row[
                "prediction"
            ]
            for row in window_rows
            if row[
                "segment_id"
            ]
            ==
            segment_id
            and
            row[
                "prediction"
            ]
            !=
            "UNKNOWN"
        ]

        safe_votes = sum(
            p == "SAFE"
            for p in predicted_labels
        )

        prone_votes = sum(
            p == "PRONE"
            for p in predicted_labels
        )

        majority = (
            "PRONE"
            if prone_votes > safe_votes
            else "SAFE"
        )

        majority_correct = (
            majority
            ==
            label
        )

        segment_results.append({
            "segment_id":
                segment_id,

            "true_label":
                label,

            "frames":
                len(
                    segment
                ),

            "total_windows":
                total_windows,

            "correct_windows":
                correct,

            "unknown_windows":
                unknown,

            "window_accuracy":
                accuracy,

            "mean_p_prone":
                (
                    ""
                    if mean_p is None
                    else mean_p
                ),

            "safe_votes":
                safe_votes,

            "prone_votes":
                prone_votes,

            "majority_prediction":
                majority,

            "majority_correct":
                majority_correct,
        })

        print(
            f"{segment_id:30s} "
            f"GT={label:5s} "
            f"acc={accuracy:.4f} "
            f"mean_p="
            f"{mean_p if mean_p is not None else 'NA'} "
            f"majority={majority}"
        )

    # =========================================================================
    # GLOBAL METRICS
    # =========================================================================

    safe_windows = [
        r
        for r in window_rows
        if r[
            "true_label"
        ]
        ==
        "SAFE"
    ]

    prone_windows = [
        r
        for r in window_rows
        if r[
            "true_label"
        ]
        ==
        "PRONE"
    ]

    safe_correct = sum(
        bool(
            r[
                "correct"
            ]
        )
        for r in safe_windows
    )

    prone_correct = sum(
        bool(
            r[
                "correct"
            ]
        )
        for r in prone_windows
    )

    safe_recall = (
        safe_correct
        /
        len(
            safe_windows
        )
    )

    prone_recall = (
        prone_correct
        /
        len(
            prone_windows
        )
    )

    balanced_accuracy = (
        safe_recall
        +
        prone_recall
    ) / 2.0

    overall_correct = sum(
        bool(
            r[
                "correct"
            ]
        )
        for r in window_rows
    )

    overall_accuracy = (
        overall_correct
        /
        len(
            window_rows
        )
    )

    tn = fp = fn = tp = unknown_count = 0

    for row in window_rows:

        true = row[
            "true_label"
        ]

        pred = row[
            "prediction"
        ]

        if pred == "UNKNOWN":

            unknown_count += 1
            continue

        if (
            true == "SAFE"
            and
            pred == "SAFE"
        ):
            tn += 1

        elif (
            true == "SAFE"
            and
            pred == "PRONE"
        ):
            fp += 1

        elif (
            true == "PRONE"
            and
            pred == "SAFE"
        ):
            fn += 1

        elif (
            true == "PRONE"
            and
            pred == "PRONE"
        ):
            tp += 1

    worst_segment = min(
        segment_results,
        key=lambda x:
            x[
                "window_accuracy"
            ]
    )

    majority_correct_count = sum(
        bool(
            x[
                "majority_correct"
            ]
        )
        for x in segment_results
    )

    majority_accuracy = (
        majority_correct_count
        /
        len(
            segment_results
        )
    )

    fullframe_frames = sum(
        item[
            "source"
        ]
        ==
        "FULLFRAME"
        for segment in grouped.values()
        for item in segment
    )

    lowbox_frames = sum(
        item[
            "source"
        ]
        ==
        "LOWBOX"
        for segment in grouped.values()
        for item in segment
    )

    # Development-oriented diagnostic, not final acceptance.
    development_promising = (
        balanced_accuracy
        >= 0.80
        and
        safe_recall
        >= 0.75
        and
        prone_recall
        >= 0.75
        and
        majority_accuracy
        >= 0.75
    )

    decision = (
        "PROMISING_FOR_CANDIDATE_V3"
        if development_promising
        else
        "NEEDS_FURTHER_DEVELOPMENT"
    )

    # =========================================================================
    # SAVE
    # =========================================================================

    window_csv = (
        OUT
        /
        "STEP250B_WINDOW_RESULTS.csv"
    )

    segment_csv = (
        OUT
        /
        "STEP250B_SEGMENT_RESULTS.csv"
    )

    write_csv(
        window_csv,
        window_rows
    )

    write_csv(
        segment_csv,
        segment_results
    )

    result = {
        "step":
            "STEP250B",

        "status":
            "FULL_PIPELINE_DEVELOPMENT_EVALUATION_COMPLETE",

        "candidate":
            "POSTURE_CANDIDATE_V3",

        "architecture":
            (
                "Baby V4 >=0.001 -> crop RTMPose -> "
                "BODY8; full-frame RTMPose fallback -> "
                "5-frame BODY8 temporal LogisticRegression"
            ),

        "classifier_sha256":
            classifier_hash,

        "posture_threshold":
            POSTURE_THRESHOLD,

        "metrics": {
            "overall_accuracy":
                overall_accuracy,

            "balanced_accuracy":
                balanced_accuracy,

            "safe_recall":
                safe_recall,

            "prone_recall":
                prone_recall,

            "segment_majority_accuracy":
                majority_accuracy,

            "confusion_matrix":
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

            "unknown_windows":
                unknown_count,

            "worst_segment":
                worst_segment,
        },

        "localizer_sources": {
            "LOWBOX_frames":
                lowbox_frames,

            "FULLFRAME_frames":
                fullframe_frames,
        },

        "segments":
            segment_results,

        "development_decision":
            decision,

        "development_gate": {
            "balanced_accuracy_min":
                0.80,

            "safe_recall_min":
                0.75,

            "prone_recall_min":
                0.75,

            "segment_majority_accuracy_min":
                0.75,
        },

        "fresh_test3_rerun":
            False,

        "infact_test_used":
            False,

        "infact_rest_used":
            False,

        "note":
            (
                "This is a development diagnostic. "
                "Minor curated-label ambiguity is retained. "
                "Independent acceptance requires a future "
                "Fresh TEST4 locked before inference."
            ),
    }

    result_path = (
        OUT
        /
        "STEP250B_RESULT.json"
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
    print("=" * 112)

    print(
        "STEP250B FINAL DEVELOPMENT RESULT"
    )

    print("=" * 112)

    print(
        f"Overall accuracy         : "
        f"{overall_accuracy:.4f}"
    )

    print(
        f"Balanced accuracy        : "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"SAFE recall              : "
        f"{safe_recall:.4f}"
    )

    print(
        f"PRONE recall             : "
        f"{prone_recall:.4f}"
    )

    print(
        f"Segment majority accuracy: "
        f"{majority_accuracy:.4f}"
    )

    print(
        "Confusion matrix:",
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
        "UNKNOWN windows:",
        unknown_count
    )

    print(
        "Worst segment:",
        worst_segment[
            "segment_id"
        ],
        f"{worst_segment['window_accuracy']:.4f}"
    )

    print()

    print(
        "LOWBOX frames   :",
        lowbox_frames
    )

    print(
        "FULLFRAME frames:",
        fullframe_frames
    )

    print()

    print(
        "DEVELOPMENT DECISION:",
        decision
    )

    print()

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print()

    print(
        "RESULT:",
        result_path
    )

    print(
        "WINDOW CSV:",
        window_csv
    )

    print(
        "SEGMENT CSV:",
        segment_csv
    )


if __name__ == "__main__":
    main()
