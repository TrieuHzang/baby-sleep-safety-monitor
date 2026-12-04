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

DATASET_LOCK = (
    V3
    / "evidence"
    / "step249e_build_dataset"
    / "STEP249E_DATASET_LOCK.json"
)

QC_LOCK = (
    V3
    / "evidence"
    / "step249f_development_qc"
    / "STEP249F_DEVELOPMENT_QC_LOCK.json"
)

OUT = (
    V3
    / "evidence"
    / "step250a_localizer_benchmark"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

LOWBOX_OVERLAY_DIR = (
    OUT
    / "rescued_by_lowbox"
)

FULLFRAME_OVERLAY_DIR = (
    OUT
    / "rescued_by_fullframe"
)

LOWBOX_OVERLAY_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FULLFRAME_OVERLAY_DIR.mkdir(
    parents=True,
    exist_ok=True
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


# =============================================================================
# FROZEN/DEVELOPMENT SETTINGS
# =============================================================================

BABY_NORMAL_THRESHOLD = 0.020

BABY_LOW_THRESHOLD = 0.001

CORE_THRESHOLD = 0.15

SEQUENCE_LENGTH = 5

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


EXPECTED_BABY_SHA256 = (
    "8d0437ff61781a7c4db7a22794c3ae966"
    "27c39553bdc74ed4690011e02d187dd"
)

EXPECTED_POSE_SHA256 = (
    "5c0a4bf67953e6d2ac43ce15e77dc9d5"
    "d354ae18430a47d2c5963a7bc5683e3c"
)


# =============================================================================
# UTILS
# =============================================================================

def sha256(path: Path):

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


def read_csv(path: Path):

    with path.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as f:

        return list(
            csv.DictReader(f)
        )


def save_csv(
    path: Path,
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


def load_module(
    name,
    path
):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    if (
        spec is None
        or
        spec.loader is None
    ):

        raise RuntimeError(
            f"Cannot load {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


# =============================================================================
# BABY DETECTOR
# =============================================================================

def detect_low_threshold(
    detector,
    frame
):

    result = detector.predict(
        source=frame,
        imgsz=416,
        conf=BABY_LOW_THRESHOLD,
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

    confidence = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    idx = int(
        np.argmax(
            confidence
        )
    )

    bbox = (
        result.boxes.xyxy[idx]
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32
        )
    )

    score = float(
        confidence[idx]
    )

    return (
        bbox,
        score
    )


def crop_from_bbox(
    frame,
    bbox
):

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = [
        float(x)
        for x in bbox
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

    crop = frame[
        y1:y2,
        x1:x2
    ].copy()

    return (
        crop,
        (
            x1,
            y1,
            x2,
            y2
        )
    )


# =============================================================================
# RTMPOSE
# =============================================================================

def infer_pose(
    pose_module,
    pose_session,
    image
):

    input_shape = (
        pose_session
        .get_inputs()[0]
        .shape
    )

    model_h = int(
        input_shape[2]
    )

    model_w = int(
        input_shape[3]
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

    output = pose_module.inference(
        pose_session,
        tensor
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
# SAME BODY8 QUALITY LOGIC AS V2
# =============================================================================

def validate_body8(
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

        return {
            "valid":
                False,

            "reason":
                "LOW_CORE_CONFIDENCE",

            "core_min":
                core_min,

            "feature":
                None,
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

        return {
            "valid":
                False,

            "reason":
                "INVALID_TORSO",

            "core_min":
                core_min,

            "feature":
                None,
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
            [s,  c]
        ],
        dtype=np.float64
    )

    feature = []

    for joint_id in BODY8:

        point = (
            kp[joint_id]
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
                sc[joint_id]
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

        return {
            "valid":
                False,

            "reason":
                "NONFINITE_BODY8",

            "core_min":
                core_min,

            "feature":
                None,
        }

    return {
        "valid":
            True,

        "reason":
            "VALID",

        "core_min":
            core_min,

        "torso_length":
            torso_length,

        "feature":
            feature,
    }


# =============================================================================
# VISUAL AUDIT OVERLAYS
# =============================================================================

def draw_pose(
    frame,
    keypoints,
    scores,
    offset_x=0,
    offset_y=0,
    bbox=None,
    text=""
):

    out = frame.copy()

    if bbox is not None:

        x1, y1, x2, y2 = [
            int(x)
            for x in bbox
        ]

        cv2.rectangle(
            out,
            (
                x1,
                y1
            ),
            (
                x2,
                y2
            ),
            (
                255,
                255,
                255
            ),
            2
        )

    for joint_id in BODY8:

        if (
            float(
                scores[
                    joint_id
                ]
            )
            <
            0.05
        ):
            continue

        x = int(
            keypoints[
                joint_id
            ][0]
            +
            offset_x
        )

        y = int(
            keypoints[
                joint_id
            ][1]
            +
            offset_y
        )

        cv2.circle(
            out,
            (
                x,
                y
            ),
            6,
            (
                0,
                255,
                255
            ),
            -1
        )

    header_h = 60

    header = np.zeros(
        (
            header_h,
            out.shape[1],
            3
        ),
        dtype=np.uint8
    )

    cv2.putText(
        header,
        text,
        (
            8,
            38
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (
            255,
            255,
            255
        ),
        1,
        cv2.LINE_AA
    )

    return np.vstack(
        [
            header,
            out
        ]
    )


# =============================================================================
# BENCHMARK METRICS
# =============================================================================

def sequence_coverage(
    rows,
    key
):

    grouped = defaultdict(
        list
    )

    for row in rows:

        grouped[
            row[
                "segment_id"
            ]
        ].append(
            row
        )

    results = []

    for segment_id, segment_rows in (
        grouped.items()
    ):

        segment_rows.sort(
            key=lambda x:
                int(
                    x[
                        "sample_index"
                    ]
                )
        )

        n = len(
            segment_rows
        )

        total_windows = max(
            0,
            n
            -
            SEQUENCE_LENGTH
            +
            1
        )

        valid_windows = 0

        for i in range(
            total_windows
        ):

            window = (
                segment_rows[
                    i:
                    i
                    +
                    SEQUENCE_LENGTH
                ]
            )

            if all(
                bool(
                    x[key]
                )
                for x in window
            ):

                valid_windows += 1

        coverage = (
            valid_windows
            /
            total_windows
            if total_windows
            else 0.0
        )

        results.append({
            "segment_id":
                segment_id,

            "label":
                segment_rows[0][
                    "label"
                ],

            "frames":
                n,

            "total_windows":
                total_windows,

            "valid_windows":
                valid_windows,

            "sequence_coverage":
                coverage,
        })

    return results


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 115)

    print(
        "STEP250A - DEVELOPMENT V4 LOCALIZER A/B/C BENCHMARK"
    )

    print("=" * 115)

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print(
        "Posture classifier used: FALSE"
    )

    print()

    for path in [
        DATASET,
        FRAME_MANIFEST,
        DATASET_LOCK,
        QC_LOCK,
        BABY_MODEL,
        POSE_MODEL,
        POSE_HELPER,
    ]:

        require(
            path
        )

    dataset_lock = load_json(
        DATASET_LOCK
    )

    qc_lock = load_json(
        QC_LOCK
    )

    if (
        dataset_lock[
            "status"
        ]
        !=
        "DEVELOPMENT_V4_DATASET_BUILT"
    ):

        raise RuntimeError(
            "STEP249E dataset lock invalid."
        )

    if (
        qc_lock[
            "status"
        ]
        !=
        "ACCEPTED_FOR_DEVELOPMENT_BENCHMARK"
    ):

        raise RuntimeError(
            "STEP249F QC lock invalid."
        )

    # Verify dataset manifest.
    actual_frame_manifest_hash = (
        sha256(
            FRAME_MANIFEST
        )
    )

    if (
        actual_frame_manifest_hash
        !=
        dataset_lock[
            "frame_manifest_sha256"
        ]
    ):

        raise RuntimeError(
            "frame_manifest.csv SHA256 mismatch."
        )

    # Verify upstream model identity.
    baby_hash = sha256(
        BABY_MODEL
    )

    pose_hash = sha256(
        POSE_MODEL
    )

    if (
        baby_hash
        !=
        EXPECTED_BABY_SHA256
    ):

        raise RuntimeError(
            "\nBaby Detector V4 SHA mismatch.\n"
            f"Actual: {baby_hash}"
        )

    if (
        pose_hash
        !=
        EXPECTED_POSE_SHA256
    ):

        raise RuntimeError(
            "\nRTMPose SHA mismatch.\n"
            f"Actual: {pose_hash}"
        )

    print(
        "Dataset/model preflight: PASS"
    )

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
        "rtmpose_helper_step250a",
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

    results = []

    lowbox_rescue_count = 0
    fullframe_rescue_count = 0

    print()
    print(
        f"Frames to benchmark: {len(rows)}"
    )

    print()

    for number, row in enumerate(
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

        require(
            frame_path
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

        (
            bbox,
            baby_conf
        ) = detect_low_threshold(
            detector,
            frame
        )

        low_pose_valid = False
        low_pose_reason = (
            "NO_PROPOSAL"
        )
        low_core = None

        low_keypoints = None
        low_scores = None
        crop_bounds = None

        # -------------------------------------------------------------
        # One low-threshold detector result supports both A and B.
        # -------------------------------------------------------------

        if bbox is not None:

            (
                crop,
                crop_bounds
            ) = crop_from_bbox(
                frame,
                bbox
            )

            if crop.size > 0:

                (
                    low_keypoints,
                    low_scores
                ) = infer_pose(
                    pose_module,
                    pose_session,
                    crop
                )

                low_quality = (
                    validate_body8(
                        low_keypoints,
                        low_scores
                    )
                )

                low_pose_valid = bool(
                    low_quality[
                        "valid"
                    ]
                )

                low_pose_reason = (
                    low_quality[
                        "reason"
                    ]
                )

                low_core = float(
                    low_quality[
                        "core_min"
                    ]
                )

        # -------------------------------------------------------------
        # METHOD A
        # -------------------------------------------------------------

        if (
            bbox is None
            or
            baby_conf
            <
            BABY_NORMAL_THRESHOLD
        ):

            a_valid = False
            a_reason = (
                "NO_BABY_GE_0.020"
            )

        elif not low_pose_valid:

            a_valid = False
            a_reason = (
                low_pose_reason
            )

        else:

            a_valid = True
            a_reason = "VALID"

        # -------------------------------------------------------------
        # METHOD B
        # -------------------------------------------------------------

        if bbox is None:

            b_valid = False
            b_reason = (
                "NO_PROPOSAL_GE_0.001"
            )

        elif not low_pose_valid:

            b_valid = False
            b_reason = (
                low_pose_reason
            )

        else:

            b_valid = True
            b_reason = "VALID"

        # -------------------------------------------------------------
        # Save B-only rescue overlays
        # -------------------------------------------------------------

        if (
            b_valid
            and
            not a_valid
            and
            low_keypoints is not None
            and
            crop_bounds is not None
        ):

            lowbox_rescue_count += 1

            x1, y1, x2, y2 = (
                crop_bounds
            )

            overlay = draw_pose(
                frame,
                low_keypoints,
                low_scores,
                offset_x=x1,
                offset_y=y1,
                bbox=crop_bounds,
                text=(
                    f"B rescue | "
                    f"{row['segment_id']} "
                    f"#{row['sample_index']} "
                    f"conf={baby_conf:.4f} "
                    f"core={low_core:.3f}"
                )
            )

            cv2.imwrite(
                str(
                    LOWBOX_OVERLAY_DIR
                    /
                    (
                        f"{row['segment_id']}_"
                        f"{int(row['sample_index']):03d}.jpg"
                    )
                ),
                overlay
            )

        # -------------------------------------------------------------
        # METHOD C
        #
        # Use B first.
        # Full-frame RTMPose only when B fails.
        # -------------------------------------------------------------

        full_pose_run = False
        full_pose_valid = False
        full_pose_reason = ""
        full_core = None

        if b_valid:

            c_valid = True
            c_reason = "VALID_LOWBOX"
            c_source = "LOWBOX"

        else:

            full_pose_run = True

            (
                full_keypoints,
                full_scores
            ) = infer_pose(
                pose_module,
                pose_session,
                frame
            )

            full_quality = (
                validate_body8(
                    full_keypoints,
                    full_scores
                )
            )

            full_pose_valid = bool(
                full_quality[
                    "valid"
                ]
            )

            full_pose_reason = (
                full_quality[
                    "reason"
                ]
            )

            full_core = float(
                full_quality[
                    "core_min"
                ]
            )

            if full_pose_valid:

                c_valid = True
                c_reason = (
                    "VALID_FULLFRAME_FALLBACK"
                )
                c_source = (
                    "FULLFRAME"
                )

                fullframe_rescue_count += 1

                overlay = draw_pose(
                    frame,
                    full_keypoints,
                    full_scores,
                    text=(
                        f"C fullframe rescue | "
                        f"{row['segment_id']} "
                        f"#{row['sample_index']} "
                        f"baby={baby_conf:.4f} "
                        f"core={full_core:.3f}"
                    )
                )

                cv2.imwrite(
                    str(
                        FULLFRAME_OVERLAY_DIR
                        /
                        (
                            f"{row['segment_id']}_"
                            f"{int(row['sample_index']):03d}.jpg"
                        )
                    ),
                    overlay
                )

            else:

                c_valid = False
                c_reason = (
                    full_pose_reason
                )
                c_source = "NONE"

        result = {
            "frame_id":
                row[
                    "frame_id"
                ],

            "video_id":
                int(
                    row[
                        "video_id"
                    ]
                ),

            "segment_id":
                row[
                    "segment_id"
                ],

            "label":
                row[
                    "label"
                ],

            "sample_index":
                int(
                    row[
                        "sample_index"
                    ]
                ),

            "baby_confidence":
                baby_conf,

            "proposal_present":
                bbox is not None,

            "low_pose_valid":
                low_pose_valid,

            "low_pose_reason":
                low_pose_reason,

            "low_core_min":
                (
                    ""
                    if low_core is None
                    else low_core
                ),

            "A_valid":
                a_valid,

            "A_reason":
                a_reason,

            "B_valid":
                b_valid,

            "B_reason":
                b_reason,

            "full_pose_run":
                full_pose_run,

            "full_pose_valid":
                full_pose_valid,

            "full_pose_reason":
                full_pose_reason,

            "full_core_min":
                (
                    ""
                    if full_core is None
                    else full_core
                ),

            "C_valid":
                c_valid,

            "C_reason":
                c_reason,

            "C_source":
                c_source,
        }

        results.append(
            result
        )

        if (
            number % 10 == 0
            or
            number == len(rows)
        ):

            print(
                f"[{number:3d}/{len(rows):3d}] "
                f"{row['segment_id']} "
                f"#{row['sample_index']} "
                f"baby={baby_conf:.4f} "
                f"A={int(a_valid)} "
                f"B={int(b_valid)} "
                f"C={int(c_valid)}"
            )

    # =========================================================================
    # FRAME COVERAGE
    # =========================================================================

    methods = {
        "A":
            "A_valid",

        "B":
            "B_valid",

        "C":
            "C_valid",
    }

    summary = {}

    for method, key in (
        methods.items()
    ):

        valid_frames = sum(
            bool(
                row[key]
            )
            for row in results
        )

        frame_coverage = (
            valid_frames
            /
            len(results)
        )

        segment_results = (
            sequence_coverage(
                results,
                key
            )
        )

        total_windows = sum(
            r[
                "total_windows"
            ]
            for r in segment_results
        )

        valid_windows = sum(
            r[
                "valid_windows"
            ]
            for r in segment_results
        )

        seq_coverage = (
            valid_windows
            /
            total_windows
            if total_windows
            else 0.0
        )

        worst = min(
            segment_results,
            key=lambda x:
                x[
                    "sequence_coverage"
                ]
        )

        safe_segments = [
            x
            for x in segment_results
            if x[
                "label"
            ]
            ==
            "SAFE"
        ]

        prone_segments = [
            x
            for x in segment_results
            if x[
                "label"
            ]
            ==
            "PRONE"
        ]

        safe_total = sum(
            x[
                "total_windows"
            ]
            for x in safe_segments
        )

        safe_valid = sum(
            x[
                "valid_windows"
            ]
            for x in safe_segments
        )

        prone_total = sum(
            x[
                "total_windows"
            ]
            for x in prone_segments
        )

        prone_valid = sum(
            x[
                "valid_windows"
            ]
            for x in prone_segments
        )

        summary[
            method
        ] = {
            "valid_frames":
                valid_frames,

            "total_frames":
                len(results),

            "frame_coverage":
                frame_coverage,

            "valid_sequences":
                valid_windows,

            "total_sequences":
                total_windows,

            "sequence_coverage":
                seq_coverage,

            "safe_sequence_coverage":
                (
                    safe_valid
                    /
                    safe_total
                    if safe_total
                    else 0.0
                ),

            "prone_sequence_coverage":
                (
                    prone_valid
                    /
                    prone_total
                    if prone_total
                    else 0.0
                ),

            "worst_segment":
                worst,

            "segments":
                segment_results,
        }

    best_method = max(
        summary,
        key=lambda m:
            summary[m][
                "sequence_coverage"
            ]
    )

    # =========================================================================
    # SAVE
    # =========================================================================

    frame_csv = (
        OUT
        / "frame_results.csv"
    )

    save_csv(
        frame_csv,
        results
    )

    segment_rows = []

    for method in [
        "A",
        "B",
        "C"
    ]:

        for segment in (
            summary[
                method
            ][
                "segments"
            ]
        ):

            segment_rows.append({
                "method":
                    method,

                **segment,
            })

    segment_csv = (
        OUT
        / "segment_results.csv"
    )

    save_csv(
        segment_csv,
        segment_rows
    )

    output = {
        "step":
            "STEP250A",

        "status":
            "DEVELOPMENT_LOCALIZER_BENCHMARK_COMPLETE",

        "dataset":
            "DEVELOPMENT_V4_CURATED_V1",

        "methods": {
            "A":
                (
                    "Baby V4 >=0.020 "
                    "+ crop RTMPose"
                ),

            "B":
                (
                    "Baby V4 >=0.001 "
                    "+ crop RTMPose "
                    "+ BODY8 quality gate"
                ),

            "C":
                (
                    "Method B + full-frame "
                    "RTMPose fallback when B fails"
                ),
        },

        "body8_core_threshold":
            CORE_THRESHOLD,

        "summary":
            summary,

        "lowbox_rescued_frames":
            lowbox_rescue_count,

        "fullframe_rescued_frames":
            fullframe_rescue_count,

        "highest_sequence_coverage_method":
            best_method,

        "posture_classifier_used":
            False,

        "fresh_test3_rerun":
            False,

        "infact_test_used":
            False,

        "infact_rest_used":
            False,

        "note":
            (
                "Highest coverage alone does not freeze "
                "the final localizer. Rescue overlays must "
                "be visually checked before Candidate V3 "
                "architecture is locked."
            ),
    }

    result_json = (
        OUT
        / "STEP250A_RESULT.json"
    )

    result_json.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # =========================================================================
    # TERMINAL OUTPUT
    # =========================================================================

    print()
    print("=" * 115)

    print(
        "STEP250A RESULT"
    )

    print("=" * 115)

    for method in [
        "A",
        "B",
        "C"
    ]:

        s = summary[
            method
        ]

        print()
        print(
            f"METHOD {method}"
        )

        print(
            f"  frame coverage    : "
            f"{s['frame_coverage']:.4f} "
            f"({s['valid_frames']}/"
            f"{s['total_frames']})"
        )

        print(
            f"  sequence coverage : "
            f"{s['sequence_coverage']:.4f} "
            f"({s['valid_sequences']}/"
            f"{s['total_sequences']})"
        )

        print(
            f"  SAFE seq coverage : "
            f"{s['safe_sequence_coverage']:.4f}"
        )

        print(
            f"  PRONE seq coverage: "
            f"{s['prone_sequence_coverage']:.4f}"
        )

        print(
            f"  worst segment     : "
            f"{s['worst_segment']['segment_id']} "
            f"="
            f"{s['worst_segment']['sequence_coverage']:.4f}"
        )

    print()
    print(
        "B rescued over A:",
        lowbox_rescue_count,
        "frames"
    )

    print(
        "C full-frame rescued:",
        fullframe_rescue_count,
        "frames"
    )

    print()

    print(
        "HIGHEST SEQUENCE COVERAGE:",
        best_method
    )

    print()

    print(
        "Posture classifier used: FALSE"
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

    print(
        "RESULT:",
        result_json
    )

    print(
        "FRAME CSV:",
        frame_csv
    )

    print(
        "SEGMENT CSV:",
        segment_csv
    )

    print(
        "LOWBOX AUDIT:",
        LOWBOX_OVERLAY_DIR
    )

    print(
        "FULLFRAME AUDIT:",
        FULLFRAME_OVERLAY_DIR
    )


if __name__ == "__main__":
    main()
