#!/usr/bin/env python3

from pathlib import Path
import importlib.util
import math

import cv2
import numpy as np


ROOT = Path(
    "/home/pi4/real_baby_fix_v1"
)

DATASET = Path(
    "/home/pi4/real_baby_validation_v2/"
    "data/real_infant_posture_v4"
)

WORKER = Path(
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "runtime/vision_v2_2_dual_view.py"
)

STEP238B_OVERLAYS = (
    ROOT
    / "results"
    / "step238b_geometry_audit"
    / "overlays"
)

OUT = (
    ROOT
    / "results"
    / "step238c_canonical_pilot_v3"
)

CROP_DIR = (
    OUT
    / "crops"
)

PAIR_DIR = (
    OUT
    / "pairs"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

CROP_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

PAIR_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# COCO BODY17
NOSE = 0
LEFT_EAR = 3
RIGHT_EAR = 4

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

LEFT_HIP = 11
RIGHT_HIP = 12


def load_module(name, path):

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path,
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


def infer_pose(
    image,
    runtime,
):

    pose_module = (
        runtime["pose_module"]
    )

    pose_session = (
        runtime["pose_session"]
    )

    pose_w = int(
        runtime["pose_w"]
    )

    pose_h = int(
        runtime["pose_h"]
    )

    (
        pose_input,
        center,
        scale,
    ) = pose_module.preprocess(
        image,
        (
            pose_w,
            pose_h,
        ),
    )

    outputs = (
        pose_module.inference(
            pose_session,
            pose_input,
        )
    )

    (
        keypoints,
        scores,
    ) = pose_module.postprocess(
        outputs,
        (
            pose_w,
            pose_h,
        ),
        center,
        scale,
    )

    return (
        np.asarray(
            keypoints[0],
            dtype=np.float32,
        ),
        np.asarray(
            scores[0],
            dtype=np.float32,
        ),
    )


def point_valid(
    point,
    score,
    min_score=0.15,
):

    point = np.asarray(
        point,
        dtype=np.float64,
    )

    return (
        score >= min_score
        and
        point.shape == (2,)
        and
        np.all(np.isfinite(point))
    )


def mean_valid_points(
    keypoints,
    scores,
    ids,
    min_score=0.15,
):

    points = []

    weights = []

    for idx in ids:

        if point_valid(
            keypoints[idx],
            scores[idx],
            min_score,
        ):

            points.append(
                keypoints[idx]
            )

            weights.append(
                max(
                    float(scores[idx]),
                    0.05,
                )
            )

    if not points:
        return None

    points = np.asarray(
        points,
        dtype=np.float32,
    )

    weights = np.asarray(
        weights,
        dtype=np.float32,
    )

    return np.average(
        points,
        axis=0,
        weights=weights,
    )


def estimate_geometry(
    keypoints,
    scores,
):

    shoulder = mean_valid_points(
        keypoints,
        scores,
        [
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
        ],
        min_score=0.15,
    )

    hip = mean_valid_points(
        keypoints,
        scores,
        [
            LEFT_HIP,
            RIGHT_HIP,
        ],
        min_score=0.15,
    )

    head = mean_valid_points(
        keypoints,
        scores,
        [
            NOSE,
            LEFT_EAR,
            RIGHT_EAR,
        ],
        min_score=0.20,
    )

    # --------------------------------------------------------
    # Preferred geometry:
    # hip -> shoulder points toward the head.
    # --------------------------------------------------------

    if (
        shoulder is not None
        and
        hip is not None
    ):

        axis = (
            shoulder
            - hip
        )

        length = float(
            np.linalg.norm(
                axis
            )
        )

        if length >= 10.0:

            return {
                "method":
                    "SHOULDER_HIP",

                "shoulder":
                    shoulder,

                "hip":
                    hip,

                "head":
                    head,

                "axis":
                    axis,

                "torso_length":
                    length,
            }

    # --------------------------------------------------------
    # Fallback:
    # shoulder -> head gives the same headward direction.
    # Extrapolate torso length using shoulder width.
    # --------------------------------------------------------

    if (
        shoulder is not None
        and
        head is not None
    ):

        headward = (
            head
            - shoulder
        )

        head_dist = float(
            np.linalg.norm(
                headward
            )
        )

        if head_dist >= 5.0:

            ls = keypoints[
                LEFT_SHOULDER
            ]

            rs = keypoints[
                RIGHT_SHOULDER
            ]

            shoulder_width = float(
                np.linalg.norm(
                    ls - rs
                )
            )

            estimated_torso = max(
                1.6 * shoulder_width,
                2.2 * head_dist,
                20.0,
            )

            unit = (
                headward
                / head_dist
            )

            pseudo_hip = (
                shoulder
                - unit
                * estimated_torso
            )

            return {
                "method":
                    "HEAD_SHOULDER_FALLBACK",

                "shoulder":
                    shoulder,

                "hip":
                    pseudo_hip,

                "head":
                    head,

                "axis":
                    shoulder
                    - pseudo_hip,

                "torso_length":
                    estimated_torso,
            }

    return None


def transform_point(
    matrix,
    point,
):

    p = np.array(
        [
            point[0],
            point[1],
            1.0,
        ],
        dtype=np.float32,
    )

    return (
        matrix
        @ p
    )


def canonical_crop(
    image,
    keypoints,
    scores,
):

    geometry = estimate_geometry(
        keypoints,
        scores,
    )

    if geometry is None:

        return (
            None,
            None,
            "FAILED",
        )

    # ========================================================
    # POSTURE POLICY
    # Only true shoulder + hip geometry is accepted.
    #
    # Head-shoulder fallback will be reserved for FACE ROI,
    # not SAFE/PRONE classification.
    # ========================================================

    if (
        geometry["method"]
        != "SHOULDER_HIP"
    ):

        return (
            None,
            {
                "method":
                    geometry["method"],
            },
            "SKIP_NO_HIP",
        )

    shoulder = np.asarray(
        geometry[
            "shoulder"
        ],
        dtype=np.float32,
    )

    hip = np.asarray(
        geometry[
            "hip"
        ],
        dtype=np.float32,
    )

    axis = np.asarray(
        geometry[
            "axis"
        ],
        dtype=np.float32,
    )

    torso_length = float(
        geometry[
            "torso_length"
        ]
    )

    h, w = image.shape[:2]

    # ========================================================
    # GEOMETRY CHECK
    # ========================================================

    def inside(point):

        return (
            0.0
            <= float(point[0])
            < float(w)
            and
            0.0
            <= float(point[1])
            < float(h)
        )

    if (
        not inside(shoulder)
        or
        not inside(hip)
    ):

        return (
            None,
            {
                "method":
                    geometry["method"],
            },
            "SKIP_OUTSIDE",
        )

    if (
        not np.isfinite(
            torso_length
        )
        or
        torso_length < 10.0
    ):

        return (
            None,
            None,
            "SKIP_BAD_GEOMETRY",
        )

    # ========================================================
    # BODY AXIS ROTATION
    #
    # axis = hip -> shoulder.
    # Canonical result:
    # head/shoulder above hip.
    # ========================================================

    theta = math.degrees(
        math.atan2(
            float(axis[1]),
            float(axis[0]),
        )
    )

    rotation_angle = (
        theta
        + 90.0
    )

    center = (
        shoulder
        + hip
    ) / 2.0

    # ========================================================
    # NEUTRAL PADDING
    #
    # V1:
    # black padding -> black-triangle shortcut.
    #
    # V2:
    # reflection -> duplicate face/body shortcut.
    #
    # V3:
    # one neutral colour estimated from the current image.
    # ========================================================

    median_bgr = np.median(
        image.reshape(
            -1,
            3,
        ),
        axis=0,
    )

    border_value = tuple(
        int(
            round(
                float(v)
            )
        )
        for v in median_bgr
    )

    pad = int(
        max(
            h,
            w,
            torso_length
            * 1.5,
        )
    )

    padded = cv2.copyMakeBorder(
        image,
        pad,
        pad,
        pad,
        pad,
        cv2.BORDER_CONSTANT,
        value=border_value,
    )

    center_pad = (
        float(
            center[0]
            + pad
        ),
        float(
            center[1]
            + pad
        ),
    )

    # ========================================================
    # FIRST ROTATION
    # ========================================================

    matrix = (
        cv2.getRotationMatrix2D(
            center_pad,
            rotation_angle,
            1.0,
        )
    )

    rotated = cv2.warpAffine(
        padded,
        matrix,
        (
            padded.shape[1],
            padded.shape[0],
        ),
        flags=cv2.INTER_LINEAR,
        borderMode=(
            cv2.BORDER_CONSTANT
        ),
        borderValue=border_value,
    )

    shoulder_pad = (
        shoulder
        + np.asarray(
            [
                pad,
                pad,
            ],
            dtype=np.float32,
        )
    )

    hip_pad = (
        hip
        + np.asarray(
            [
                pad,
                pad,
            ],
            dtype=np.float32,
        )
    )

    shoulder_r = transform_point(
        matrix,
        shoulder_pad,
    )

    hip_r = transform_point(
        matrix,
        hip_pad,
    )

    # ========================================================
    # ORIENTATION SAFETY
    #
    # Shoulder must be above hip.
    # Otherwise rotate 180 degrees.
    # ========================================================

    if (
        shoulder_r[1]
        >
        hip_r[1]
    ):

        rotation_angle += (
            180.0
        )

        matrix = (
            cv2.getRotationMatrix2D(
                center_pad,
                rotation_angle,
                1.0,
            )
        )

        rotated = cv2.warpAffine(
            padded,
            matrix,
            (
                padded.shape[1],
                padded.shape[0],
            ),
            flags=cv2.INTER_LINEAR,
            borderMode=(
                cv2.BORDER_CONSTANT
            ),
            borderValue=border_value,
        )

        shoulder_r = transform_point(
            matrix,
            shoulder_pad,
        )

        hip_r = transform_point(
            matrix,
            hip_pad,
        )

    # ========================================================
    # CANONICAL HEAD + TORSO CROP
    # ========================================================

    body_x = float(
        (
            shoulder_r[0]
            + hip_r[0]
        )
        / 2.0
    )

    shoulder_y = float(
        shoulder_r[1]
    )

    hip_y = float(
        hip_r[1]
    )

    ls = np.asarray(
        keypoints[
            LEFT_SHOULDER
        ],
        dtype=np.float32,
    )

    rs = np.asarray(
        keypoints[
            RIGHT_SHOULDER
        ],
        dtype=np.float32,
    )

    shoulder_width = float(
        np.linalg.norm(
            ls - rs
        )
    )

    crop_width = max(
        2.20
        * shoulder_width,

        1.35
        * torso_length,

        80.0,
    )

    # Enough room above shoulders
    # to preserve full head.
    top = (
        shoulder_y
        -
        0.95
        * torso_length
    )

    # Small amount below hips,
    # but avoid excessive legs/background.
    bottom = (
        hip_y
        +
        0.20
        * torso_length
    )

    left = (
        body_x
        -
        crop_width
        / 2.0
    )

    right = (
        body_x
        +
        crop_width
        / 2.0
    )

    x1 = max(
        0,
        int(
            math.floor(
                left
            )
        ),
    )

    y1 = max(
        0,
        int(
            math.floor(
                top
            )
        ),
    )

    x2 = min(
        rotated.shape[1],
        int(
            math.ceil(
                right
            )
        ),
    )

    y2 = min(
        rotated.shape[0],
        int(
            math.ceil(
                bottom
            )
        ),
    )

    if (
        x2 <= x1
        or
        y2 <= y1
    ):

        return (
            None,
            None,
            "FAILED",
        )

    crop = (
        rotated[
            y1:y2,
            x1:x2
        ]
        .copy()
    )

    if crop.size == 0:

        return (
            None,
            None,
            "FAILED",
        )

    canonical = cv2.resize(
        crop,
        (
            224,
            224,
        ),
        interpolation=(
            cv2.INTER_LINEAR
        ),
    )

    info = {
        "method":
            geometry["method"],

        "rotation_angle":
            float(
                rotation_angle
            ),

        "torso_length":
            torso_length,

        "shoulder_width":
            shoulder_width,

        "crop_width":
            crop_width,

        "border_b":
            border_value[0],

        "border_g":
            border_value[1],

        "border_r":
            border_value[2],
    }

    return (
        canonical,
        info,
        "OK",
    )


def resolve_source_from_overlay(
    overlay_path,
):

    name = (
        overlay_path.stem
    )

    label = (
        "prone"
        if name.startswith(
            "PRONE_"
        )
        else "safe"
    )

    # Overlay names are:
    # LABEL_session_originalstem
    #
    # Search development tree using final stem.
    all_candidates = list(
        (
            DATASET
            / label
        ).glob(
            "*/*.jpg"
        )
    )

    for source in all_candidates:

        if (
            source.stem
            in name
        ):
            return source

    return None


def make_pair(
    original,
    canonical,
    title,
    method,
):

    canvas_h = 320

    left = original.copy()

    scale = min(
        500 / left.shape[1],
        260 / left.shape[0],
    )

    left = cv2.resize(
        left,
        (
            int(
                left.shape[1]
                * scale
            ),
            int(
                left.shape[0]
                * scale
            ),
        ),
    )

    left_canvas = np.zeros(
        (
            canvas_h,
            520,
            3,
        ),
        dtype=np.uint8,
    )

    y = (
        260
        - left.shape[0]
    ) // 2

    x = (
        520
        - left.shape[1]
    ) // 2

    left_canvas[
        y:y+left.shape[0],
        x:x+left.shape[1],
    ] = left

    right = cv2.resize(
        canonical,
        (260, 260),
    )

    right_canvas = np.zeros(
        (
            canvas_h,
            300,
            3,
        ),
        dtype=np.uint8,
    )

    right_canvas[
        0:260,
        20:280,
    ] = right

    cv2.putText(
        left_canvas,
        title[:60],
        (5, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        right_canvas,
        method,
        (10, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return np.hstack(
        [
            left_canvas,
            right_canvas,
        ]
    )


def main():

    print("=" * 100)
    print(
        "STEP238C-C - CANONICAL HEAD+TORSO PILOT V3"
    )
    print("=" * 100)

    worker = load_module(
        "vision_worker_step238c",
        WORKER,
    )

    worker.verify_artifacts()

    runtime = (
        worker.load_runtime()
    )

    overlays = sorted(
        STEP238B_OVERLAYS.glob(
            "*.jpg"
        )
    )

    print(
        "Pilot frames:",
        len(overlays),
    )

    pair_images = []

    success = 0
    fail = 0

    methods = {}

    for overlay_path in overlays:

        source = (
            resolve_source_from_overlay(
                overlay_path
            )
        )

        if source is None:

            print(
                "SOURCE NOT FOUND:",
                overlay_path.name,
            )

            fail += 1
            continue

        image = cv2.imread(
            str(source)
        )

        if image is None:

            fail += 1
            continue

        keypoints, scores = (
            infer_pose(
                image,
                runtime,
            )
        )

        (
            canonical,
            info,
            status,
        ) = canonical_crop(
            image,
            keypoints,
            scores,
        )

        if (
            status != "OK"
            or
            canonical is None
        ):

            print(
                "FAILED:",
                source,
            )

            fail += 1
            continue

        success += 1

        method = info[
            "method"
        ]

        methods[method] = (
            methods.get(
                method,
                0,
            )
            + 1
        )

        out_name = (
            f"{source.parent.parent.name.upper()}_"
            f"{source.parent.name}_"
            f"{source.name}"
        )

        cv2.imwrite(
            str(
                CROP_DIR
                / out_name
            ),
            canonical,
        )

        pair = make_pair(
            image,
            canonical,
            out_name,
            method,
        )

        pair_path = (
            PAIR_DIR
            / out_name
        )

        cv2.imwrite(
            str(pair_path),
            pair,
        )

        pair_images.append(
            pair
        )

        print(
            f"OK | "
            f"{method:24s} | "
            f"{out_name}"
        )

    # ========================================================
    # CONTACT SHEET
    # ========================================================

    if pair_images:

        target_w = 820

        normalized = []

        for pair in pair_images:

            scale = (
                target_w
                / pair.shape[1]
            )

            pair = cv2.resize(
                pair,
                (
                    target_w,
                    int(
                        pair.shape[0]
                        * scale
                    ),
                ),
            )

            normalized.append(
                pair
            )

        sheet = np.vstack(
            normalized
        )

        sheet_path = (
            OUT
            / "step238c_canonical_v3_contact_sheet.jpg"
        )

        cv2.imwrite(
            str(sheet_path),
            sheet,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                92,
            ],
        )

    print()
    print("=" * 100)
    print(
        "STEP238C-C RESULT"
    )
    print("=" * 100)

    print(
        "SUCCESS:",
        success,
    )

    print(
        "FAILED :",
        fail,
    )

    print(
        "METHODS:",
        methods,
    )

    print(
        "CONTACT:",
        OUT
        / "step238c_canonical_v3_contact_sheet.jpg",
    )


if __name__ == "__main__":
    main()
