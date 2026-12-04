#!/usr/bin/env python3

from pathlib import Path
import importlib.util
import json
import math

import cv2
import numpy as np
from ultralytics import YOLO


V3 = Path("/home/pi4/posture_candidate_v3")

STEP250B = (
    V3
    / "runtime"
    / "step250b_evaluate_full_pipeline.py"
)

SAFE_DIR = (
    V3
    / "evidence"
    / "step253a_controlled_camera"
    / "safe_trial"
)

PRONE_DIR = (
    V3
    / "evidence"
    / "step253a_controlled_camera"
    / "prone_trial"
)

OUT = (
    V3
    / "evidence"
    / "step253b_pose_audit"
)

OVERLAYS = OUT / "overlays"

OUT.mkdir(parents=True, exist_ok=True)
OVERLAYS.mkdir(parents=True, exist_ok=True)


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

JOINT_NAMES = {
    5: "LS",
    6: "RS",
    11: "LH",
    12: "RH",
    13: "LK",
    14: "RK",
    15: "LA",
    16: "RA",
}


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(path)

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


def detect_low_threshold(detector, frame):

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
        len(result.boxes) == 0
    ):
        return None, 0.0

    conf = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    idx = int(np.argmax(conf))

    bbox = (
        result.boxes.xyxy[idx]
        .detach()
        .cpu()
        .numpy()
    )

    return bbox, float(conf[idx])


def crop_bbox(frame, bbox):

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = [
        float(v)
        for v in bbox
    ]

    x1 = max(0, min(w - 1, int(math.floor(x1))))
    y1 = max(0, min(h - 1, int(math.floor(y1))))

    x2 = max(x1 + 1, min(w, int(math.ceil(x2))))
    y2 = max(y1 + 1, min(h, int(math.ceil(y2))))

    crop = frame[y1:y2, x1:x2].copy()

    return crop, (x1, y1, x2, y2)


def infer_pose(runtime, pose_module, pose_session, image):

    return runtime.infer_pose(
        pose_module,
        pose_session,
        image
    )


def draw_overlay(
    frame,
    bbox,
    keypoints,
    scores,
    baby_conf,
    label,
):

    out = frame.copy()

    x1, y1, x2, y2 = bbox

    cv2.rectangle(
        out,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        2,
    )

    # skeleton edges only for BODY8
    edges = [
        (5, 6),
        (5, 11),
        (6, 12),
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
    ]

    mapped = {}

    for j in BODY8:

        x = int(keypoints[j][0] + x1)
        y = int(keypoints[j][1] + y1)

        mapped[j] = (x, y)

    for a, b in edges:

        if (
            scores[a] >= 0.05
            and
            scores[b] >= 0.05
        ):

            cv2.line(
                out,
                mapped[a],
                mapped[b],
                (255, 255, 255),
                2,
            )

    for j in BODY8:

        x, y = mapped[j]

        cv2.circle(
            out,
            (x, y),
            7,
            (0, 255, 255),
            -1,
        )

        cv2.putText(
            out,
            f"{JOINT_NAMES[j]}:{scores[j]:.2f}",
            (x + 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    core_min = float(
        np.min(
            scores[CORE]
        )
    )

    header = np.zeros(
        (
            70,
            out.shape[1],
            3
        ),
        dtype=np.uint8
    )

    cv2.putText(
        header,
        (
            f"{label} | baby={baby_conf:.4f} "
            f"| core_min={core_min:.3f}"
        ),
        (10, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return np.vstack([header, out])


def main():

    print("=" * 110)
    print("STEP253B - SAFE VS PRONE POSE AUDIT")
    print("=" * 110)

    runtime = load_module(
        "step250b_runtime_253b",
        STEP250B
    )

    detector = YOLO(
        str(runtime.BABY_MODEL),
        task="detect"
    )

    pose_module = runtime.load_module(
        "rtmpose_253b",
        runtime.POSE_HELPER
    )

    pose_session = pose_module.build_session(
        str(runtime.POSE_MODEL),
        "cpu"
    )

    inputs = []

    for label, directory in [
        ("SAFE", SAFE_DIR),
        ("PRONE", PRONE_DIR),
    ]:

        for image_path in sorted(
            directory.glob(
                "camera_frame_*.jpg"
            )
        ):

            inputs.append(
                (
                    label,
                    image_path
                )
            )

    if not inputs:

        raise RuntimeError(
            "No STEP253A camera samples found."
        )

    results = []

    for label, image_path in inputs:

        frame = cv2.imread(
            str(image_path)
        )

        if frame is None:
            raise RuntimeError(image_path)

        bbox, baby_conf = detect_low_threshold(
            detector,
            frame
        )

        if bbox is None:

            print(
                label,
                image_path.name,
                "NO_BABY"
            )

            continue

        crop, box = crop_bbox(
            frame,
            bbox
        )

        keypoints, scores = infer_pose(
            runtime,
            pose_module,
            pose_session,
            crop
        )

        quality = runtime.body8_feature(
            keypoints,
            scores
        )

        feature = quality[0]
        core_min = float(quality[1])
        reason = quality[2]

        overlay = draw_overlay(
            frame,
            box,
            keypoints,
            scores,
            baby_conf,
            label,
        )

        output = (
            OVERLAYS
            /
            f"{label.lower()}_{image_path.name}"
        )

        cv2.imwrite(
            str(output),
            overlay
        )

        results.append({
            "label":
                label,

            "image":
                str(image_path),

            "overlay":
                str(output),

            "baby_conf":
                baby_conf,

            "core_min":
                core_min,

            "pose_valid":
                feature is not None,

            "reason":
                reason,

            "keypoints_body8": {
                JOINT_NAMES[j]: {
                    "x":
                        float(keypoints[j][0]),

                    "y":
                        float(keypoints[j][1]),

                    "confidence":
                        float(scores[j]),
                }
                for j in BODY8
            },
        })

        print(
            f"{label:5s} "
            f"{image_path.name:25s} "
            f"baby={baby_conf:.4f} "
            f"core={core_min:.3f} "
            f"pose={reason}"
        )

    result_path = (
        OUT
        / "STEP253B_RESULT.json"
    )

    result_path.write_text(
        json.dumps(
            {
                "step":
                    "STEP253B",

                "status":
                    "POSE_AUDIT_READY",

                "candidate_mutated":
                    False,

                "classifier_threshold_changed":
                    False,

                "results":
                    results,
            },
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 110)
    print("STEP253B RESULT")
    print("=" * 110)

    print(
        "Samples:",
        len(results)
    )

    print(
        "Overlay directory:",
        OVERLAYS
    )

    print(
        "Result:",
        result_path
    )

    print(
        "Candidate mutated: FALSE"
    )


if __name__ == "__main__":
    main()
