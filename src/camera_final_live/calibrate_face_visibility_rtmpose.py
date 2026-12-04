import sys
import time
import csv
import importlib.util
from pathlib import Path
from statistics import mean, median

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/home/pi4/baby_monitor_live_v1/"
    "baby_monitor_pi_v2_live_candidate"
)

WORKER = (
    ROOT /
    "runtime/"
    "vision_worker_v2_live_rotate90cw.py"
)

BABY_MODEL = (
    ROOT /
    "models/vision_candidate_v2/"
    "baby_detector_v4.onnx"
)

RTMPOSE_MODEL = (
    ROOT /
    "models/posture/"
    "rtmpose_m_body17_256x192.onnx"
)

RTMPOSE_HELPER = (
    ROOT /
    "models/posture/"
    "rtmpose_onnxruntime_openmmlab_official.py"
)

VIDEO_ROOT = Path(
    "/home/pi4/pi_live_tests/noir_v1"
)

OUT = Path(
    "/home/pi4/camera_final_live/"
    "face_visibility_rtmpose"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

CSV_PATH = (
    OUT /
    "face_visibility_samples.csv"
)


# ============================================================
# POLICY
# ============================================================

BABY_THRESHOLD = 0.020
VIDEO_STRIDE = 5
LIVE_CYCLES = 20

EPS = 1e-8


# ============================================================
# COCO BODY-17 INDICES
# ============================================================

KPT = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_hip": 11,
    "right_hip": 12,
}


# ============================================================
# IMPORT EXACT WORKER / RTMPOSE HELPER
# ============================================================

spec = importlib.util.spec_from_file_location(
    "worker",
    WORKER
)

worker = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(
    worker
)


pose_spec = importlib.util.spec_from_file_location(
    "rtmpose_runtime",
    RTMPOSE_HELPER
)

pose_module = importlib.util.module_from_spec(
    pose_spec
)

pose_spec.loader.exec_module(
    pose_module
)


# ============================================================
# MODELS
# ============================================================

print("=" * 88)
print("RTMPOSE FACE-VISIBILITY CALIBRATION")
print("=" * 88)

baby_model = YOLO(
    str(BABY_MODEL),
    task="detect"
)

pose_session = pose_module.build_session(
    str(RTMPOSE_MODEL),
    "cpu",
)

pose_shape = (
    pose_session
    .get_inputs()[0]
    .shape
)

model_h = int(
    pose_shape[2]
)

model_w = int(
    pose_shape[3]
)

print(
    "RTMPose input:",
    model_w,
    "x",
    model_h
)

print(
    "Video stride:",
    VIDEO_STRIDE
)

print(
    "Live cycles:",
    LIVE_CYCLES
)


# ============================================================
# HELPERS
# ============================================================

def get_baby_roi(image):

    result = baby_model.predict(
        source=image,
        imgsz=416,
        conf=0.001,
        verbose=False,
        device="cpu",
    )[0]

    if (
        result.boxes is None
        or len(result.boxes) == 0
    ):
        return None

    confs = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    idx = int(
        np.argmax(confs)
    )

    baby_conf = float(
        confs[idx]
    )

    if baby_conf < BABY_THRESHOLD:
        return None

    bbox = (
        result.boxes.xyxy[idx]
        .detach()
        .cpu()
        .numpy()
    )

    roi, crop_box = (
        worker.expanded_rect_crop(
            image,
            bbox,
        )
    )

    return (
        baby_conf,
        roi,
        crop_box,
    )


def run_pose(roi):

    pose_input, center, scale = (
        pose_module.preprocess(
            roi,
            (
                model_w,
                model_h,
            ),
        )
    )

    outputs = pose_module.inference(
        pose_session,
        pose_input,
    )

    keypoints, scores = (
        pose_module.postprocess(
            outputs,
            (
                model_w,
                model_h,
            ),
            center,
            scale,
        )
    )

    kpts = np.asarray(
        keypoints[0],
        dtype=np.float64,
    )

    scr = np.asarray(
        scores[0],
        dtype=np.float64,
    )

    if len(scr) < 17:
        raise RuntimeError(
            f"Expected >=17 keypoints, got {len(scr)}"
        )

    return kpts, scr


def build_record(
    group,
    frame_index,
    image,
):

    baby_result = get_baby_roi(
        image
    )

    if baby_result is None:
        return None

    baby_conf, roi, crop_box = (
        baby_result
    )

    kpts, scores = run_pose(
        roi
    )


    def s(name):
        return float(
            scores[
                KPT[name]
            ]
        )


    nose = s("nose")
    leye = s("left_eye")
    reye = s("right_eye")
    lear = s("left_ear")
    rear = s("right_ear")

    lsho = s("left_shoulder")
    rsho = s("right_shoulder")

    lhip = s("left_hip")
    rhip = s("right_hip")


    face_core_mean = mean([
        nose,
        leye,
        reye,
    ])

    face_core_max = max(
        nose,
        leye,
        reye,
    )

    face_core_min = min(
        nose,
        leye,
        reye,
    )

    eyes_mean = mean([
        leye,
        reye,
    ])

    ears_mean = mean([
        lear,
        rear,
    ])

    shoulders_mean = mean([
        lsho,
        rsho,
    ])

    hips_mean = mean([
        lhip,
        rhip,
    ])

    body_ref_mean = mean([
        lsho,
        rsho,
        lhip,
        rhip,
    ])


    record = {
        "group":
            group,

        "frame_index":
            int(frame_index),

        "baby_conf":
            baby_conf,

        "nose":
            nose,

        "left_eye":
            leye,

        "right_eye":
            reye,

        "left_ear":
            lear,

        "right_ear":
            rear,

        "left_shoulder":
            lsho,

        "right_shoulder":
            rsho,

        "left_hip":
            lhip,

        "right_hip":
            rhip,

        "face_core_mean":
            face_core_mean,

        "face_core_max":
            face_core_max,

        "face_core_min":
            face_core_min,

        "eyes_mean":
            eyes_mean,

        "ears_mean":
            ears_mean,

        "shoulders_mean":
            shoulders_mean,

        "hips_mean":
            hips_mean,

        "body_ref_mean":
            body_ref_mean,

        "face_body_ratio":
            face_core_mean
            /
            max(
                body_ref_mean,
                EPS,
            ),

        "eyes_body_ratio":
            eyes_mean
            /
            max(
                body_ref_mean,
                EPS,
            ),

        "nose_body_ratio":
            nose
            /
            max(
                body_ref_mean,
                EPS,
            ),

        "face_max_body_ratio":
            face_core_max
            /
            max(
                body_ref_mean,
                EPS,
            ),
    }

    return record


def read_video_frames(
    path,
    stride,
):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open: {path}"
        )

    index = 0

    selected = []

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        if index % stride == 0:

            selected.append(
                (
                    index + 1,
                    frame,
                )
            )

        index += 1

    cap.release()

    return selected


def collect_video(
    group,
    path,
):

    print()
    print("#" * 88)
    print(group)
    print("#" * 88)

    records = []

    frames = read_video_frames(
        path,
        VIDEO_STRIDE,
    )

    for frame_index, frame in frames:

        record = build_record(
            group,
            frame_index,
            frame,
        )

        if record is None:

            print(
                f"{group} "
                f"frame={frame_index:03d} "
                "BABY BLOCKED"
            )

            continue

        records.append(
            record
        )

        print(
            f"{group} "
            f"frame={frame_index:03d} "
            f"nose={record['nose']:.4f} "
            f"eyes={record['eyes_mean']:.4f} "
            f"body={record['body_ref_mean']:.4f} "
            f"face/body="
            f"{record['face_body_ratio']:.4f}"
        )

    return records


# ============================================================
# OLD SAFE / COVERED
# ============================================================

records = []

records += collect_video(
    "OLD_SAFE",
    VIDEO_ROOT /
    "safe_noir_v1.mp4",
)

records += collect_video(
    "OLD_COVERED",
    VIDEO_ROOT /
    "covered_noir_v1.mp4",
)


# ============================================================
# CURRENT LIVE SAFE
# ============================================================

print()
print("#" * 88)
print("LIVE_SAFE")
print("#" * 88)


tuning = Picamera2.load_tuning_file(
    "imx219_noir.json",
    dir="/usr/share/libcamera/ipa/rpi/vc4",
)

cam = Picamera2(
    tuning=tuning
)

config = cam.create_video_configuration(
    main={
        "size": (
            1280,
            960,
        ),
        "format":
            "RGB888",
    },

    sensor={
        "output_size": (
            1640,
            1232,
        ),
        "bit_depth":
            10,
    },

    buffer_count=3,
    queue=False,
)

cam.configure(
    config
)

cam.start()

time.sleep(
    3
)


try:

    for i in range(
        1,
        LIVE_CYCLES + 1
    ):

        req = cam.capture_request(
            flush=True
        )

        try:

            frame = req.make_array(
                "main"
            )

        finally:

            req.release()


        # Locked candidate orientation for posture.
        frame = cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE,
        )


        record = build_record(
            "LIVE_SAFE",
            i,
            frame,
        )

        if record is None:

            print(
                f"LIVE_SAFE frame={i:03d} "
                "BABY BLOCKED"
            )

            continue


        records.append(
            record
        )


        print(
            f"LIVE_SAFE "
            f"frame={i:03d} "
            f"nose={record['nose']:.4f} "
            f"eyes={record['eyes_mean']:.4f} "
            f"body={record['body_ref_mean']:.4f} "
            f"face/body="
            f"{record['face_body_ratio']:.4f}"
        )


finally:

    cam.stop()
    cam.close()


# ============================================================
# SAVE CSV
# ============================================================

if not records:
    raise RuntimeError(
        "No records collected."
    )


with CSV_PATH.open(
    "w",
    encoding="utf-8-sig",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            records[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        records
    )


print()
print(
    "CSV:",
    CSV_PATH
)


# ============================================================
# GROUP SUMMARIES
# ============================================================

METRICS = [
    "nose",
    "eyes_mean",
    "face_core_mean",
    "face_core_min",
    "face_core_max",
    "body_ref_mean",
    "face_body_ratio",
    "eyes_body_ratio",
    "nose_body_ratio",
    "face_max_body_ratio",
]


def percentile(
    values,
    p,
):
    return float(
        np.percentile(
            np.asarray(
                values,
                dtype=np.float64,
            ),
            p,
        )
    )


groups = {}

for record in records:

    groups.setdefault(
        record["group"],
        []
    ).append(
        record
    )


print()
print("=" * 100)
print("GROUP DISTRIBUTIONS")
print("=" * 100)


for group in [
    "OLD_SAFE",
    "OLD_COVERED",
    "LIVE_SAFE",
]:

    rows = groups.get(
        group,
        []
    )

    print()
    print(group)
    print("-" * 100)

    print(
        "N:",
        len(rows)
    )

    for metric in METRICS:

        values = [
            float(
                r[metric]
            )
            for r in rows
        ]

        if not values:
            continue

        print(
            f"{metric:<22} "
            f"min={min(values):.5f} "
            f"p10={percentile(values,10):.5f} "
            f"median={median(values):.5f} "
            f"mean={mean(values):.5f} "
            f"p90={percentile(values,90):.5f} "
            f"max={max(values):.5f}"
        )


# ============================================================
# THRESHOLD SEARCH
#
# Hypothesis:
# lower facial visibility => COVERED.
#
# Threshold selected ONLY from OLD SAFE + OLD COVERED.
# LIVE SAFE is validation only.
# ============================================================

safe_rows = groups.get(
    "OLD_SAFE",
    []
)

covered_rows = groups.get(
    "OLD_COVERED",
    []
)

live_rows = groups.get(
    "LIVE_SAFE",
    []
)


CANDIDATE_METRICS = [
    "nose",
    "eyes_mean",
    "face_core_mean",
    "face_core_min",
    "face_body_ratio",
    "eyes_body_ratio",
    "nose_body_ratio",
]


def evaluate_threshold(
    metric,
    threshold,
):

    # Covered if visibility metric <= threshold.

    safe_values = [
        float(
            r[metric]
        )
        for r in safe_rows
    ]

    covered_values = [
        float(
            r[metric]
        )
        for r in covered_rows
    ]

    tn = sum(
        v > threshold
        for v in safe_values
    )

    fp = sum(
        v <= threshold
        for v in safe_values
    )

    tp = sum(
        v <= threshold
        for v in covered_values
    )

    fn = sum(
        v > threshold
        for v in covered_values
    )

    specificity = (
        tn / len(safe_values)
        if safe_values
        else 0.0
    )

    recall = (
        tp / len(covered_values)
        if covered_values
        else 0.0
    )

    balanced = (
        specificity + recall
    ) / 2.0

    return {
        "tn": tn,
        "fp": fp,
        "tp": tp,
        "fn": fn,
        "specificity":
            specificity,
        "recall":
            recall,
        "balanced":
            balanced,
    }


ranked = []


for metric in CANDIDATE_METRICS:

    values = sorted(
        set(
            [
                float(r[metric])
                for r in safe_rows
            ]
            +
            [
                float(r[metric])
                for r in covered_rows
            ]
        )
    )

    if len(values) < 2:
        continue

    thresholds = []

    thresholds.append(
        values[0]
        - 1e-9
    )

    for a, b in zip(
        values,
        values[1:],
    ):

        thresholds.append(
            (a + b) / 2.0
        )

    thresholds.append(
        values[-1]
        + 1e-9
    )


    best = None

    for threshold in thresholds:

        result = evaluate_threshold(
            metric,
            threshold,
        )

        candidate = (
            result["balanced"],
            result["recall"],
            result["specificity"],
            -threshold,
        )

        if (
            best is None
            or
            candidate
            >
            best["rank_key"]
        ):

            best = {
                "metric":
                    metric,

                "threshold":
                    threshold,

                **result,

                "rank_key":
                    candidate,
            }


    # Validate on LIVE SAFE.
    live_values = [
        float(
            r[metric]
        )
        for r in live_rows
    ]

    live_fp = sum(
        v <= best["threshold"]
        for v in live_values
    )

    best[
        "live_safe_fp"
    ] = live_fp

    best[
        "live_safe_n"
    ] = len(
        live_values
    )

    ranked.append(
        best
    )


ranked.sort(
    key=lambda x: (
        x["balanced"],
        x["recall"],
        x["specificity"],
    ),
    reverse=True,
)


print()
print("=" * 112)
print("CANDIDATE VISIBILITY RULES")
print("=" * 112)

print(
    f"{'METRIC':<22}"
    f"{'THRESHOLD':>12}"
    f"{'BAL ACC':>11}"
    f"{'RECALL':>10}"
    f"{'SPEC':>10}"
    f"{'OLD FP':>10}"
    f"{'OLD FN':>10}"
    f"{'LIVE FP':>12}"
)

print("-" * 112)


for row in ranked:

    print(
        f"{row['metric']:<22}"
        f"{row['threshold']:>12.5f}"
        f"{row['balanced']:>11.3f}"
        f"{row['recall']:>10.3f}"
        f"{row['specificity']:>10.3f}"
        f"{row['fp']:>10}"
        f"{row['fn']:>10}"
        f"{row['live_safe_fp']:>6}/"
        f"{row['live_safe_n']:<5}"
    )


print()
print("=" * 112)
print("TOP CANDIDATE")
print("=" * 112)


if ranked:

    top = ranked[0]

    print(
        "Metric       :",
        top["metric"]
    )

    print(
        "Threshold    :",
        f"{top['threshold']:.6f}"
    )

    print(
        "Rule         : COVERED if",
        top["metric"],
        "<=",
        f"{top['threshold']:.6f}"
    )

    print(
        "Old SAFE FP  :",
        top["fp"],
        "/",
        len(safe_rows)
    )

    print(
        "Old COVERED FN:",
        top["fn"],
        "/",
        len(covered_rows)
    )

    print(
        "Recall       :",
        f"{top['recall']:.3f}"
    )

    print(
        "Specificity  :",
        f"{top['specificity']:.3f}"
    )

    print(
        "Balanced acc :",
        f"{top['balanced']:.3f}"
    )

    print(
        "LIVE SAFE FP :",
        top["live_safe_fp"],
        "/",
        top["live_safe_n"]
    )


print()
print("=" * 112)
print("CALIBRATION COMPLETE")
print("=" * 112)
