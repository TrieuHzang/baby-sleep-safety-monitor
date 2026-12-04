import sys
import time
import csv
import inspect
import importlib.util
from pathlib import Path
from statistics import mean

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO


# ==============================================================
# PATHS
# ==============================================================

WORKER = Path(
    "/home/pi4/baby_monitor_live_v1/"
    "baby_monitor_pi_v2_live_candidate/"
    "runtime/"
    "vision_worker_v2_live_final_bgrfix.py"
)

BABY_MODEL = Path(
    "/home/pi4/baby_monitor_v2_deploy/"
    "baby_monitor_pi_v2_candidate/"
    "models/vision_candidate_v2/"
    "baby_detector_v4.onnx"
)

OLD_VIDEO = Path(
    "/home/pi4/pi_live_tests/"
    "noir_v1/"
    "safe_noir_v1.mp4"
)

OLD_CSV = Path(
    "/home/pi4/camera_final_live/"
    "final_validation/"
    "safe_reference_replay.csv"
)

OUT = Path(
    "/home/pi4/camera_final_live/"
    "roi_diagnostic"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


# ==============================================================
# IMPORT EXACT WORKER CODE
# ==============================================================

spec = importlib.util.spec_from_file_location(
    "vision_live_worker",
    WORKER
)

worker = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(
    worker
)

print("=" * 80)
print("EXACT ROI A/B DIAGNOSTIC")
print("=" * 80)

print()
print("Worker:")
print(WORKER)

print()
print(
    "CONTEXT_FACTOR:",
    worker.CONTEXT_FACTOR
)

print(
    "expanded_rect_crop signature:",
    inspect.signature(
        worker.expanded_rect_crop
    )
)


# ==============================================================
# SELECT A GOOD OLD SAFE FRAME
# ==============================================================

with OLD_CSV.open(
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    old_rows = list(
        csv.DictReader(f)
    )


good_rows = []

for row in old_rows:

    try:
        face_score = float(
            row["face_risk_score"]
        )

        p_prone = float(
            row["p_prone"]
        )

    except (
        ValueError,
        TypeError,
        KeyError,
    ):
        continue

    if (
        row.get("baby_gate") == "MAIN"
        and
        face_score < 0.045
        and
        p_prone < 0.160
    ):

        good_rows.append(
            row
        )


if not good_rows:

    raise RuntimeError(
        "No OLD SAFE frame found with "
        "Face < 0.045 and P(prone) < 0.160."
    )


# Use a frame around the middle of the valid SAFE set,
# rather than picking an extreme minimum.
selected = good_rows[
    len(good_rows) // 2
]

old_frame_index = int(
    selected["frame_index"]
)

print()
print("===== OLD SAFE SELECTION =====")

print(
    "Valid SAFE frames:",
    len(good_rows)
)

print(
    "Selected frame:",
    old_frame_index
)

print(
    "Old face score:",
    selected["face_risk_score"]
)

print(
    "Old p_prone:",
    selected["p_prone"]
)

print(
    "Old pose score:",
    selected.get(
        "mean_pose_score",
        ""
    )
)


# ==============================================================
# READ RAW OLD SAFE FRAME
# ==============================================================

cap = cv2.VideoCapture(
    str(OLD_VIDEO)
)

if not cap.isOpened():

    raise RuntimeError(
        "Cannot open OLD SAFE video."
    )


# CSV frame_index is 1-based.
cap.set(
    cv2.CAP_PROP_POS_FRAMES,
    max(
        0,
        old_frame_index - 1
    )
)

ok, old_frame = cap.read()

cap.release()

if not ok:

    raise RuntimeError(
        "Cannot read selected OLD SAFE frame."
    )


# ==============================================================
# CAPTURE CURRENT LIVE RAW FRAME
# ==============================================================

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
            960
        ),
        "format":
            "RGB888",
    },

    sensor={
        "output_size": (
            1640,
            1232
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

print()
print(
    "Current camera warm-up: 3 s"
)

time.sleep(
    3
)

request = cam.capture_request(
    flush=True
)

try:

    current_frame = (
        request.make_array(
            "main"
        )
    )

    current_metadata = (
        request.get_metadata()
    )

finally:

    request.release()

cam.stop()
cam.close()


# Picamera2 RGB888 NumPy buffer is already
# BGR-compatible with the current pipeline.


# ==============================================================
# BABY DETECTOR
# ==============================================================

baby = YOLO(
    str(BABY_MODEL),
    task="detect"
)


def baby_bbox(image):

    result = baby.predict(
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

        raise RuntimeError(
            "Baby detector returned no boxes."
        )

    confs = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    idx = int(
        np.argmax(confs)
    )

    conf = float(
        confs[idx]
    )

    box = (
        result.boxes.xyxy[idx]
        .detach()
        .cpu()
        .numpy()
    )

    return (
        conf,
        box,
    )


old_conf, old_box = baby_bbox(
    old_frame
)

current_conf, current_box = baby_bbox(
    current_frame
)


# ==============================================================
# EXACT EXPANDED RECT CROP FROM WORKER
# ==============================================================

def exact_crop(image, box):

    # Frozen/live worker defines:
    # expanded_rect_crop(image, xyxy)
    #
    # CONTEXT_FACTOR = 1.20 is already applied
    # inside that function, so do not pass it again.
    result = worker.expanded_rect_crop(
        image,
        box,
    )

    if (
        not isinstance(result, tuple)
        or len(result) != 2
    ):

        raise RuntimeError(
            "Unexpected expanded_rect_crop return: "
            + str(type(result))
        )

    crop, crop_box = result

    return (
        crop,
        crop_box,
    )


old_roi, old_crop_box = exact_crop(
    old_frame,
    old_box,
)

current_roi, current_crop_box = exact_crop(
    current_frame,
    current_box,
)


# ==============================================================
# IMAGE STATISTICS
# ==============================================================

def stats(name, image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    channels = image.mean(
        axis=(0, 1)
    )

    print()
    print(name)

    print(
        "  shape      :",
        image.shape
    )

    print(
        "  brightness :",
        f"{gray.mean():.2f}"
    )

    print(
        "  contrast   :",
        f"{gray.std():.2f}"
    )

    print(
        "  mean BGR   :",
        [
            round(
                float(v),
                2
            )
            for v in channels
        ]
    )


# ==============================================================
# SAVE RESULTS
# ==============================================================

cv2.imwrite(
    str(
        OUT /
        "old_safe_full.jpg"
    ),
    old_frame,
)

cv2.imwrite(
    str(
        OUT /
        "old_safe_baby_roi_x120.jpg"
    ),
    old_roi,
)

cv2.imwrite(
    str(
        OUT /
        "current_safe_full.jpg"
    ),
    current_frame,
)

cv2.imwrite(
    str(
        OUT /
        "current_safe_baby_roi_x120.jpg"
    ),
    current_roi,
)


def annotated(
    image,
    box,
    crop_box,
    text,
):

    out = image.copy()

    x1, y1, x2, y2 = (
        np.asarray(
            box
        ).astype(int)
    )

    cv2.rectangle(
        out,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3,
    )

    cx1, cy1, cx2, cy2 = [
        int(v)
        for v in crop_box
    ]

    cv2.rectangle(
        out,
        (cx1, cy1),
        (cx2, cy2),
        (255, 0, 0),
        3,
    )

    cv2.putText(
        out,
        text,
        (
            max(
                0,
                x1
            ),
            max(
                30,
                y1 - 10
            ),
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    return out


cv2.imwrite(
    str(
        OUT /
        "old_safe_annotated.jpg"
    ),
    annotated(
        old_frame,
        old_box,
        old_crop_box,
        f"OLD baby={old_conf:.3f}",
    ),
)

cv2.imwrite(
    str(
        OUT /
        "current_safe_annotated.jpg"
    ),
    annotated(
        current_frame,
        current_box,
        current_crop_box,
        f"LIVE baby={current_conf:.3f}",
    ),
)


# ==============================================================
# SUMMARY
# ==============================================================

print()
print("=" * 80)
print("OLD SAFE")
print("=" * 80)

print(
    "Baby confidence:",
    f"{old_conf:.6f}"
)

print(
    "Baby bbox:",
    [
        round(
            float(v),
            1
        )
        for v in old_box
    ]
)

print(
    "Expanded crop:",
    old_crop_box
)

stats(
    "OLD FULL",
    old_frame
)

stats(
    "OLD ROI x1.20",
    old_roi
)


print()
print("=" * 80)
print("CURRENT SAFE")
print("=" * 80)

print(
    "Baby confidence:",
    f"{current_conf:.6f}"
)

print(
    "Baby bbox:",
    [
        round(
            float(v),
            1
        )
        for v in current_box
    ]
)

print(
    "Expanded crop:",
    current_crop_box
)

print(
    "SensorTimestamp:",
    current_metadata.get(
        "SensorTimestamp"
    )
)

stats(
    "CURRENT FULL",
    current_frame
)

stats(
    "CURRENT ROI x1.20",
    current_roi
)


print()
print("=" * 80)
print("FILES")
print("=" * 80)

for p in sorted(
    OUT.glob("*.jpg")
):

    print(p)

print()
print("ROI DIAGNOSTIC: COMPLETE")
