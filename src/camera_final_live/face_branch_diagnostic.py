import sys
import time
import csv
import re
import importlib.util
from pathlib import Path

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO


# ============================================================
# PATHS
# ============================================================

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
    "/home/pi4/pi_live_tests/noir_v1/"
    "safe_noir_v1.mp4"
)

OLD_CSV = Path(
    "/home/pi4/camera_final_live/"
    "final_validation/"
    "safe_reference_replay.csv"
)

OUT = Path(
    "/home/pi4/camera_final_live/"
    "face_branch_diagnostic"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# IMPORT EXACT WORKER
# ============================================================

spec = importlib.util.spec_from_file_location(
    "vision_worker",
    WORKER
)

worker = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(worker)


print("=" * 80)
print("FACE BRANCH A/B DIAGNOSTIC")
print("=" * 80)

print("Face threshold :", worker.FACE_THRESHOLD)
print("Context factor :", worker.CONTEXT_FACTOR)
print("Face model     :", worker.FACE_MODEL)


# ============================================================
# VERIFY FACE PREDICT PARAMETERS FROM SOURCE
# ============================================================

source_text = WORKER.read_text(
    encoding="utf-8"
)

pos = source_text.find(
    "face_detector.predict"
)

if pos < 0:
    raise RuntimeError(
        "Cannot find face_detector.predict."
    )

snippet = source_text[
    pos:pos + 800
]

print()
print("===== FACE PREDICT SOURCE =====")
print(snippet[:650])

compact = re.sub(
    r"\s+",
    "",
    snippet
)

if (
    "imgsz=416" not in compact
    or
    "conf=0.001" not in compact
):

    raise RuntimeError(
        "Face inference parameters are not "
        "imgsz=416/conf=0.001. "
        "Stop diagnostic and inspect worker."
    )

print()
print(
    "Face inference parity check: PASS"
)


# ============================================================
# SELECT OLD SAFE FRAME
# ============================================================

with OLD_CSV.open(
    "r",
    encoding="utf-8-sig",
    newline="",
) as f:

    rows = list(
        csv.DictReader(f)
    )


good = []

for row in rows:

    try:
        face_score = float(
            row["face_risk_score"]
        )

        p_prone = float(
            row["p_prone"]
        )

    except:
        continue

    if (
        row.get("baby_gate") == "MAIN"
        and
        face_score < 0.045
        and
        p_prone < 0.160
    ):
        good.append(row)


if not good:

    raise RuntimeError(
        "No suitable OLD SAFE frame."
    )


selected = good[
    len(good) // 2
]

frame_index = int(
    selected["frame_index"]
)

print()
print("OLD SAFE frame :", frame_index)
print(
    "Old face score:",
    selected["face_risk_score"]
)


cap = cv2.VideoCapture(
    str(OLD_VIDEO)
)

cap.set(
    cv2.CAP_PROP_POS_FRAMES,
    frame_index - 1
)

ok, old_frame = cap.read()
cap.release()

if not ok:
    raise RuntimeError(
        "Cannot read OLD SAFE frame."
    )


# ============================================================
# CAPTURE CURRENT LIVE FRAME
# ============================================================

tuning = Picamera2.load_tuning_file(
    "imx219_noir.json",
    dir="/usr/share/libcamera/ipa/rpi/vc4",
)

cam = Picamera2(
    tuning=tuning
)

config = cam.create_video_configuration(
    main={
        "size": (1280, 960),
        "format": "RGB888",
    },
    sensor={
        "output_size": (1640, 1232),
        "bit_depth": 10,
    },
    buffer_count=3,
    queue=False,
)

cam.configure(config)
cam.start()

print()
print("Camera warm-up 3 s...")
time.sleep(3)

req = cam.capture_request(
    flush=True
)

try:
    live_original = req.make_array(
        "main"
    )
finally:
    req.release()

cam.stop()
cam.close()


live_cw = cv2.rotate(
    live_original,
    cv2.ROTATE_90_CLOCKWISE
)


# ============================================================
# LOAD MODELS
# ============================================================

baby_model = YOLO(
    str(BABY_MODEL),
    task="detect"
)

face_model = YOLO(
    str(worker.FACE_MODEL),
    task="detect"
)

print()
print(
    "Face classes:",
    face_model.names
)


# ============================================================
# HELPERS
# ============================================================

def get_baby(image):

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
        raise RuntimeError(
            "No Baby bbox."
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

    return (
        float(confs[idx]),
        result.boxes.xyxy[idx]
        .detach()
        .cpu()
        .numpy()
    )


def analyze_face(name, image):

    baby_conf, baby_box = (
        get_baby(image)
    )

    roi, crop_box = (
        worker.expanded_rect_crop(
            image,
            baby_box,
        )
    )

    result = face_model.predict(
        source=roi,
        imgsz=416,
        conf=0.001,
        verbose=False,
        device="cpu",
    )[0]

    scores = {
        "face_clear": 0.0,
        "face_partially_covered": 0.0,
        "face_covered": 0.0,
    }

    boxes = {
        "face_clear": None,
        "face_partially_covered": None,
        "face_covered": None,
    }


    if (
        result.boxes is not None
        and len(result.boxes) > 0
    ):

        for i in range(
            len(result.boxes)
        ):

            cls_id = int(
                result.boxes.cls[i]
                .detach()
                .cpu()
                .item()
            )

            conf = float(
                result.boxes.conf[i]
                .detach()
                .cpu()
                .item()
            )

            cls_name = (
                face_model.names[
                    cls_id
                ]
            )

            if (
                cls_name in scores
                and conf
                >
                scores[cls_name]
            ):

                scores[cls_name] = conf

                boxes[cls_name] = (
                    result.boxes.xyxy[i]
                    .detach()
                    .cpu()
                    .numpy()
                )


    risk_score = max(
        scores[
            "face_partially_covered"
        ],
        scores[
            "face_covered"
        ],
    )

    predicted_class = max(
        scores,
        key=scores.get,
    )


    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    print(
        "Full shape    :",
        image.shape
    )

    print(
        "Baby conf     :",
        f"{baby_conf:.6f}"
    )

    print(
        "Baby bbox     :",
        [
            round(float(v), 1)
            for v in baby_box
        ]
    )

    print(
        "ROI shape     :",
        roi.shape
    )

    print(
        "Crop box      :",
        crop_box
    )

    print()
    print("FACE CLASS SCORES")

    for cls_name in [
        "face_clear",
        "face_partially_covered",
        "face_covered",
    ]:

        print(
            f"  {cls_name:<24}: "
            f"{scores[cls_name]:.6f}"
        )

        box = boxes[
            cls_name
        ]

        if box is not None:

            rh, rw = roi.shape[:2]

            x1, y1, x2, y2 = box

            cx = (
                x1 + x2
            ) / 2.0

            cy = (
                y1 + y2
            ) / 2.0

            bw = x2 - x1
            bh = y2 - y1

            print(
                "    bbox:",
                [
                    round(float(v), 1)
                    for v in box
                ]
            )

            print(
                "    center:",
                f"x={100*cx/rw:.1f}% "
                f"y={100*cy/rh:.1f}%"
            )

            print(
                "    size:",
                f"w={100*bw/rw:.1f}% "
                f"h={100*bh/rh:.1f}%"
            )


    print()
    print(
        "Predicted class:",
        predicted_class
    )

    print(
        "Risk score     :",
        f"{risk_score:.6f}"
    )

    print(
        "Risk gate      :",
        "RISK"
        if risk_score
        >= worker.FACE_THRESHOLD
        else "SAFE"
    )


    # Save raw ROI.
    cv2.imwrite(
        str(
            OUT /
            f"{name.lower()}_roi.jpg"
        ),
        roi
    )


    # Annotate all best class boxes.
    vis = roi.copy()

    labels = {
        "face_clear":
            "CLEAR",

        "face_partially_covered":
            "PARTIAL",

        "face_covered":
            "COVERED",
    }

    colors = {
        "face_clear":
            (0, 255, 0),

        "face_partially_covered":
            (0, 255, 255),

        "face_covered":
            (0, 0, 255),
    }


    for cls_name, box in boxes.items():

        if box is None:
            continue

        x1, y1, x2, y2 = (
            box.astype(int)
        )

        color = colors[
            cls_name
        ]

        cv2.rectangle(
            vis,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        cv2.putText(
            vis,
            (
                f"{labels[cls_name]} "
                f"{scores[cls_name]:.3f}"
            ),
            (
                max(0, x1),
                max(
                    25,
                    y1 - 8
                ),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )


    cv2.imwrite(
        str(
            OUT /
            f"{name.lower()}_face_boxes.jpg"
        ),
        vis
    )


# ============================================================
# RUN
# ============================================================

analyze_face(
    "OLD_SAFE",
    old_frame
)

analyze_face(
    "LIVE_ORIGINAL",
    live_original
)

analyze_face(
    "LIVE_ROTATE90CW",
    live_cw
)


print()
print("=" * 80)
print("OUTPUT FILES")
print("=" * 80)

for p in sorted(
    OUT.glob("*.jpg")
):
    print(p)

print()
print(
    "FACE BRANCH DIAGNOSTIC: COMPLETE"
)
