import sys
import time
import csv
import json
import argparse
import importlib.util
from pathlib import Path
from datetime import datetime

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    required=True,
    choices=[
        "train",
        "valid",
        "test",
        "final",
    ],
)

parser.add_argument(
    "--scenario",
    required=True,
    choices=[
        "clear",
        "covered",
        "prone",
        "empty",
    ],
)

parser.add_argument(
    "--session",
    required=True,
)

parser.add_argument(
    "--duration",
    type=float,
    default=20.0,
)

parser.add_argument(
    "--interval",
    type=float,
    default=0.5,
)

args = parser.parse_args()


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

BASE = Path(
    "/home/pi4/camera_final_live/"
    "face_v2_capture"
)

OUT = (
    BASE /
    args.split /
    args.scenario /
    args.session
)

RAW_DIR = OUT / "raw"
ROI_DIR = OUT / "baby_roi"
HEAD_DIR = OUT / "head"

META_CSV = OUT / "metadata.csv"
META_JSON = OUT / "session.json"


# Refuse accidental overwrite.
if OUT.exists():
    existing = list(
        OUT.rglob("*")
    )

    if existing:
        raise RuntimeError(
            f"Session already exists and is not empty:\n{OUT}"
        )


RAW_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

ROI_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

HEAD_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOCKED POLICY
# ============================================================

BABY_THRESHOLD = 0.020

HEAD_WIDTH_RATIO = 0.45


# ============================================================
# IMPORT EXACT ROI FUNCTION
# ============================================================

spec = importlib.util.spec_from_file_location(
    "worker",
    WORKER,
)

worker = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(
    worker
)


# ============================================================
# MODEL
# ============================================================

baby = YOLO(
    str(BABY_MODEL),
    task="detect",
)


# ============================================================
# FIXED HEAD CROP
# ============================================================

def fixed_head_crop(roi):

    h, w = roi.shape[:2]

    side = min(
        float(h),
        HEAD_WIDTH_RATIO * float(w),
    )

    side = int(
        round(side)
    )

    x2 = w
    x1 = w - side

    y1 = int(
        round(
            (h - side) / 2.0
        )
    )

    y2 = y1 + side


    x1 = max(0, x1)
    y1 = max(0, y1)

    x2 = min(w, x2)
    y2 = min(h, y2)


    crop = roi[
        y1:y2,
        x1:x2,
    ].copy()


    return (
        crop,
        (
            x1,
            y1,
            x2,
            y2,
        ),
    )


# ============================================================
# CAMERA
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


# ============================================================
# SESSION INFO
# ============================================================

session_info = {
    "split":
        args.split,

    "scenario":
        args.scenario,

    "session":
        args.session,

    "duration_seconds":
        args.duration,

    "sample_interval_seconds":
        args.interval,

    "orientation":
        "ROTATE_90_CLOCKWISE",

    "camera_main":
        "1280x960 RGB888",

    "camera_sensor":
        "1640x1232 10-bit",

    "baby_threshold":
        BABY_THRESHOLD,

    "baby_roi_context":
        1.20,

    "head_crop":
        "right-aligned square",

    "head_width_ratio":
        HEAD_WIDTH_RATIO,

    "started":
        datetime.now().isoformat(),
}

META_JSON.write_text(
    json.dumps(
        session_info,
        indent=2,
    ),
    encoding="utf-8",
)


# ============================================================
# CAPTURE
# ============================================================

records = []

total_frames = 0
baby_main_count = 0
head_count = 0


print("=" * 84)
print("FACE V2 / FINAL SCENE CAPTURE")
print("=" * 84)

print(
    "Split    :",
    args.split
)

print(
    "Scenario :",
    args.scenario
)

print(
    "Session  :",
    args.session
)

print(
    "Duration :",
    args.duration,
    "s"
)

print(
    "Interval :",
    args.interval,
    "s"
)

print(
    "Output   :",
    OUT
)

print()
print("Camera warm-up 3 s...")


cam.start()

time.sleep(
    3
)


start_time = time.monotonic()

sample_index = 0


try:

    while True:

        target_time = (
            start_time
            +
            sample_index
            * args.interval
        )

        now = time.monotonic()

        if now - start_time >= args.duration:
            break

        if now < target_time:

            time.sleep(
                target_time - now
            )


        request = cam.capture_request(
            flush=True
        )

        try:

            metadata = (
                request.get_metadata()
            )

            frame = request.make_array(
                "main"
            )

        finally:

            request.release()


        # Locked live orientation.
        frame = cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE,
        )


        sample_index += 1
        total_frames += 1


        filename = (
            f"{sample_index:04d}.jpg"
        )


        # Always preserve original rotated frame.
        cv2.imwrite(
            str(
                RAW_DIR /
                filename
            ),
            frame,
        )


        sensor_timestamp = (
            metadata.get(
                "SensorTimestamp"
            )
        )


        # ----------------------------------------------------
        # BABY DETECTION
        # ----------------------------------------------------

        result = baby.predict(
            source=frame,
            imgsz=416,
            conf=0.001,
            verbose=False,
            device="cpu",
        )[0]


        baby_conf = 0.0

        baby_gate = "NO_BABY"

        bbox_values = [
            "",
            "",
            "",
            "",
        ]

        roi_shape = ""
        head_shape = ""
        head_box_text = ""


        if (
            result.boxes is not None
            and
            len(result.boxes) > 0
        ):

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


            bbox = (
                result.boxes.xyxy[idx]
                .detach()
                .cpu()
                .numpy()
            )


            bbox_values = [
                float(v)
                for v in bbox
            ]


            if (
                baby_conf
                >= BABY_THRESHOLD
            ):

                baby_gate = "MAIN"

                baby_main_count += 1


                roi, _ = (
                    worker.expanded_rect_crop(
                        frame,
                        bbox,
                    )
                )


                cv2.imwrite(
                    str(
                        ROI_DIR /
                        filename
                    ),
                    roi,
                )


                head, head_box = (
                    fixed_head_crop(
                        roi
                    )
                )


                cv2.imwrite(
                    str(
                        HEAD_DIR /
                        filename
                    ),
                    head,
                )


                head_count += 1


                roi_shape = (
                    f"{roi.shape[1]}x"
                    f"{roi.shape[0]}"
                )

                head_shape = (
                    f"{head.shape[1]}x"
                    f"{head.shape[0]}"
                )

                head_box_text = (
                    ",".join(
                        str(int(v))
                        for v in head_box
                    )
                )


        records.append({
            "sample":
                sample_index,

            "sensor_timestamp":
                sensor_timestamp,

            "baby_confidence":
                baby_conf,

            "baby_gate":
                baby_gate,

            "baby_x1":
                bbox_values[0],

            "baby_y1":
                bbox_values[1],

            "baby_x2":
                bbox_values[2],

            "baby_y2":
                bbox_values[3],

            "roi_shape":
                roi_shape,

            "head_shape":
                head_shape,

            "head_box":
                head_box_text,
        })


        print(
            f"{sample_index:04d} "
            f"baby={baby_conf:.3f} "
            f"gate={baby_gate:<7} "
            f"head={head_shape or '-'}"
        )


finally:

    cam.stop()
    cam.close()


# ============================================================
# SAVE METADATA
# ============================================================

with META_CSV.open(
    "w",
    encoding="utf-8-sig",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            records[0].keys()
        )
        if records
        else [
            "sample",
        ],
    )

    writer.writeheader()

    writer.writerows(
        records
    )


session_info[
    "finished"
] = datetime.now().isoformat()

session_info[
    "frames_saved"
] = total_frames

session_info[
    "baby_main_frames"
] = baby_main_count

session_info[
    "head_crops_saved"
] = head_count


META_JSON.write_text(
    json.dumps(
        session_info,
        indent=2,
    ),
    encoding="utf-8",
)


print()
print("=" * 84)
print("SESSION COMPLETE")
print("=" * 84)

print(
    "Frames saved :",
    total_frames
)

print(
    "Baby MAIN    :",
    baby_main_count
)

print(
    "Head crops   :",
    head_count
)

print(
    "Directory    :",
    OUT
)
