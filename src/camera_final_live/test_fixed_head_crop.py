import sys
import time
import argparse
import importlib.util
from pathlib import Path

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO


parser = argparse.ArgumentParser()

parser.add_argument(
    "--label",
    required=True,
    choices=["safe", "covered"],
)

parser.add_argument(
    "--frames",
    type=int,
    default=5,
)

args = parser.parse_args()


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

OUT = (
    Path(
        "/home/pi4/camera_final_live/"
        "fixed_head_crop"
    )
    /
    args.label
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# IMPORT WORKER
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


baby = YOLO(
    str(BABY_MODEL),
    task="detect"
)


# ============================================================
# FIXED HEAD CROP
# ============================================================

def fixed_head_crop(roi):

    h, w = roi.shape[:2]

    side = min(
        float(h),
        0.45 * float(w),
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
        x1:x2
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

print("=" * 80)
print(
    "FIXED HEAD CROP -",
    args.label.upper()
)
print("=" * 80)

time.sleep(3)


saved = 0


try:

    for i in range(
        1,
        args.frames + 1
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


        # Final live orientation candidate.
        frame = cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE,
        )


        result = baby.predict(
            source=frame,
            imgsz=416,
            conf=0.001,
            verbose=False,
            device="cpu",
        )[0]


        if (
            result.boxes is None
            or len(result.boxes) == 0
        ):
            print(
                f"frame={i:02d}: NO BABY"
            )
            continue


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


        if baby_conf < 0.020:

            print(
                f"frame={i:02d}: "
                f"BABY BLOCKED "
                f"{baby_conf:.4f}"
            )

            continue


        bbox = (
            result.boxes.xyxy[idx]
            .detach()
            .cpu()
            .numpy()
        )


        roi, _ = (
            worker.expanded_rect_crop(
                frame,
                bbox,
            )
        )


        head, box = (
            fixed_head_crop(
                roi
            )
        )


        cv2.imwrite(
            str(
                OUT /
                f"head_{i:02d}.jpg"
            ),
            head,
        )


        vis = roi.copy()

        x1, y1, x2, y2 = box

        cv2.rectangle(
            vis,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3,
        )


        cv2.imwrite(
            str(
                OUT /
                f"annotated_{i:02d}.jpg"
            ),
            vis,
        )


        saved += 1


        print(
            f"frame={i:02d} "
            f"baby={baby_conf:.3f} "
            f"roi={roi.shape[1]}x{roi.shape[0]} "
            f"head={head.shape[1]}x{head.shape[0]} "
            f"box={box}"
        )


finally:

    cam.stop()
    cam.close()


print()
print("=" * 80)
print("RESULT")
print("=" * 80)

print(
    "Saved:",
    saved,
    "/",
    args.frames
)

print(
    "Directory:",
    OUT
)
