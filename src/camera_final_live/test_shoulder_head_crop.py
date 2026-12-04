import sys
import time
import json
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

POSE_MODEL = (
    ROOT /
    "models/posture/"
    "rtmpose_m_body17_256x192.onnx"
)

HELPER = (
    ROOT /
    "models/posture/"
    "rtmpose_onnxruntime_openmmlab_official.py"
)

BASE = Path(
    "/home/pi4/camera_final_live/"
    "shoulder_head_crop"
)

CALIB = json.loads(
    (
        BASE /
        "head_crop_calibration.json"
    ).read_text(
        encoding="utf-8"
    )
)

OUT = BASE / args.label

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------

spec = importlib.util.spec_from_file_location(
    "worker",
    WORKER,
)

worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


pose_spec = importlib.util.spec_from_file_location(
    "pose_runtime",
    HELPER,
)

pose = importlib.util.module_from_spec(
    pose_spec
)

pose_spec.loader.exec_module(pose)


baby = YOLO(
    str(BABY_MODEL),
    task="detect",
)

session = pose.build_session(
    str(POSE_MODEL),
    "cpu",
)

shape = session.get_inputs()[0].shape

model_h = int(shape[2])
model_w = int(shape[3])


# ------------------------------------------------------------
# CROP FROM SHOULDERS ONLY
# ------------------------------------------------------------

def shoulder_head_crop(
    roi,
    keypoints,
):

    k = np.asarray(
        keypoints,
        dtype=np.float64,
    )

    ls = k[5]
    rs = k[6]

    midpoint = (
        ls + rs
    ) / 2.0

    dist = float(
        np.linalg.norm(
            ls - rs
        )
    )

    dx = (
        CALIB["dx_ratio"]
        * dist
    )

    dy = (
        CALIB["dy_ratio"]
        * dist
    )

    cx = (
        midpoint[0] + dx
    )

    cy = (
        midpoint[1] + dy
    )

    side = (
        CALIB["side_ratio"]
        * dist
    )

    h, w = roi.shape[:2]

    # Keep scale sensible.
    side = max(
        120.0,
        side,
    )

    side = min(
        float(min(h, w)),
        side,
    )

    x1 = int(round(
        cx - side / 2
    ))

    y1 = int(round(
        cy - side / 2
    ))

    x2 = int(round(
        cx + side / 2
    ))

    y2 = int(round(
        cy + side / 2
    ))


    if x1 < 0:
        x2 -= x1
        x1 = 0

    if y1 < 0:
        y2 -= y1
        y1 = 0

    if x2 > w:
        shift = x2 - w
        x1 -= shift
        x2 = w

    if y2 > h:
        shift = y2 - h
        y1 -= shift
        y2 = h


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
        (x1, y1, x2, y2),
        dist,
    )


# ------------------------------------------------------------
# CAMERA
# ------------------------------------------------------------

tuning = Picamera2.load_tuning_file(
    "imx219_noir.json",
    dir="/usr/share/libcamera/ipa/rpi/vc4",
)

cam = Picamera2(tuning=tuning)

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

time.sleep(3)


print("=" * 80)
print(
    "SHOULDER HEAD CROP -",
    args.label.upper()
)
print("=" * 80)

print(
    "Calibration:",
    CALIB
)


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
            continue


        bbox = (
            result.boxes.xyxy[idx]
            .detach()
            .cpu()
            .numpy()
        )

        roi, _ = worker.expanded_rect_crop(
            frame,
            bbox,
        )


        pose_input, center, scale = (
            pose.preprocess(
                roi,
                (model_w, model_h),
            )
        )

        outputs = pose.inference(
            session,
            pose_input,
        )

        keypoints, scores = pose.postprocess(
            outputs,
            (model_w, model_h),
            center,
            scale,
        )


        crop, box, shoulder_dist = (
            shoulder_head_crop(
                roi,
                keypoints[0],
            )
        )


        cv2.imwrite(
            str(
                OUT /
                f"head_{i:02d}.jpg"
            ),
            crop,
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


        # shoulders
        for index in [5, 6]:

            x = int(
                round(
                    keypoints[0][index][0]
                )
            )

            y = int(
                round(
                    keypoints[0][index][1]
                )
            )

            cv2.circle(
                vis,
                (x, y),
                7,
                (0, 255, 255),
                -1,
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
            f"shoulder={shoulder_dist:.1f} "
            f"crop={crop.shape[1]}x"
            f"{crop.shape[0]}"
        )


finally:

    cam.stop()
    cam.close()


print()
print(
    "Saved:",
    saved,
    "/",
    args.frames
)
