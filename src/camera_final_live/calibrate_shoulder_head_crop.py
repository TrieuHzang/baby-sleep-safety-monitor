import sys
import time
import json
import importlib.util
from pathlib import Path
from statistics import median

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO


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

HELPER = (
    ROOT /
    "models/posture/"
    "rtmpose_onnxruntime_openmmlab_official.py"
)

OUT = Path(
    "/home/pi4/camera_final_live/"
    "shoulder_head_crop"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

CALIB = OUT / "head_crop_calibration.json"

N = 20


# ------------------------------------------------------------
# IMPORT RUNTIME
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


# ------------------------------------------------------------
# LOAD MODELS
# ------------------------------------------------------------

baby = YOLO(
    str(BABY_MODEL),
    task="detect",
)

session = pose.build_session(
    str(RTMPOSE_MODEL),
    "cpu",
)

shape = session.get_inputs()[0].shape

model_h = int(shape[2])
model_w = int(shape[3])


dx_ratios = []
dy_ratios = []
side_ratios = []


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

print("=" * 80)
print("SAFE SHOULDER-HEAD CALIBRATION")
print("=" * 80)

time.sleep(3)


try:

    for i in range(1, N + 1):

        req = cam.capture_request(
            flush=True
        )

        try:
            frame = req.make_array("main")
        finally:
            req.release()

        frame = cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE,
        )

        # Baby detector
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

        idx = int(np.argmax(confs))

        if float(confs[idx]) < 0.020:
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

        # RTMPose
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

        k = np.asarray(
            keypoints[0],
            dtype=np.float64,
        )

        # 0..4: nose, eyes, ears
        face_pts = k[0:5]

        # 5,6: shoulders
        ls = k[5]
        rs = k[6]

        shoulder_mid = (
            ls + rs
        ) / 2.0

        shoulder_dist = float(
            np.linalg.norm(
                ls - rs
            )
        )

        if shoulder_dist < 20:
            continue

        face_center = np.median(
            face_pts,
            axis=0,
        )

        face_min = face_pts.min(
            axis=0
        )

        face_max = face_pts.max(
            axis=0
        )

        span = face_max - face_min

        target_side = max(
            float(span[0]) * 2.2,
            float(span[1]) * 2.6,
            shoulder_dist * 0.90,
            96.0,
        )

        dx = (
            face_center[0]
            - shoulder_mid[0]
        ) / shoulder_dist

        dy = (
            face_center[1]
            - shoulder_mid[1]
        ) / shoulder_dist

        side_ratio = (
            target_side
            / shoulder_dist
        )

        dx_ratios.append(
            float(dx)
        )

        dy_ratios.append(
            float(dy)
        )

        side_ratios.append(
            float(side_ratio)
        )

        print(
            f"frame={i:02d} "
            f"shoulder={shoulder_dist:.1f} "
            f"dx={dx:.3f} "
            f"dy={dy:.3f} "
            f"side_ratio={side_ratio:.3f}"
        )


finally:
    cam.stop()
    cam.close()


if len(dx_ratios) < 10:
    raise RuntimeError(
        "Not enough valid SAFE calibration frames."
    )


data = {
    "orientation":
        "ROTATE_90_CLOCKWISE",

    "samples":
        len(dx_ratios),

    "dx_ratio":
        float(median(dx_ratios)),

    "dy_ratio":
        float(median(dy_ratios)),

    "side_ratio":
        float(median(side_ratios)),
}


CALIB.write_text(
    json.dumps(
        data,
        indent=2,
    ),
    encoding="utf-8",
)


print()
print("=" * 80)
print("CALIBRATION RESULT")
print("=" * 80)

print(json.dumps(
    data,
    indent=2
))

print()
print(
    "Saved:",
    CALIB
)
