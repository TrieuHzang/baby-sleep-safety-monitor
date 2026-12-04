import sys
import time
import importlib.util
from pathlib import Path
from statistics import mean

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

RTMPOSE_HELPER = (
    ROOT /
    "models/posture/"
    "rtmpose_onnxruntime_openmmlab_official.py"
)

OUT = Path(
    "/home/pi4/camera_final_live/"
    "live_covered_rtmpose"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


BABY_THRESHOLD = 0.020

# Candidate threshold after robustness check.
FACE_VIS_THRESHOLD = 0.40

CONFIRM_COUNT = 3
CLEAR_COUNT = 3

N = 20


# ============================================================
# IMPORT EXACT RUNTIME
# ============================================================

spec = importlib.util.spec_from_file_location(
    "worker",
    WORKER
)

worker = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(worker)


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

baby = YOLO(
    str(BABY_MODEL),
    task="detect"
)

pose_session = pose_module.build_session(
    str(RTMPOSE_MODEL),
    "cpu",
)

shape = (
    pose_session
    .get_inputs()[0]
    .shape
)

model_h = int(shape[2])
model_w = int(shape[3])


# ============================================================
# CAMERA
# ============================================================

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
print("LIVE COVERED - RTMPOSE FACE VISIBILITY")
print("=" * 80)

print(
    "Rule: COVERED if face_core_min <=",
    FACE_VIS_THRESHOLD
)

print(
    "Temporal:",
    f"confirm={CONFIRM_COUNT}, clear={CLEAR_COUNT}"
)

print()
print("Camera warm-up 3 s...")
time.sleep(3)


values = []
baby_confs = []

raw_count = 0

state = "SAFE"
risk_streak = 0
safe_streak = 0

confirmed_frames = 0
first_confirm = None


try:

    for cycle in range(
        1,
        N + 1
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


        # Locked posture/live orientation.
        frame = cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE
        )


        # ----------------------------------------------------
        # BABY
        # ----------------------------------------------------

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
                f"cycle={cycle:02d} "
                "BABY BLOCKED"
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

        if baby_conf < BABY_THRESHOLD:

            print(
                f"cycle={cycle:02d} "
                f"baby={baby_conf:.4f} "
                "BLOCKED"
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


        # ----------------------------------------------------
        # RTMPOSE
        # ----------------------------------------------------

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


        s = np.asarray(
            scores[0],
            dtype=np.float64,
        )

        nose = float(s[0])
        left_eye = float(s[1])
        right_eye = float(s[2])

        face_core_min = min(
            nose,
            left_eye,
            right_eye,
        )


        values.append(
            face_core_min
        )

        baby_confs.append(
            baby_conf
        )


        raw_risk = (
            face_core_min
            <= FACE_VIS_THRESHOLD
        )


        if raw_risk:

            raw_count += 1
            risk_streak += 1
            safe_streak = 0

        else:

            safe_streak += 1
            risk_streak = 0


        if (
            state != "CONFIRMED_FACE"
            and
            risk_streak >= CONFIRM_COUNT
        ):

            state = "CONFIRMED_FACE"

            if first_confirm is None:
                first_confirm = cycle


        elif (
            state == "CONFIRMED_FACE"
            and
            safe_streak >= CLEAR_COUNT
        ):

            state = "SAFE"


        confirmed = (
            state == "CONFIRMED_FACE"
        )

        if confirmed:
            confirmed_frames += 1


        print(
            f"cycle={cycle:02d} "
            f"baby={baby_conf:.3f} "
            f"nose={nose:.4f} "
            f"leye={left_eye:.4f} "
            f"reye={right_eye:.4f} "
            f"face_min={face_core_min:.4f} "
            f"raw={int(raw_risk)} "
            f"state={state}"
        )


finally:

    cam.stop()
    cam.close()


print()
print("=" * 80)
print("LIVE COVERED RESULT")
print("=" * 80)

print(
    "Evaluated:",
    len(values),
    "/",
    N
)

if baby_confs:

    print(
        "Baby confidence min/mean/max:",
        f"{min(baby_confs):.6f} / "
        f"{mean(baby_confs):.6f} / "
        f"{max(baby_confs):.6f}"
    )

if values:

    print(
        "face_core_min min/mean/max:",
        f"{min(values):.6f} / "
        f"{mean(values):.6f} / "
        f"{max(values):.6f}"
    )

print(
    "Raw covered:",
    f"{raw_count}/{len(values)}"
)

print(
    "First confirm:",
    first_confirm
)

print(
    "Confirmed frames:",
    confirmed_frames
)


probe_pass = (
    len(values) >= 19
    and
    first_confirm is not None
    and
    confirmed_frames >= 15
)


print()
print(
    "LIVE COVERED PROBE:",
    "PASS"
    if probe_pass
    else "REVIEW"
)
