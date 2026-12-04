import sys
import time
from pathlib import Path
from statistics import mean

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO

import importlib.util


ROOT = Path(
    "/home/pi4/baby_monitor_live_v1/"
    "baby_monitor_pi_v2_live_candidate"
)

WORKER = (
    ROOT /
    "runtime/vision_worker_v2_live_final_bgrfix.py"
)

BABY_MODEL = (
    ROOT /
    "models/vision_candidate_v2/"
    "baby_detector_v4.onnx"
)

FACE_MODEL = (
    ROOT /
    "models/vision/"
    "face_coverage_detector.onnx"
)

OUT = Path(
    "/home/pi4/camera_final_live/"
    "face_head_zone"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

N = 12

BABY_THRESHOLD = 0.020
FACE_THRESHOLD = 0.045

# Anatomical head-zone rule:
# rightmost one third of horizontal Baby ROI.
HEAD_ZONE_X_MIN_RATIO = 2.0 / 3.0

CONFIRM_COUNT = 3


# ============================================================
# IMPORT EXACT CROP FUNCTION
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


baby = YOLO(
    str(BABY_MODEL),
    task="detect"
)

face = YOLO(
    str(FACE_MODEL),
    task="detect"
)


print("=" * 80)
print("LIVE SAFE - FACE HEAD-ZONE DIAGNOSTIC")
print("=" * 80)

print(
    "Face threshold:",
    FACE_THRESHOLD
)

print(
    "Head zone     : x-center >= "
    f"{HEAD_ZONE_X_MIN_RATIO:.3f} ROI width"
)

print(
    "Confirm count :",
    CONFIRM_COUNT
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

print()
print("Camera warm-up 3 s...")
time.sleep(3)


raw_scores_all = []
filtered_scores_all = []

raw_risk_count = 0
filtered_risk_count = 0

filtered_streak = 0
filtered_confirmed_frames = 0

last_vis = None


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

        # Orientation already shown to work for posture.
        frame = cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE
        )


        # ----------------------------------------------------
        # BABY
        # ----------------------------------------------------

        baby_result = baby.predict(
            source=frame,
            imgsz=416,
            conf=0.001,
            verbose=False,
            device="cpu",
        )[0]

        if (
            baby_result.boxes is None
            or len(baby_result.boxes) == 0
        ):
            print(
                f"cycle={cycle:02d} NO BABY"
            )
            continue

        baby_confs = (
            baby_result.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )

        baby_idx = int(
            np.argmax(baby_confs)
        )

        baby_conf = float(
            baby_confs[baby_idx]
        )

        baby_box = (
            baby_result.boxes.xyxy[baby_idx]
            .detach()
            .cpu()
            .numpy()
        )

        if baby_conf < BABY_THRESHOLD:

            print(
                f"cycle={cycle:02d} "
                f"baby={baby_conf:.4f} BLOCKED"
            )

            continue


        roi, crop_box = (
            worker.expanded_rect_crop(
                frame,
                baby_box,
            )
        )


        # ----------------------------------------------------
        # FACE MODEL ON SAME FULL BABY ROI
        # ----------------------------------------------------

        face_result = face.predict(
            source=roi,
            imgsz=416,
            conf=0.001,
            verbose=False,
            device="cpu",
        )[0]


        raw_scores = {
            "face_clear": 0.0,
            "face_partially_covered": 0.0,
            "face_covered": 0.0,
        }

        filtered_scores = {
            "face_clear": 0.0,
            "face_partially_covered": 0.0,
            "face_covered": 0.0,
        }


        rh, rw = roi.shape[:2]

        vis = roi.copy()

        # Head-zone boundary.
        zone_x = int(
            round(
                rw *
                HEAD_ZONE_X_MIN_RATIO
            )
        )

        cv2.line(
            vis,
            (zone_x, 0),
            (zone_x, rh - 1),
            (255, 255, 255),
            3,
        )


        if (
            face_result.boxes is not None
            and len(face_result.boxes) > 0
        ):

            for i in range(
                len(face_result.boxes)
            ):

                cls_id = int(
                    face_result.boxes.cls[i]
                    .detach()
                    .cpu()
                    .item()
                )

                conf = float(
                    face_result.boxes.conf[i]
                    .detach()
                    .cpu()
                    .item()
                )

                name = face.names[
                    cls_id
                ]

                if name not in raw_scores:
                    continue

                box = (
                    face_result.boxes.xyxy[i]
                    .detach()
                    .cpu()
                    .numpy()
                )

                x1, y1, x2, y2 = box

                cx = (
                    x1 + x2
                ) / 2.0

                # Existing raw behavior.
                raw_scores[name] = max(
                    raw_scores[name],
                    conf,
                )

                # New geometric post-filter.
                accepted = (
                    cx >= zone_x
                )

                if accepted:
                    filtered_scores[name] = max(
                        filtered_scores[name],
                        conf,
                    )


                color = (
                    (0, 255, 0)
                    if accepted
                    else (0, 0, 255)
                )

                x1i, y1i, x2i, y2i = (
                    box.astype(int)
                )

                cv2.rectangle(
                    vis,
                    (x1i, y1i),
                    (x2i, y2i),
                    color,
                    2,
                )

                cv2.putText(
                    vis,
                    (
                        f"{name} "
                        f"{conf:.3f} "
                        f"{'KEEP' if accepted else 'DROP'}"
                    ),
                    (
                        max(0, x1i),
                        max(
                            25,
                            y1i - 6
                        ),
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                )


        raw_risk_score = max(
            raw_scores[
                "face_partially_covered"
            ],
            raw_scores[
                "face_covered"
            ],
        )

        filtered_risk_score = max(
            filtered_scores[
                "face_partially_covered"
            ],
            filtered_scores[
                "face_covered"
            ],
        )


        raw_risk = (
            raw_risk_score
            >= FACE_THRESHOLD
        )

        filtered_risk = (
            filtered_risk_score
            >= FACE_THRESHOLD
        )


        raw_scores_all.append(
            raw_risk_score
        )

        filtered_scores_all.append(
            filtered_risk_score
        )


        if raw_risk:
            raw_risk_count += 1

        if filtered_risk:

            filtered_risk_count += 1
            filtered_streak += 1

        else:

            filtered_streak = 0


        confirmed = (
            filtered_streak
            >= CONFIRM_COUNT
        )

        if confirmed:
            filtered_confirmed_frames += 1


        print(
            f"cycle={cycle:02d} "
            f"baby={baby_conf:.3f} "
            f"raw={raw_risk_score:.4f} "
            f"head={filtered_risk_score:.4f} "
            f"risk={int(filtered_risk)} "
            f"streak={filtered_streak} "
            f"confirmed={int(confirmed)}"
        )


        last_vis = vis


finally:

    cam.stop()
    cam.close()


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 80)
print("FACE HEAD-ZONE SAFE RESULT")
print("=" * 80)

print(
    "Evaluated frames:",
    len(filtered_scores_all)
)

if raw_scores_all:

    print()
    print(
        "RAW risk min/mean/max:"
    )

    print(
        f"{min(raw_scores_all):.6f} / "
        f"{mean(raw_scores_all):.6f} / "
        f"{max(raw_scores_all):.6f}"
    )

    print(
        "RAW risk frames:",
        f"{raw_risk_count}/"
        f"{len(raw_scores_all)}"
    )


if filtered_scores_all:

    print()
    print(
        "HEAD-ZONE risk min/mean/max:"
    )

    print(
        f"{min(filtered_scores_all):.6f} / "
        f"{mean(filtered_scores_all):.6f} / "
        f"{max(filtered_scores_all):.6f}"
    )

    print(
        "HEAD-ZONE risk frames:",
        f"{filtered_risk_count}/"
        f"{len(filtered_scores_all)}"
    )

    print(
        "HEAD-ZONE confirmed frames:",
        filtered_confirmed_frames
    )


if last_vis is not None:

    image_path = (
        OUT /
        "safe_head_zone_last.jpg"
    )

    cv2.imwrite(
        str(image_path),
        last_vis
    )

    print()
    print(
        "Saved:",
        image_path
    )


safe_pass = (
    len(filtered_scores_all) == N
    and
    filtered_confirmed_frames == 0
)

print()
print(
    "SAFE HEAD-ZONE:",
    "PASS"
    if safe_pass
    else "REVIEW"
)
