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

OUT = (
    Path(
        "/home/pi4/camera_final_live/"
        "dynamic_head_crop"
    )
    /
    args.label
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


BABY_THRESHOLD = 0.020


# ============================================================
# IMPORT EXACT PIPELINE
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


pose_spec = importlib.util.spec_from_file_location(
    "rtmpose_runtime",
    RTMPOSE_HELPER,
)

pose_module = importlib.util.module_from_spec(
    pose_spec
)

pose_spec.loader.exec_module(
    pose_module
)


# ============================================================
# LOAD MODELS
# ============================================================

baby = YOLO(
    str(BABY_MODEL),
    task="detect",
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


# ============================================================
# HEAD CROP
# ============================================================

def build_head_crop(
    roi,
    keypoints,
):

    # COCO Body17:
    # 0 nose
    # 1 left eye
    # 2 right eye
    # 3 left ear
    # 4 right ear
    # 5 left shoulder
    # 6 right shoulder

    face_pts = np.asarray(
        keypoints[0:5],
        dtype=np.float64,
    )

    lshoulder = np.asarray(
        keypoints[5],
        dtype=np.float64,
    )

    rshoulder = np.asarray(
        keypoints[6],
        dtype=np.float64,
    )


    # Robust center of predicted facial points.
    center = np.median(
        face_pts,
        axis=0,
    )

    min_xy = face_pts.min(
        axis=0
    )

    max_xy = face_pts.max(
        axis=0
    )

    face_span = (
        max_xy - min_xy
    )

    shoulder_dist = float(
        np.linalg.norm(
            lshoulder - rshoulder
        )
    )


    # Fixed localization rule.
    # This is NOT a covered/clear decision.
    side = max(
        float(face_span[0]) * 2.2,
        float(face_span[1]) * 2.6,
        shoulder_dist * 0.90,
        96.0,
    )


    h, w = roi.shape[:2]

    side = min(
        side,
        float(
            min(h, w)
        ),
    )


    cx = float(
        center[0]
    )

    cy = float(
        center[1]
    )


    x1 = int(
        round(
            cx - side / 2.0
        )
    )

    y1 = int(
        round(
            cy - side / 2.0
        )
    )

    x2 = int(
        round(
            cx + side / 2.0
        )
    )

    y2 = int(
        round(
            cy + side / 2.0
        )
    )


    # Shift square back into image if needed.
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


    x1 = max(
        0,
        x1
    )

    y1 = max(
        0,
        y1
    )

    x2 = min(
        w,
        x2
    )

    y2 = min(
        h,
        y2
    )


    head = roi[
        y1:y2,
        x1:x2,
    ].copy()


    return (
        head,
        (
            x1,
            y1,
            x2,
            y2,
        ),
        face_pts,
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

cam.start()

print("=" * 80)
print(
    "DYNAMIC HEAD CROP CHECK -",
    args.label.upper()
)
print("=" * 80)

print(
    "Warm-up 3 seconds..."
)

time.sleep(
    3
)


saved = 0


try:

    for index in range(
        1,
        args.frames + 1
    ):

        request = cam.capture_request(
            flush=True
        )

        try:

            frame = request.make_array(
                "main"
            )

        finally:

            request.release()


        # Locked live/posture orientation.
        frame = cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE,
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
                f"frame={index:02d}: "
                "NO BABY"
            )

            continue


        confs = (
            result.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )

        baby_idx = int(
            np.argmax(
                confs
            )
        )

        baby_conf = float(
            confs[
                baby_idx
            ]
        )


        if (
            baby_conf
            < BABY_THRESHOLD
        ):

            print(
                f"frame={index:02d}: "
                f"BABY BLOCKED "
                f"{baby_conf:.4f}"
            )

            continue


        bbox = (
            result.boxes.xyxy[
                baby_idx
            ]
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


        kpts = np.asarray(
            keypoints[0],
            dtype=np.float64,
        )

        scores0 = np.asarray(
            scores[0],
            dtype=np.float64,
        )


        head, head_box, face_pts = (
            build_head_crop(
                roi,
                kpts,
            )
        )


        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        cv2.imwrite(
            str(
                OUT /
                f"head_{index:02d}.jpg"
            ),
            head,
        )


        vis = roi.copy()


        # Facial keypoints.
        for i in range(5):

            x = int(
                round(
                    kpts[i, 0]
                )
            )

            y = int(
                round(
                    kpts[i, 1]
                )
            )

            cv2.circle(
                vis,
                (
                    x,
                    y,
                ),
                6,
                (
                    0,
                    255,
                    255,
                ),
                -1,
            )

            cv2.putText(
                vis,
                f"{i}:{scores0[i]:.2f}",
                (
                    x + 5,
                    y - 5,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (
                    0,
                    255,
                    255,
                ),
                1,
            )


        x1, y1, x2, y2 = (
            head_box
        )

        cv2.rectangle(
            vis,
            (
                x1,
                y1,
            ),
            (
                x2,
                y2,
            ),
            (
                0,
                255,
                0,
            ),
            3,
        )


        cv2.imwrite(
            str(
                OUT /
                f"annotated_{index:02d}.jpg"
            ),
            vis,
        )


        saved += 1


        print(
            f"frame={index:02d} "
            f"baby={baby_conf:.3f} "
            f"head={head.shape[1]}x"
            f"{head.shape[0]} "
            f"nose={scores0[0]:.3f} "
            f"leye={scores0[1]:.3f} "
            f"reye={scores0[2]:.3f}"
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

print()
print(
    "HEAD CROP CHECK:",
    "PASS"
    if saved == args.frames
    else "REVIEW"
)
