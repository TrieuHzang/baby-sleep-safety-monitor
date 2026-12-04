import sys
import time
import cv2
import numpy as np
import importlib.util
from pathlib import Path
from statistics import mean

sys.path.append("/usr/lib/python3/dist-packages")

from picamera2 import Picamera2
from ultralytics import YOLO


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

VIDEO_ROOT = Path(
    "/home/pi4/pi_live_tests/noir_v1"
)

OUT = Path(
    "/home/pi4/camera_final_live/"
    "face_headcrop_v1"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


BABY_THRESHOLD = 0.020
FACE_THRESHOLD = 0.045

CONTEXT_FACTOR = 1.20

# Fixed anatomical crop:
# after horizontal orientation, head is
# in the rightmost 40% of Baby ROI.
HEAD_X_MIN_RATIO = 0.60

CONFIRM_COUNT = 3
CLEAR_COUNT = 3

VIDEO_STRIDE = 5
LIVE_CYCLES = 12


# ============================================================
# EXACT CROP FUNCTION FROM WORKER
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


# ============================================================
# MODELS
# ============================================================

baby_model = YOLO(
    str(BABY_MODEL),
    task="detect"
)

face_model = YOLO(
    str(FACE_MODEL),
    task="detect"
)


print("=" * 84)
print("FACE HEADCROP V1 DIAGNOSTIC")
print("=" * 84)

print(
    "Baby threshold :",
    BABY_THRESHOLD
)

print(
    "Face threshold :",
    FACE_THRESHOLD
)

print(
    "Head crop      : rightmost "
    f"{(1.0 - HEAD_X_MIN_RATIO)*100:.0f}% "
    "of Baby ROI"
)

print(
    "Temporal       :",
    f"confirm={CONFIRM_COUNT}, "
    f"clear={CLEAR_COUNT}"
)


# ============================================================
# HELPERS
# ============================================================

def baby_roi(image):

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

    conf = float(
        confs[idx]
    )

    if conf < BABY_THRESHOLD:
        return None

    box = (
        result.boxes.xyxy[idx]
        .detach()
        .cpu()
        .numpy()
    )

    roi, crop_box = (
        worker.expanded_rect_crop(
            image,
            box,
        )
    )

    return (
        conf,
        roi,
        crop_box,
    )


def get_head_crop(roi):

    h, w = roi.shape[:2]

    x1 = int(
        round(
            HEAD_X_MIN_RATIO * w
        )
    )

    x1 = max(
        0,
        min(
            w - 1,
            x1
        )
    )

    head = roi[
        0:h,
        x1:w
    ]

    return (
        head,
        x1,
    )


def face_scores(head):

    result = face_model.predict(
        source=head,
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

            name = face_model.names[
                cls_id
            ]

            if name not in scores:
                continue

            if conf > scores[name]:

                scores[name] = conf

                boxes[name] = (
                    result.boxes.xyxy[i]
                    .detach()
                    .cpu()
                    .numpy()
                )

    risk = max(
        scores[
            "face_partially_covered"
        ],
        scores[
            "face_covered"
        ],
    )

    predicted = max(
        scores,
        key=scores.get,
    )

    return (
        scores,
        boxes,
        risk,
        predicted,
    )


def temporal_summary(raw_flags):

    state = "SAFE"

    risk_streak = 0
    safe_streak = 0

    confirmed_frames = 0

    first_confirm = None

    for idx, risk in enumerate(
        raw_flags,
        start=1
    ):

        if risk:

            risk_streak += 1
            safe_streak = 0

        else:

            safe_streak += 1
            risk_streak = 0

        if (
            state != "CONFIRMED_FACE"
            and
            risk_streak
            >= CONFIRM_COUNT
        ):

            state = "CONFIRMED_FACE"

            if first_confirm is None:
                first_confirm = idx

        elif (
            state == "CONFIRMED_FACE"
            and
            safe_streak
            >= CLEAR_COUNT
        ):

            state = "SAFE"

        if state == "CONFIRMED_FACE":
            confirmed_frames += 1

    return (
        confirmed_frames,
        first_confirm,
    )


def analyse_frames(
    name,
    frames,
    save_example=True,
):

    risks = []
    raw_flags = []
    baby_confs = []

    clear_scores = []
    partial_scores = []
    covered_scores = []

    example_saved = False

    evaluated = 0

    for frame_index, image in frames:

        result = baby_roi(
            image
        )

        if result is None:

            print(
                f"{name} frame={frame_index}: "
                "BABY BLOCKED"
            )

            continue

        baby_conf, roi, crop_box = (
            result
        )

        head, head_x1 = (
            get_head_crop(
                roi
            )
        )

        (
            scores,
            boxes,
            risk,
            predicted,
        ) = face_scores(
            head
        )

        evaluated += 1

        baby_confs.append(
            baby_conf
        )

        risks.append(
            risk
        )

        raw_flags.append(
            risk >= FACE_THRESHOLD
        )

        clear_scores.append(
            scores["face_clear"]
        )

        partial_scores.append(
            scores[
                "face_partially_covered"
            ]
        )

        covered_scores.append(
            scores["face_covered"]
        )


        print(
            f"{name} "
            f"frame={frame_index:03d} "
            f"baby={baby_conf:.3f} "
            f"clear={scores['face_clear']:.4f} "
            f"partial="
            f"{scores['face_partially_covered']:.4f} "
            f"covered={scores['face_covered']:.4f} "
            f"risk={risk:.4f} "
            f"raw={int(risk >= FACE_THRESHOLD)}"
        )


        if (
            save_example
            and
            not example_saved
        ):

            cv2.imwrite(
                str(
                    OUT /
                    f"{name.lower()}_roi.jpg"
                ),
                roi
            )

            cv2.imwrite(
                str(
                    OUT /
                    f"{name.lower()}_head.jpg"
                ),
                head
            )

            vis = head.copy()

            for cls_name, box in boxes.items():

                if box is None:
                    continue

                x1, y1, x2, y2 = (
                    box.astype(int)
                )

                cv2.rectangle(
                    vis,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    vis,
                    (
                        f"{cls_name} "
                        f"{scores[cls_name]:.3f}"
                    ),
                    (
                        max(0, x1),
                        max(
                            25,
                            y1 - 5
                        ),
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 255, 0),
                    1
                )

            cv2.imwrite(
                str(
                    OUT /
                    f"{name.lower()}_head_boxes.jpg"
                ),
                vis
            )

            example_saved = True


    confirmed_frames, first_confirm = (
        temporal_summary(
            raw_flags
        )
    )


    print()
    print("=" * 84)
    print(name)
    print("=" * 84)

    print(
        "Evaluated:",
        evaluated
    )

    if baby_confs:

        print(
            "Baby conf min/mean/max:",
            f"{min(baby_confs):.6f} / "
            f"{mean(baby_confs):.6f} / "
            f"{max(baby_confs):.6f}"
        )

    if risks:

        print(
            "Face risk min/mean/max:",
            f"{min(risks):.6f} / "
            f"{mean(risks):.6f} / "
            f"{max(risks):.6f}"
        )

        print(
            "Raw risk:",
            f"{sum(raw_flags)}/"
            f"{len(raw_flags)}"
        )

        print(
            "Confirmed frames:",
            confirmed_frames
        )

        print(
            "First confirm:",
            first_confirm
        )

        print()
        print(
            "Class mean:"
        )

        print(
            "  clear   :",
            f"{mean(clear_scores):.6f}"
        )

        print(
            "  partial :",
            f"{mean(partial_scores):.6f}"
        )

        print(
            "  covered :",
            f"{mean(covered_scores):.6f}"
        )

    return {
        "evaluated":
            evaluated,

        "raw_risk":
            sum(raw_flags),

        "confirmed":
            confirmed_frames,

        "risk_mean":
            mean(risks)
            if risks
            else None,

        "first_confirm":
            first_confirm,
    }


# ============================================================
# OLD RECORDED SAFE / COVERED
# ============================================================

def video_frames(
    path,
    stride=5,
):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open {path}"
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
                    frame
                )
            )

        index += 1

    cap.release()

    return selected


print()
print("#" * 84)
print("OLD RECORDED SAFE")
print("#" * 84)

old_safe = analyse_frames(
    "OLD_SAFE",
    video_frames(
        VIDEO_ROOT /
        "safe_noir_v1.mp4",
        VIDEO_STRIDE,
    )
)


print()
print("#" * 84)
print("OLD RECORDED COVERED")
print("#" * 84)

old_covered = analyse_frames(
    "OLD_COVERED",
    video_frames(
        VIDEO_ROOT /
        "covered_noir_v1.mp4",
        VIDEO_STRIDE,
    )
)


# ============================================================
# CURRENT LIVE SAFE
# ============================================================

print()
print("#" * 84)
print("CURRENT LIVE SAFE - ROTATE 90 CW")
print("#" * 84)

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

cam.configure(config)
cam.start()

time.sleep(3)

live_frames = []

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

        frame = cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE
        )

        live_frames.append(
            (
                i,
                frame
            )
        )

finally:

    cam.stop()
    cam.close()


live_safe = analyse_frames(
    "LIVE_SAFE",
    live_frames
)


# ============================================================
# ACCEPTANCE SUMMARY
# ============================================================

print()
print("=" * 84)
print("HEADCROP V1 SUMMARY")
print("=" * 84)

print(
    "OLD SAFE:"
)

print(
    old_safe
)

print()
print(
    "OLD COVERED:"
)

print(
    old_covered
)

print()
print(
    "LIVE SAFE:"
)

print(
    live_safe
)


safe_old_ok = (
    old_safe[
        "confirmed"
    ] == 0
)

covered_old_ok = (
    old_covered[
        "confirmed"
    ] > 0
)

safe_live_ok = (
    live_safe[
        "confirmed"
    ] == 0
)


print()
print(
    "OLD SAFE gate    :",
    "PASS"
    if safe_old_ok
    else "FAIL"
)

print(
    "OLD COVERED gate :",
    "PASS"
    if covered_old_ok
    else "FAIL"
)

print(
    "LIVE SAFE gate   :",
    "PASS"
    if safe_live_ok
    else "FAIL"
)


candidate_ok = (
    safe_old_ok
    and
    covered_old_ok
    and
    safe_live_ok
)


print()
print(
    "HEADCROP V1:",
    "CANDIDATE PASS"
    if candidate_ok
    else "REVIEW"
)
