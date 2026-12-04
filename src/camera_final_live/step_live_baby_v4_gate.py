import sys
import time
from pathlib import Path

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO


MODEL = Path(
    "/home/pi4/baby_monitor_v2_deploy/"
    "baby_monitor_pi_v2_candidate/"
    "models/vision_candidate_v2/"
    "baby_detector_v4.onnx"
)

OUT = Path(
    "/home/pi4/camera_final_live/"
    "baby_v4_gate"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

THRESHOLD = 0.020

WIDTH = 1280
HEIGHT = 960

CYCLES = 40


print("=" * 76)
print("FINAL LIVE BABY V4 GATE TEST")
print("=" * 76)

print("Model    :", MODEL)
print("Threshold:", THRESHOLD)

if not MODEL.exists():
    raise FileNotFoundError(
        f"Baby model not found: {MODEL}"
    )

model = YOLO(str(MODEL))

tuning = Picamera2.load_tuning_file(
    "imx219_noir.json",
    dir="/usr/share/libcamera/ipa/rpi/vc4",
)

picam2 = Picamera2(
    tuning=tuning
)

config = picam2.create_video_configuration(
    main={
        "size": (WIDTH, HEIGHT),
        "format": "RGB888",
    },
    sensor={
        "output_size": (1640, 1232),
        "bit_depth": 10,
    },
    buffer_count=3,
    queue=False,
)

picam2.configure(config)

picam2.start()

print()
print("Warm-up camera 5 seconds...")
time.sleep(5)

main_count = 0
blocked_count = 0

confidences = []
times_ms = []

last_timestamp = None

try:

    for cycle in range(
        1,
        CYCLES + 1
    ):

        request = picam2.capture_request(
            flush=True
        )

        try:

            metadata = request.get_metadata()

            frame_rgb = request.make_array(
                "main"
            )

        finally:
            request.release()

        timestamp = metadata.get(
            "SensorTimestamp"
        )

        if (
            last_timestamp is not None
            and timestamp is not None
            and timestamp <= last_timestamp
        ):
            print(
                f"{cycle:02d}: "
                "STALE FRAME SKIPPED"
            )
            continue

        last_timestamp = timestamp

        # Ultralytics/OpenCV workflow uses BGR.
        frame_bgr = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        start = time.perf_counter()

        results = model.predict(
            source=frame_bgr,
            imgsz=416,
            conf=0.001,
            verbose=False,
            device="cpu",
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        times_ms.append(
            elapsed_ms
        )

        top_conf = 0.0
        top_box = None

        result = results[0]

        if (
            result.boxes is not None
            and len(result.boxes) > 0
        ):

            confs = (
                result.boxes.conf
                .detach()
                .cpu()
                .numpy()
            )

            index = int(
                np.argmax(confs)
            )

            top_conf = float(
                confs[index]
            )

            xyxy = (
                result.boxes.xyxy[index]
                .detach()
                .cpu()
                .numpy()
                .astype(int)
            )

            top_box = xyxy.tolist()

        confidences.append(
            top_conf
        )

        is_main = (
            top_conf >= THRESHOLD
        )

        if is_main:
            main_count += 1
            state = "MAIN"
        else:
            blocked_count += 1
            state = "NO_BABY"

        print(
            f"cycle={cycle:02d} "
            f"conf={top_conf:.6f} "
            f"gate={state:<8} "
            f"infer={elapsed_ms:.1f} ms"
        )

        if cycle in (
            1,
            10,
            20,
            30,
            40
        ):

            display = frame_bgr.copy()

            if top_box is not None:

                x1, y1, x2, y2 = top_box

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0)
                    if is_main
                    else (0, 0, 255),
                    3
                )

                cv2.putText(
                    display,
                    f"{state} {top_conf:.4f}",
                    (
                        x1,
                        max(30, y1 - 10)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (
                        0, 255, 0
                    )
                    if is_main
                    else (
                        0, 0, 255
                    ),
                    2
                )

            cv2.imwrite(
                str(
                    OUT /
                    f"cycle_{cycle:02d}.jpg"
                ),
                display
            )

finally:

    picam2.stop()
    picam2.close()


confidences = np.asarray(
    confidences,
    dtype=np.float64
)

times_ms = np.asarray(
    times_ms,
    dtype=np.float64
)

total = len(confidences)

main_ratio = (
    main_count / total
    if total
    else 0.0
)

print()
print("=" * 76)
print("BABY V4 LIVE SUMMARY")
print("=" * 76)

print(
    "Processed cycles :",
    total
)

print(
    "MAIN cycles      :",
    main_count
)

print(
    "NO_BABY cycles   :",
    blocked_count
)

print(
    f"MAIN ratio       : "
    f"{main_ratio * 100:.2f}%"
)

if total:

    print(
        f"Min confidence   : "
        f"{confidences.min():.6f}"
    )

    print(
        f"Mean confidence  : "
        f"{confidences.mean():.6f}"
    )

    print(
        f"Max confidence   : "
        f"{confidences.max():.6f}"
    )

    print(
        f"Mean inference   : "
        f"{times_ms.mean():.2f} ms"
    )


print()

if (
    total >= 35
    and main_ratio >= 0.95
):
    print(
        "BABY LIVE GATE: PASS"
    )
else:
    print(
        "BABY LIVE GATE: REVIEW"
    )
