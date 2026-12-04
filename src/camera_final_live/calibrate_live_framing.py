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
    "/home/pi4/camera_final_live"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

CYCLES = 10


print("=" * 76)
print("LIVE CAMERA FRAMING CALIBRATION")
print("=" * 76)

model = YOLO(
    str(MODEL),
    task="detect",
)

tuning = Picamera2.load_tuning_file(
    "imx219_noir.json",
    dir="/usr/share/libcamera/ipa/rpi/vc4",
)

picam2 = Picamera2(
    tuning=tuning
)

config = picam2.create_video_configuration(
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

picam2.configure(config)
picam2.start()

print("Warm-up 3 s...")
time.sleep(3)

width_pct = []
height_pct = []
area_pct = []
conf_values = []

last_image = None
last_box = None
last_conf = None

try:

    for cycle in range(
        1,
        CYCLES + 1
    ):

        request = picam2.capture_request(
            flush=True
        )

        try:
            frame = request.make_array(
                "main"
            )
        finally:
            request.release()

        # Picamera2 RGB888 NumPy array is
        # already BGR-compatible for OpenCV.
        h, w = frame.shape[:2]

        result = model.predict(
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
                "NO BABY"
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

        conf = float(
            confs[idx]
        )

        box = (
            result.boxes.xyxy[idx]
            .detach()
            .cpu()
            .numpy()
        )

        x1, y1, x2, y2 = box

        bw = max(
            0.0,
            x2 - x1
        )

        bh = max(
            0.0,
            y2 - y1
        )

        wp = 100.0 * bw / w
        hp = 100.0 * bh / h
        ap = 100.0 * (
            bw * bh
        ) / (
            w * h
        )

        width_pct.append(wp)
        height_pct.append(hp)
        area_pct.append(ap)
        conf_values.append(conf)

        print(
            f"cycle={cycle:02d} "
            f"conf={conf:.4f} "
            f"width={wp:.2f}% "
            f"height={hp:.2f}% "
            f"area={ap:.2f}%"
        )

        last_image = frame.copy()
        last_box = box.copy()
        last_conf = conf

finally:
    picam2.stop()
    picam2.close()


print()
print("=" * 76)
print("FRAMING SUMMARY")
print("=" * 76)

if not area_pct:
    print("NO VALID BABY DETECTION")
    raise SystemExit(1)

print(
    "Baby confidence mean :",
    f"{np.mean(conf_values):.4f}"
)

print(
    "BBox width mean      :",
    f"{np.mean(width_pct):.2f}%"
)

print(
    "BBox height mean     :",
    f"{np.mean(height_pct):.2f}%"
)

print(
    "BBox area mean       :",
    f"{np.mean(area_pct):.2f}%"
)

print()
print(
    "OLD SAFE REFERENCE   : "
    "width=92.69% "
    "height=50.50% "
    "area=46.81%"
)

print()
print(
    "PRACTICAL LIVE TARGET: "
    "area about 35-50%, "
    "prefer horizontal body orientation."
)


if (
    last_image is not None
    and last_box is not None
):

    x1, y1, x2, y2 = (
        last_box.astype(int)
    )

    cv2.rectangle(
        last_image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3,
    )

    cv2.putText(
        last_image,
        f"baby {last_conf:.3f}",
        (
            x1,
            max(
                30,
                y1 - 10
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    path = (
        OUT /
        "framing_calibration.jpg"
    )

    cv2.imwrite(
        str(path),
        last_image
    )

    print()
    print(
        "Annotated frame:",
        path
    )
