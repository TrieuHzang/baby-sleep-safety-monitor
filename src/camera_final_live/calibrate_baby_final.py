import sys
import time

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO


MODEL = (
    "/home/pi4/baby_monitor_v2_deploy/"
    "baby_monitor_pi_v2_candidate/"
    "models/vision_candidate_v2/"
    "baby_detector_v4.onnx"
)

OUT = (
    "/home/pi4/camera_final_live/"
    "baby_calibration_final.jpg"
)

N = 10
THRESHOLD = 0.020


model = YOLO(
    MODEL,
    task="detect",
)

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

print("Camera warm-up 3 s...")
time.sleep(3)


results_all = []
last_frame = None
last_box = None
last_conf = 0.0


try:

    for i in range(1, N + 1):

        req = cam.capture_request(
            flush=True
        )

        try:
            frame = req.make_array(
                "main"
            )
        finally:
            req.release()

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

            conf = 0.0
            wp = 0.0
            hp = 0.0
            ap = 0.0
            box = None

        else:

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
            ap = 100.0 * bw * bh / (
                w * h
            )

        results_all.append(
            (
                conf,
                wp,
                hp,
                ap,
            )
        )

        print(
            f"cycle={i:02d} "
            f"conf={conf:.6f} "
            f"gate={'MAIN' if conf >= THRESHOLD else 'BLOCKED':7s} "
            f"width={wp:.2f}% "
            f"height={hp:.2f}% "
            f"area={ap:.2f}%"
        )

        last_frame = frame.copy()
        last_box = box
        last_conf = conf


finally:
    cam.stop()
    cam.close()


arr = np.asarray(
    results_all,
    dtype=np.float64
)

main_count = int(
    np.sum(
        arr[:, 0] >= THRESHOLD
    )
)

print()
print("=" * 76)
print("FINAL BABY SCENE CALIBRATION")
print("=" * 76)

print(
    "MAIN             :",
    f"{main_count}/{N}"
)

print(
    "Confidence       :",
    f"min={arr[:,0].min():.6f} "
    f"mean={arr[:,0].mean():.6f} "
    f"max={arr[:,0].max():.6f}"
)

print(
    "BBox width mean  :",
    f"{arr[:,1].mean():.2f}%"
)

print(
    "BBox height mean :",
    f"{arr[:,2].mean():.2f}%"
)

print(
    "BBox area mean   :",
    f"{arr[:,3].mean():.2f}%"
)

print()
print(
    "REFERENCE GOOD:"
)
print(
    "confidence=0.846166 "
    "width=35.77% "
    "height=68.59% "
    "area=24.53%"
)


if (
    last_frame is not None
    and last_box is not None
):

    x1, y1, x2, y2 = (
        last_box.astype(int)
    )

    cv2.rectangle(
        last_frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3,
    )

    cv2.putText(
        last_frame,
        f"baby {last_conf:.4f}",
        (
            max(0, x1),
            max(30, y1 - 10),
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.imwrite(
        OUT,
        last_frame,
    )

    print()
    print(
        "Saved:",
        OUT
    )


print()

if (
    main_count == N
    and arr[:,0].min() >= 0.050
    and 55.0 <= arr[:,2].mean() <= 80.0
):
    print(
        "SCENE CALIBRATION: READY"
    )
else:
    print(
        "SCENE CALIBRATION: ADJUST CAMERA"
    )
