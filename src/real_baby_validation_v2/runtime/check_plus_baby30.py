from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

MODEL = (
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "models/vision_candidate_v2/baby_detector_v4.onnx"
)

ROOT = Path("/home/pi4/real_baby_dev_plus")

model = YOLO(
    MODEL,
    task="detect",
)

for path in sorted(ROOT.glob("*.mp4")):

    cap = cv2.VideoCapture(str(path))

    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    targets = np.linspace(
        0,
        total - 1,
        30,
        dtype=int,
    )

    detected = 0

    for idx in targets:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(idx),
        )

        ok, frame = cap.read()

        if not ok:
            continue

        r = model.predict(
            frame,
            imgsz=416,
            conf=0.020,
            verbose=False,
        )[0]

        if (
            r.boxes is not None
            and len(r.boxes) > 0
        ):
            detected += 1

    cap.release()

    print(
        f"{path.name:22s}"
        f" Baby={detected:2d}/30"
        f" Rate={detected/30:.3f}"
    )
