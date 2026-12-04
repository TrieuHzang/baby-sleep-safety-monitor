from pathlib import Path
import json

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(
    "/home/pi4/real_baby_validation_v2"
)

VIDEO_DIR = ROOT / "videos"

MODEL = Path(
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "models/vision_candidate_v2/"
    "baby_detector_v4.onnx"
)

OUT = (
    ROOT
    / "results"
    / "step232a_baby_v4_summary.json"
)

CONF = 0.020
IMGSZ = 416

# Sample by TIME rather than frame count,
# because videos use different FPS.
SAMPLE_INTERVAL_SEC = 0.5


def test_video(model, path):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():
        return {
            "video": path.name,
            "status": "OPEN_FAIL",
        }

    fps = float(
        cap.get(
            cv2.CAP_PROP_FPS
        )
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    duration = (
        total_frames / fps
        if fps > 0
        else 0.0
    )

    sample_times = np.arange(
        0.0,
        duration,
        SAMPLE_INTERVAL_SEC,
    )

    detected = 0
    confs = []

    rows = []

    for t in sample_times:

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            float(t * 1000.0),
        )

        ok, frame = cap.read()

        if not ok:
            continue

        # IMPORTANT:
        # Fresh real-infant videos are evaluated
        # in their natural/raw orientation.
        result = model.predict(
            source=frame,
            imgsz=IMGSZ,
            conf=CONF,
            verbose=False,
        )[0]

        boxes = result.boxes

        if (
            boxes is None
            or
            len(boxes) == 0
        ):
            rows.append({
                "time_s": float(t),
                "baby": False,
                "confidence": None,
            })

            continue

        conf_arr = (
            boxes.conf
            .cpu()
            .numpy()
        )

        best = float(
            np.max(
                conf_arr
            )
        )

        detected += 1
        confs.append(best)

        rows.append({
            "time_s": float(t),
            "baby": True,
            "confidence": best,
        })

    cap.release()

    sampled = len(rows)

    return {
        "video":
            path.name,

        "status":
            "OK",

        "fps":
            fps,

        "duration_s":
            duration,

        "sample_interval_s":
            SAMPLE_INTERVAL_SEC,

        "sampled":
            sampled,

        "detected":
            detected,

        "detection_rate":
            (
                detected / sampled
                if sampled
                else 0.0
            ),

        "mean_detected_conf":
            (
                float(
                    np.mean(
                        confs
                    )
                )
                if confs
                else None
            ),

        "timeline":
            rows,
    }


def main():

    print("=" * 92)
    print("STEP232A - BABY V4 FRESH REAL-INFANT VALIDATION")
    print("=" * 92)

    model = YOLO(
        str(MODEL),
        task="detect",
    )

    videos = sorted(
        VIDEO_DIR.glob(
            "*.mp4"
        )
    )

    results = []

    for path in videos:

        r = test_video(
            model,
            path,
        )

        results.append(r)

        if r["status"] != "OK":
            print(
                path.name,
                r["status"],
            )

            continue

        print(
            f"{path.name:26s}"
            f" | Baby={r['detected']:2d}/{r['sampled']:2d}"
            f" | Rate={r['detection_rate']:.4f}"
            f" | meanConf="
            f"{r['mean_detected_conf']:.4f}"
        )

    summary = {
        "step":
            "STEP232A",

        "scope":
            "FRESH_REAL_INFANT_VALIDATION",

        "rotation":
            "NONE_RAW_ORIENTATION",

        "baby_threshold":
            CONF,

        "imgsz":
            IMGSZ,

        "sample_interval_s":
            SAMPLE_INTERVAL_SEC,

        "results":
            results,
    }

    OUT.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "SUMMARY:",
        OUT,
    )


if __name__ == "__main__":
    main()
