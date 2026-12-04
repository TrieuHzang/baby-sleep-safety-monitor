from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import shutil

import cv2
import numpy as np


ROOT = Path(
    "/home/pi4/real_baby_validation_v2"
)

DATA_ROOT = (
    ROOT
    / "data"
    / "real_infant_posture_v4"
)

RESULT_DIR = (
    ROOT
    / "results"
    / "step232e1"
)

WORKER_PATH = Path(
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "runtime/vision_v2_2_dual_view.py"
)


VIDEOS = [
    # ---------------- SAFE ----------------

    (
        "old_safe_01",
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_safe_01.mp4",
        "SAFE",
    ),

    (
        "old_safe_02",
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_safe_02.mp4",
        "SAFE",
    ),

    (
        "plus_safe_01",
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_01.mp4",
        "SAFE",
    ),

    (
        "plus_safe_02",
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_02.mp4",
        "SAFE",
    ),

    (
        "plus_safe_03",
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_03.mp4",
        "SAFE",
    ),

    # ---------------- PRONE ----------------

    (
        "old_prone_01",
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_prone_01.mp4",
        "PRONE",
    ),

    (
        "old_prone_02",
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_prone_02.mp4",
        "PRONE",
    ),

    (
        "old_prone_tummy",
        "/home/pi4/web_external_v2/raw/"
        "prone_tummy_01.mp4",
        "PRONE",
    ),

    (
        "plus_prone_02",
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_02.mp4",
        "PRONE",
    ),

    (
        "plus_prone_03",
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_03.mp4",
        "PRONE",
    ),

    (
        "plus_prone_05",
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_05.mp4",
        "PRONE",
    ),

    (
        "plus_prone_06",
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_06.mp4",
        "PRONE",
    ),
]


SAMPLES_PER_VIDEO = 30

MIN_BABY_RATE = 0.80


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or
        spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot load {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def exact_crop(frame, bbox):

    h, w = frame.shape[:2]

    b = np.asarray(
        bbox,
        dtype=np.float32,
    ).reshape(-1)

    x1, y1, x2, y2 = b[:4]

    x1 = max(
        0,
        min(
            w - 1,
            int(np.floor(x1)),
        ),
    )

    y1 = max(
        0,
        min(
            h - 1,
            int(np.floor(y1)),
        ),
    )

    x2 = max(
        x1 + 1,
        min(
            w,
            int(np.ceil(x2)),
        ),
    )

    y2 = max(
        y1 + 1,
        min(
            h,
            int(np.ceil(y2)),
        ),
    )

    crop = frame[
        y1:y2,
        x1:x2
    ].copy()

    return (
        crop,
        [
            x1,
            y1,
            x2,
            y2,
        ],
    )


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def main():

    print("=" * 100)
    print(
        "STEP232E1 - BUILD REAL INFANT "
        "EXACT-BBOX DEVELOPMENT DATASET"
    )
    print("=" * 100)

    print(
        "FRESH test2: NOT USED"
    )

    print(
        "Crop policy: EXACT Baby V4 bbox"
    )

    print()

    if DATA_ROOT.exists():

        shutil.rmtree(
            DATA_ROOT
        )

    DATA_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    worker = load_module(
        "worker",
        WORKER_PATH,
    )

    worker.verify_artifacts()

    runtime = worker.load_runtime()

    manifest = []

    summaries = []

    total_safe = 0
    total_prone = 0

    # ========================================================
    # PROCESS EACH VIDEO
    # ========================================================

    for group_id, (
        name,
        filename,
        label,
    ) in enumerate(VIDEOS):

        path = Path(
            filename
        )

        if not path.exists():

            raise RuntimeError(
                f"Missing video: {path}"
            )

        out_dir = (
            DATA_ROOT
            / label.lower()
            / name
        )

        out_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        cap = cv2.VideoCapture(
            str(path)
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Cannot open: {path}"
            )

        total_frames = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        fps = float(
            cap.get(
                cv2.CAP_PROP_FPS
            )
        )

        if fps <= 0:
            fps = 25.0

        targets = set(
            np.linspace(
                0,
                total_frames - 1,
                SAMPLES_PER_VIDEO,
                dtype=int,
            ).tolist()
        )

        frame_id = 0

        requested = 0
        detected = 0

        confs = []

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            if frame_id not in targets:

                frame_id += 1
                continue

            requested += 1

            (
                baby_main,
                baby_conf,
                baby_bbox,
            ) = worker.detect_baby(
                frame,
                runtime,
            )

            if not baby_main:

                frame_id += 1
                continue

            crop, bbox = exact_crop(
                frame,
                baby_bbox,
            )

            if crop.size == 0:

                frame_id += 1
                continue

            detected += 1

            confs.append(
                float(
                    baby_conf
                )
            )

            crop_name = (
                f"{name}_"
                f"{frame_id:06d}.jpg"
            )

            crop_path = (
                out_dir
                / crop_name
            )

            ok_write = cv2.imwrite(
                str(
                    crop_path
                ),
                crop,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    95,
                ],
            )

            if not ok_write:

                raise RuntimeError(
                    f"Cannot save "
                    f"{crop_path}"
                )

            manifest.append({
                "group_id":
                    group_id,

                "video":
                    name,

                "label":
                    label,

                "source_video":
                    str(
                        path
                    ),

                "source_frame":
                    frame_id,

                "time_s":
                    float(
                        frame_id / fps
                    ),

                "baby_conf":
                    float(
                        baby_conf
                    ),

                "x1":
                    bbox[0],

                "y1":
                    bbox[1],

                "x2":
                    bbox[2],

                "y2":
                    bbox[3],

                "crop_path":
                    str(
                        crop_path
                    ),
            })

            if label == "SAFE":
                total_safe += 1
            else:
                total_prone += 1

            frame_id += 1

        cap.release()

        rate = (
            detected / requested
            if requested
            else 0.0
        )

        mean_conf = (
            float(
                np.mean(
                    confs
                )
            )
            if confs
            else None
        )

        status = (
            "PASS"
            if rate >= MIN_BABY_RATE
            else "FAIL"
        )

        summaries.append({
            "video":
                name,

            "label":
                label,

            "requested":
                requested,

            "detected":
                detected,

            "baby_rate":
                rate,

            "mean_baby_conf":
                mean_conf,

            "status":
                status,
        })

        print(
            f"{name:22s}"
            f" GT={label:5s}"
            f" Baby={detected:2d}/{requested:2d}"
            f" Rate={rate:.3f}"
            f" Crops={detected:2d}"
            f" {status}"
        )

        if status != "PASS":

            raise RuntimeError(
                f"Upstream Baby gate failed: "
                f"{name}"
            )

    # ========================================================
    # MANIFEST
    # ========================================================

    manifest_path = (
        RESULT_DIR
        / "step232e1_manifest.csv"
    )

    fields = [
        "group_id",
        "video",
        "label",
        "source_video",
        "source_frame",
        "time_s",
        "baby_conf",
        "x1",
        "y1",
        "x2",
        "y2",
        "crop_path",
    ]

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer_csv = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer_csv.writeheader()

        writer_csv.writerows(
            manifest
        )

    manifest_sha = sha256(
        manifest_path
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {
        "step":
            "STEP232E1",

        "status":
            "PASS",

        "scope":
            "REAL_INFANT_DEVELOPMENT",

        "fresh_test2_used":
            False,

        "crop_policy":
            "EXACT_BABY_V4_BBOX",

        "rotation":
            "NONE",

        "samples_per_video_target":
            SAMPLES_PER_VIDEO,

        "videos":
            len(
                VIDEOS
            ),

        "safe_videos":
            sum(
                label == "SAFE"
                for _, _, label
                in VIDEOS
            ),

        "prone_videos":
            sum(
                label == "PRONE"
                for _, _, label
                in VIDEOS
            ),

        "safe_crops":
            total_safe,

        "prone_crops":
            total_prone,

        "total_crops":
            len(
                manifest
            ),

        "manifest":
            str(
                manifest_path
            ),

        "manifest_sha256":
            manifest_sha,

        "per_video":
            summaries,
    }

    summary_path = (
        RESULT_DIR
        / "step232e1_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 100)
    print("STEP232E1 SUMMARY")
    print("=" * 100)

    print(
        "Videos      :",
        len(
            VIDEOS
        ),
    )

    print(
        "SAFE videos :",
        summary[
            "safe_videos"
        ],
    )

    print(
        "PRONE videos:",
        summary[
            "prone_videos"
        ],
    )

    print(
        "SAFE crops  :",
        total_safe,
    )

    print(
        "PRONE crops :",
        total_prone,
    )

    print(
        "TOTAL crops :",
        len(
            manifest
        ),
    )

    print(
        "Manifest SHA:",
        manifest_sha,
    )

    print(
        "FRESH test2 : UNTOUCHED"
    )

    print(
        "STATUS      : PASS"
    )


if __name__ == "__main__":
    main()
