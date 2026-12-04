from pathlib import Path
import csv
import hashlib
import importlib.util
import json

import cv2
import numpy as np


ROOT = Path(
    "/home/pi4/real_baby_validation_v2"
)

VIDEO_DIR = (
    ROOT
    / "videos"
)

RESULT_ROOT = (
    ROOT
    / "results"
    / "step232b"
)

OLD_SCRIPT = Path(
    "/home/pi4/posture_real_baby_test/"
    "runtime/test_real_baby_keypoints.py"
)

WORKER_PATH = Path(
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "runtime/vision_v2_2_dual_view.py"
)

STRIDE = 5


VIDEOS = {
    "baby_safe_01.mp4": {
        "type": "STATIC",
        "label": "SAFE",
    },

    "baby_safe_02.mp4": {
        "type": "STATIC",
        "label": "SAFE",
    },

    "baby_prone_01.mp4": {
        "type": "STATIC",
        "label": "PRONE",
        "face_note": "FACE_VISIBLE",
    },

    "baby_prone_02.mp4": {
        "type": "STATIC",
        "label": "PRONE",
        "face_note": "FACE_DOWN",
    },

    "baby_safe_to_prone.mp4": {
        "type": "TRANSITION",

        # Locked BEFORE posture analysis.
        "safe_end_s": 11.5,
        "prone_start_s": 13.0,
    },
}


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


def load_module(
    name,
    path,
):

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


def get_phase(
    video_name,
    time_s,
):

    policy = VIDEOS[
        video_name
    ]

    if policy["type"] == "STATIC":

        return policy[
            "label"
        ]

    safe_end = policy[
        "safe_end_s"
    ]

    prone_start = policy[
        "prone_start_s"
    ]

    if time_s <= safe_end:
        return "SAFE"

    if time_s < prone_start:
        return "TRANSITION"

    return "PRONE"


def mean_or_none(values):

    if not values:
        return None

    return float(
        np.mean(values)
    )


def summarize_rows(
    rows,
):

    detected = [
        r
        for r in rows
        if r[
            "baby_main"
        ] == 1
    ]

    return {
        "sampled_frames":
            len(rows),

        "baby_main_frames":
            len(detected),

        "baby_main_rate":
            (
                len(detected)
                / len(rows)
                if rows
                else 0.0
            ),

        "mean_baby_conf":
            mean_or_none([
                r[
                    "baby_conf"
                ]
                for r in detected
            ]),

        "mean_pose_conf":
            mean_or_none([
                r[
                    "pose_mean"
                ]
                for r in detected
            ]),

        "mean_body_core_conf":
            mean_or_none([
                r[
                    "body_core_mean"
                ]
                for r in detected
            ]),

        "mean_low_keypoints_lt_030":
            mean_or_none([
                r[
                    "low_keypoints_lt_030"
                ]
                for r in detected
            ]),

        "max_low_keypoints_lt_030":
            (
                int(
                    max(
                        r[
                            "low_keypoints_lt_030"
                        ]
                        for r in detected
                    )
                )
                if detected
                else None
            ),
    }


def main():

    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # Reuse EXACT old diagnostic implementation
    # -----------------------------------------------------

    old = load_module(
        "old_real_baby_pose",
        OLD_SCRIPT,
    )

    worker = load_module(
        "frozen_worker",
        WORKER_PATH,
    )

    print("=" * 100)
    print("STEP232B - FRESH REAL-INFANT RTMPOSE DIAGNOSTIC")
    print("=" * 100)

    print()
    print(
        "Using old diagnostic:",
        OLD_SCRIPT,
    )

    worker.verify_artifacts()

    runtime = worker.load_runtime()

    all_summary = {}

    # -----------------------------------------------------
    # Process each fresh video
    # -----------------------------------------------------

    for video_name in VIDEOS:

        video_path = (
            VIDEO_DIR
            / video_name
        )

        if not video_path.exists():

            raise RuntimeError(
                f"Missing fresh video: "
                f"{video_path}"
            )

        print()
        print("=" * 100)
        print(video_name)
        print("=" * 100)

        out_dir = (
            RESULT_ROOT
            / video_path.stem
        )

        out_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        cap = cv2.VideoCapture(
            str(video_path)
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Cannot open "
                f"{video_path}"
            )

        fps = float(
            cap.get(
                cv2.CAP_PROP_FPS
            )
        )

        if fps <= 0:
            fps = 25.0

        total_frames = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        duration_s = (
            total_frames / fps
            if fps > 0
            else 0.0
        )

        rows = []

        writer = None

        frame_id = 0

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            frame_id += 1

            if (
                frame_id - 1
            ) % STRIDE != 0:
                continue

            # Approximate time of original source frame.
            time_s = (
                (frame_id - 1)
                / fps
            )

            phase = get_phase(
                video_name,
                time_s,
            )

            (
                baby_main,
                baby_conf,
                baby_bbox,
            ) = worker.detect_baby(
                frame,
                runtime,
            )

            if not baby_main:

                rows.append({
                    "source_frame":
                        frame_id,

                    "time_s":
                        float(
                            time_s
                        ),

                    "phase":
                        phase,

                    "baby_main":
                        0,

                    "baby_conf":
                        float(
                            baby_conf
                        ),

                    "pose_mean":
                        "",

                    "body_core_mean":
                        "",

                    "low_keypoints_lt_030":
                        "",
                })

                print(
                    f"frame={frame_id:05d} "
                    f"t={time_s:6.2f}s "
                    f"phase={phase:10s} "
                    f"baby=0"
                )

                continue

            # EXACT same ROI policy as previous
            # real-infant RTMPose diagnostic.
            roi, _ = (
                worker.expanded_rect_crop(
                    frame,
                    baby_bbox,
                )
            )

            keypoints, scores = (
                old.pose_inference(
                    roi,
                    runtime,
                )
            )

            pose_mean = float(
                scores.mean()
            )

            body_mean = float(
                scores[
                    old.BODY_CORE
                ].mean()
            )

            low03 = int(
                np.sum(
                    scores < 0.30
                )
            )

            overlay = old.draw_pose(
                roi,
                keypoints,
                scores,
            )

            cv2.putText(
                overlay,
                (
                    f"t={time_s:.2f}s "
                    f"{phase}"
                ),
                (
                    10,
                    25,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (
                    255,
                    255,
                    255,
                ),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                overlay,
                (
                    f"pose={pose_mean:.3f} "
                    f"body={body_mean:.3f} "
                    f"low03={low03}"
                ),
                (
                    10,
                    50,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (
                    255,
                    255,
                    255,
                ),
                2,
                cv2.LINE_AA,
            )

            video_frame = (
                old.letterbox_for_video(
                    overlay,
                    out_w=640,
                    out_h=640,
                )
            )

            if writer is None:

                fourcc = (
                    cv2.VideoWriter_fourcc(
                        *"mp4v"
                    )
                )

                writer = cv2.VideoWriter(
                    str(
                        out_dir
                        / "keypoint_overlay.mp4"
                    ),
                    fourcc,
                    max(
                        1.0,
                        fps / STRIDE,
                    ),
                    (
                        640,
                        640,
                    ),
                )

                if not writer.isOpened():

                    raise RuntimeError(
                        "Cannot open "
                        "VideoWriter"
                    )

            writer.write(
                video_frame
            )

            row = {
                "source_frame":
                    frame_id,

                "time_s":
                    float(
                        time_s
                    ),

                "phase":
                    phase,

                "baby_main":
                    1,

                "baby_conf":
                    float(
                        baby_conf
                    ),

                "pose_mean":
                    pose_mean,

                "body_core_mean":
                    body_mean,

                "low_keypoints_lt_030":
                    low03,
            }

            # Save each keypoint score + coordinates.
            roi_h, roi_w = (
                roi.shape[:2]
            )

            for i, name in enumerate(
                old.KP_NAMES
            ):

                row[
                    f"{name}_score"
                ] = float(
                    scores[i]
                )

                row[
                    f"{name}_x"
                ] = float(
                    keypoints[
                        i,
                        0
                    ]
                )

                row[
                    f"{name}_y"
                ] = float(
                    keypoints[
                        i,
                        1
                    ]
                )

                row[
                    f"{name}_x_norm"
                ] = float(
                    keypoints[
                        i,
                        0
                    ]
                    / max(
                        1,
                        roi_w
                    )
                )

                row[
                    f"{name}_y_norm"
                ] = float(
                    keypoints[
                        i,
                        1
                    ]
                    / max(
                        1,
                        roi_h
                    )
                )

            rows.append(
                row
            )

            print(
                f"frame={frame_id:05d} "
                f"t={time_s:6.2f}s "
                f"phase={phase:10s} "
                f"baby={baby_conf:.3f} "
                f"pose={pose_mean:.3f} "
                f"body={body_mean:.3f} "
                f"low03={low03}"
            )

        cap.release()

        if writer is not None:
            writer.release()

        if not rows:

            raise RuntimeError(
                f"No sampled frames: "
                f"{video_name}"
            )

        # -------------------------------------------------
        # CSV
        # -------------------------------------------------

        csv_path = (
            out_dir
            / "keypoint_timeline.csv"
        )

        fieldnames = [
            "source_frame",
            "time_s",
            "phase",
            "baby_main",
            "baby_conf",
            "pose_mean",
            "body_core_mean",
            "low_keypoints_lt_030",
        ]

        for name in old.KP_NAMES:

            fieldnames.extend([
                f"{name}_score",
                f"{name}_x",
                f"{name}_y",
                f"{name}_x_norm",
                f"{name}_y_norm",
            ])

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer_csv = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )

            writer_csv.writeheader()

            for row in rows:

                writer_csv.writerow(
                    row
                )

        # -------------------------------------------------
        # Summary by video
        # -------------------------------------------------

        overall = summarize_rows(
            rows
        )

        phases = {}

        phase_names = sorted(
            set(
                r[
                    "phase"
                ]
                for r in rows
            )
        )

        for phase in phase_names:

            phase_rows = [
                r
                for r in rows
                if r[
                    "phase"
                ] == phase
            ]

            phases[
                phase
            ] = summarize_rows(
                phase_rows
            )

        video_summary = {
            "video":
                video_name,

            "sha256":
                sha256(
                    video_path
                ),

            "fps":
                fps,

            "total_frames":
                total_frames,

            "duration_s":
                duration_s,

            "stride":
                STRIDE,

            "overall":
                overall,

            "phases":
                phases,

            "overlay_video":
                str(
                    out_dir
                    / "keypoint_overlay.mp4"
                ),

            "timeline_csv":
                str(
                    csv_path
                ),
        }

        summary_path = (
            out_dir
            / "summary.json"
        )

        summary_path.write_text(
            json.dumps(
                video_summary,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        all_summary[
            video_name
        ] = video_summary

        print()
        print(
            "OVERALL:"
        )

        print(
            json.dumps(
                overall,
                indent=2,
                ensure_ascii=False,
            )
        )

        if (
            VIDEOS[
                video_name
            ][
                "type"
            ]
            == "TRANSITION"
        ):

            print()
            print(
                "TRANSITION PHASES:"
            )

            print(
                json.dumps(
                    phases,
                    indent=2,
                    ensure_ascii=False,
                )
            )

    # -----------------------------------------------------
    # Global summary
    # -----------------------------------------------------

    final = {
        "step":
            "STEP232B",

        "scope":
            (
                "FRESH_REAL_INFANT_"
                "RTMPOSE_DIAGNOSTIC"
            ),

        "important_policy": {
            "fresh_set_used_for_training":
                False,

            "threshold_tuning":
                False,

            "rotation":
                "NONE_RAW_VIDEO",

            "baby_detector":
                "FROZEN_BABY_V4",

            "roi":
                "EXPANDED_RECT_CROP",

            "pose":
                "FROZEN_RTMPOSE_BODY17",

            "keypoint_low_threshold":
                0.30,

            "transition_ground_truth": {
                "safe_end_s":
                    11.5,

                "prone_start_s":
                    13.0,

                "middle":
                    "TRANSITION_EXCLUDED_FROM_HARD_CLASSIFICATION",
            },
        },

        "videos":
            all_summary,
    }

    final_path = (
        RESULT_ROOT
        / "step232b_summary.json"
    )

    final_path.write_text(
        json.dumps(
            final,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 100)
    print("STEP232B FINAL SUMMARY")
    print("=" * 100)

    for name, s in (
        all_summary.items()
    ):

        o = s[
            "overall"
        ]

        print(
            f"{name:26s}"
            f" | Baby="
            f"{o['baby_main_frames']:3d}/"
            f"{o['sampled_frames']:3d}"
            f" ({o['baby_main_rate']:.3f})"
            f" | Pose={o['mean_pose_conf']:.4f}"
            f" | Body={o['mean_body_core_conf']:.4f}"
            f" | Low03={o['mean_low_keypoints_lt_030']:.3f}"
        )

    print()
    print(
        "SUMMARY:",
        final_path
    )


if __name__ == "__main__":
    main()
