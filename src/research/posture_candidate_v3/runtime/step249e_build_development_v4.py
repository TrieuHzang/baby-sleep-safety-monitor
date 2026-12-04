#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np


# =============================================================================
# PATHS
# =============================================================================

V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

RAW_DIR = (
    V3
    / "raw"
)

MANIFEST = (
    V3
    / "evidence"
    / "step249d_curated_manifest"
    / "DEVELOPMENT_V4_CURATED_SEGMENTS.json"
)

DATA_PARENT = (
    V3
    / "data"
    / "development_v4"
)

FINAL_DATASET = (
    DATA_PARENT
    / "dataset_v1"
)

TMP_DATASET = (
    DATA_PARENT
    / "dataset_v1_building"
)

EVIDENCE = (
    V3
    / "evidence"
    / "step249e_build_dataset"
)

CONTACT_DIR = (
    EVIDENCE
    / "contact_sheets"
)

EVIDENCE.mkdir(
    parents=True,
    exist_ok=True
)

CONTACT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# LOCKED INPUT
# =============================================================================

EXPECTED_MANIFEST_SHA256 = (
    "3b44c7dd8e2a3d8067cdc0ebb524d1d7"
    "e985da2322f64f53955f6df431fea2a4"
)

SAMPLE_HZ = 4.0

SAMPLE_PERIOD_SEC = (
    1.0
    /
    SAMPLE_HZ
)

SEQUENCE_LENGTH = 5

SEQUENCE_SPAN_SEC = (
    SEQUENCE_LENGTH - 1
) / SAMPLE_HZ


# =============================================================================
# UTILITIES
# =============================================================================

def sha256(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            h.update(
                chunk
            )

    return h.hexdigest()


def require(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            path
        )


def load_json(path: Path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def save_csv(
    path: Path,
    rows: list[dict]
):

    if not rows:
        raise RuntimeError(
            f"No rows for {path}"
        )

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def get_video_metadata(
    path: Path
):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {path}"
        )

    fps = float(
        cap.get(
            cv2.CAP_PROP_FPS
        )
    )

    frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    duration = (
        frames / fps
        if fps > 0
        else 0.0
    )

    cap.release()

    return {
        "fps":
            fps,

        "frame_count":
            frames,

        "width":
            width,

        "height":
            height,

        "duration_sec":
            duration,
    }


def decode_frame(
    cap,
    timestamp_sec: float
):

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        timestamp_sec * 1000.0
    )

    ok, frame = cap.read()

    if not ok:
        return (
            None,
            None,
            None
        )

    decoded_index = int(
        max(
            0,
            round(
                cap.get(
                    cv2.CAP_PROP_POS_FRAMES
                )
                -
                1
            )
        )
    )

    fps = float(
        cap.get(
            cv2.CAP_PROP_FPS
        )
    )

    decoded_time = (
        decoded_index / fps
        if fps > 0
        else None
    )

    return (
        frame,
        decoded_index,
        decoded_time
    )


# =============================================================================
# CONTACT SHEETS
# =============================================================================

def make_contact_sheet(
    frame_paths: list[Path],
    title: str,
    output: Path
):

    if not frame_paths:
        return

    tile_w = 220
    header_h = 42
    cols = 6

    tiles = []

    for i, path in enumerate(
        frame_paths
    ):

        image = cv2.imread(
            str(path)
        )

        if image is None:
            continue

        h, w = image.shape[:2]

        tile_h = max(
            1,
            int(
                h
                *
                tile_w
                /
                w
            )
        )

        image = cv2.resize(
            image,
            (
                tile_w,
                tile_h
            )
        )

        header = np.zeros(
            (
                header_h,
                tile_w,
                3
            ),
            dtype=np.uint8
        )

        cv2.putText(
            header,
            f"{title} #{i:02d}",
            (
                5,
                27
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (
                255,
                255,
                255
            ),
            1,
            cv2.LINE_AA
        )

        tile = np.vstack(
            [
                header,
                image
            ]
        )

        tiles.append(
            tile
        )

    if not tiles:
        return

    max_h = max(
        tile.shape[0]
        for tile in tiles
    )

    rows = math.ceil(
        len(tiles)
        /
        cols
    )

    sheet = np.full(
        (
            rows * max_h,
            cols * tile_w,
            3
        ),
        255,
        dtype=np.uint8
    )

    for i, tile in enumerate(
        tiles
    ):

        r = i // cols
        c = i % cols

        y = r * max_h
        x = c * tile_w

        sheet[
            y:
            y + tile.shape[0],
            x:
            x + tile.shape[1]
        ] = tile

    cv2.imwrite(
        str(output),
        sheet,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            92
        ]
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 110)

    print(
        "STEP249E - BUILD CURATED DEVELOPMENT V4 DATASET"
    )

    print("=" * 110)

    print(
        "Candidate inference used: FALSE"
    )

    print(
        "Baby detector used: FALSE"
    )

    print(
        "RTMPose used: FALSE"
    )

    print(
        "BODY8 classifier used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print()

    require(
        MANIFEST
    )

    manifest_hash = sha256(
        MANIFEST
    )

    print(
        "Manifest SHA256:",
        manifest_hash
    )

    if (
        manifest_hash
        !=
        EXPECTED_MANIFEST_SHA256
    ):

        raise RuntimeError(
            "\nCURATED MANIFEST SHA256 MISMATCH\n"
            f"Expected: {EXPECTED_MANIFEST_SHA256}\n"
            f"Actual  : {manifest_hash}\n"
            "STOPPING BEFORE DATASET BUILD."
        )

    manifest = load_json(
        MANIFEST
    )

    if (
        manifest.get(
            "status"
        )
        !=
        "CURATED_AFTER_VISUAL_AUDIT"
    ):

        raise RuntimeError(
            "Unexpected curated manifest status."
        )

    if (
        manifest.get(
            "candidate_inference_used"
        )
        is not False
    ):

        raise RuntimeError(
            "Manifest independence policy mismatch."
        )

    if (
        manifest.get(
            "fresh_test3_rerun"
        )
        is not False
    ):

        raise RuntimeError(
            "Fresh TEST3 policy mismatch."
        )

    if (
        manifest.get(
            "infact_test_used"
        )
        is not False
    ):

        raise RuntimeError(
            "InfAct TEST contamination detected."
        )

    if (
        manifest.get(
            "infact_rest_used"
        )
        is not False
    ):

        raise RuntimeError(
            "InfAct REST contamination detected."
        )

    # -----------------------------------------------------------------
    # Safe temporary build directory
    # -----------------------------------------------------------------

    if FINAL_DATASET.exists():

        raise RuntimeError(
            "\nFINAL DATASET ALREADY EXISTS:\n"
            f"{FINAL_DATASET}\n"
            "Do not overwrite an existing completed dataset."
        )

    if TMP_DATASET.exists():

        print(
            "Removing previous incomplete temporary build:"
        )

        print(
            TMP_DATASET
        )

        shutil.rmtree(
            TMP_DATASET
        )

    TMP_DATASET.mkdir(
        parents=True,
        exist_ok=False
    )

    frames_root = (
        TMP_DATASET
        / "frames"
    )

    frames_root.mkdir(
        parents=True,
        exist_ok=True
    )

    # Keep exact input manifest inside dataset.
    shutil.copy2(
        MANIFEST,
        TMP_DATASET
        / "SOURCE_CURATED_MANIFEST.json"
    )

    frame_rows = []
    sequence_rows = []
    raw_video_hashes = {}
    per_segment_summary = []

    total_by_label = {
        "SAFE":
            0,

        "PRONE":
            0,
    }

    sequences_by_label = {
        "SAFE":
            0,

        "PRONE":
            0,
    }

    # -----------------------------------------------------------------
    # Iterate locked video intervals
    # -----------------------------------------------------------------

    for video_id_text, video_cfg in (
        manifest[
            "videos"
        ].items()
    ):

        video_id = int(
            video_id_text
        )

        raw_path = (
            RAW_DIR
            / f"infact_train_{video_id:03d}.mp4"
        )

        require(
            raw_path
        )

        raw_hash = sha256(
            raw_path
        )

        raw_video_hashes[
            f"{video_id:03d}"
        ] = {
            "path":
                str(
                    raw_path
                ),

            "sha256":
                raw_hash,
        }

        metadata = get_video_metadata(
            raw_path
        )

        print()
        print(
            "-" * 110
        )

        print(
            f"Video {video_id:03d}"
        )

        print(
            "status:",
            video_cfg[
                "status"
            ]
        )

        print(
            "direction:",
            video_cfg[
                "direction"
            ]
        )

        print(
            "raw SHA256:",
            raw_hash
        )

        print(
            "metadata:",
            metadata
        )

        cap = cv2.VideoCapture(
            str(
                raw_path
            )
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Cannot open {raw_path}"
            )

        for label in (
            "SAFE",
            "PRONE"
        ):

            key = (
                "safe_raw_sec"
                if label == "SAFE"
                else
                "prone_raw_sec"
            )

            if key not in video_cfg:
                continue

            start_sec = float(
                video_cfg[
                    key
                ][0]
            )

            end_sec = float(
                video_cfg[
                    key
                ][1]
            )

            if (
                start_sec < 0
                or
                end_sec <= start_sec
            ):

                raise RuntimeError(
                    f"Invalid interval "
                    f"{video_id:03d} "
                    f"{label}: "
                    f"{start_sec}..{end_sec}"
                )

            if (
                end_sec
                >
                metadata[
                    "duration_sec"
                ]
                +
                0.10
            ):

                raise RuntimeError(
                    f"Interval exceeds video duration: "
                    f"{video_id:03d} "
                    f"{label}"
                )

            segment_id = (
                f"infact_train_"
                f"{video_id:03d}_"
                f"{label.lower()}"
            )

            segment_dir = (
                frames_root
                / f"{video_id:03d}"
                / label
            )

            segment_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # ---------------------------------------------------------
            # Deterministic timestamps: start + N * 0.25 s
            # ---------------------------------------------------------

            timestamps = []

            index = 0

            while True:

                timestamp = (
                    start_sec
                    +
                    index
                    *
                    SAMPLE_PERIOD_SEC
                )

                if (
                    timestamp
                    >
                    end_sec
                    +
                    1e-9
                ):
                    break

                timestamps.append(
                    timestamp
                )

                index += 1

            if (
                len(
                    timestamps
                )
                <
                SEQUENCE_LENGTH
            ):

                raise RuntimeError(
                    f"Segment too short for "
                    f"{SEQUENCE_LENGTH}-frame sequence: "
                    f"{segment_id}"
                )

            segment_frame_rows = []
            segment_paths = []

            for sample_index, timestamp in enumerate(
                timestamps
            ):

                (
                    frame,
                    decoded_index,
                    decoded_time
                ) = decode_frame(
                    cap,
                    timestamp
                )

                if frame is None:

                    raise RuntimeError(
                        f"Frame read failed: "
                        f"{segment_id} "
                        f"t={timestamp:.3f}s"
                    )

                filename = (
                    f"{segment_id}_"
                    f"{sample_index:03d}_"
                    f"t{timestamp:08.3f}.png"
                )

                output_path = (
                    segment_dir
                    / filename
                )

                ok = cv2.imwrite(
                    str(
                        output_path
                    ),
                    frame,
                    [
                        cv2.IMWRITE_PNG_COMPRESSION,
                        3
                    ]
                )

                if not ok:

                    raise RuntimeError(
                        f"Cannot write "
                        f"{output_path}"
                    )

                relative_path = (
                    Path(
                        "frames"
                    )
                    / f"{video_id:03d}"
                    / label
                    / filename
                )

                row = {
                    "frame_id":
                        (
                            f"{segment_id}_"
                            f"{sample_index:03d}"
                        ),

                    "video_id":
                        video_id,

                    "segment_id":
                        segment_id,

                    "label":
                        label,

                    "label_id":
                        (
                            1
                            if label == "PRONE"
                            else 0
                        ),

                    "sample_index":
                        sample_index,

                    "requested_time_sec":
                        f"{timestamp:.6f}",

                    "decoded_frame_index":
                        decoded_index,

                    "decoded_time_sec":
                        (
                            ""
                            if decoded_time is None
                            else
                            f"{decoded_time:.6f}"
                        ),

                    "source_video":
                        str(
                            raw_path
                        ),

                    "source_video_sha256":
                        raw_hash,

                    "frame_path":
                        str(
                            relative_path
                        ),

                    "frame_sha256":
                        sha256(
                            output_path
                        ),
                }

                frame_rows.append(
                    row
                )

                segment_frame_rows.append(
                    row
                )

                segment_paths.append(
                    output_path
                )

            # ---------------------------------------------------------
            # 5-frame sliding temporal sequences
            # ---------------------------------------------------------

            sequence_count = (
                len(
                    segment_frame_rows
                )
                -
                SEQUENCE_LENGTH
                +
                1
            )

            for window_index in range(
                sequence_count
            ):

                window = (
                    segment_frame_rows[
                        window_index:
                        window_index
                        +
                        SEQUENCE_LENGTH
                    ]
                )

                sequence_id = (
                    f"{segment_id}_"
                    f"seq_{window_index:03d}"
                )

                sequence_rows.append({
                    "sequence_id":
                        sequence_id,

                    "video_id":
                        video_id,

                    "segment_id":
                        segment_id,

                    "label":
                        label,

                    "label_id":
                        (
                            1
                            if label == "PRONE"
                            else 0
                        ),

                    "window_index":
                        window_index,

                    "start_time_sec":
                        window[0][
                            "requested_time_sec"
                        ],

                    "end_time_sec":
                        window[-1][
                            "requested_time_sec"
                        ],

                    "frame0":
                        window[0][
                            "frame_path"
                        ],

                    "frame1":
                        window[1][
                            "frame_path"
                        ],

                    "frame2":
                        window[2][
                            "frame_path"
                        ],

                    "frame3":
                        window[3][
                            "frame_path"
                        ],

                    "frame4":
                        window[4][
                            "frame_path"
                        ],
                })

            total_by_label[
                label
            ] += len(
                segment_frame_rows
            )

            sequences_by_label[
                label
            ] += sequence_count

            segment_summary = {
                "video_id":
                    video_id,

                "segment_id":
                    segment_id,

                "label":
                    label,

                "interval_start_sec":
                    start_sec,

                "interval_end_sec":
                    end_sec,

                "duration_sec":
                    end_sec
                    -
                    start_sec,

                "sample_hz":
                    SAMPLE_HZ,

                "frame_count":
                    len(
                        segment_frame_rows
                    ),

                "sequence_count":
                    sequence_count,
            }

            per_segment_summary.append(
                segment_summary
            )

            print(
                f"{segment_id:30s} "
                f"{start_sec:7.2f}"
                f"..{end_sec:7.2f}s "
                f"frames={len(segment_frame_rows):3d} "
                f"sequences={sequence_count:3d}"
            )

            # Contact sheet generated from exact dataset frames.
            make_contact_sheet(
                segment_paths,
                (
                    f"{video_id:03d} "
                    f"{label}"
                ),
                CONTACT_DIR
                / (
                    f"{segment_id}_"
                    f"contact.jpg"
                )
            )

        cap.release()

    # =========================================================================
    # SAVE MANIFESTS
    # =========================================================================

    frames_csv = (
        TMP_DATASET
        / "frame_manifest.csv"
    )

    sequences_csv = (
        TMP_DATASET
        / "sequence_manifest.csv"
    )

    save_csv(
        frames_csv,
        frame_rows
    )

    save_csv(
        sequences_csv,
        sequence_rows
    )

    summary = {
        "step":
            "STEP249E",

        "dataset":
            "DEVELOPMENT_V4_CURATED_V1",

        "status":
            "BUILD_COMPLETE",

        "source":
            "InfAct official TRAIN split only",

        "curated_manifest":
            str(
                MANIFEST
            ),

        "curated_manifest_sha256":
            manifest_hash,

        "sampling": {
            "sample_hz":
                SAMPLE_HZ,

            "sample_period_sec":
                SAMPLE_PERIOD_SEC,

            "sequence_length":
                SEQUENCE_LENGTH,

            "sequence_span_sec":
                SEQUENCE_SPAN_SEC,

            "window_stride_samples":
                1,

            "window_stride_sec":
                SAMPLE_PERIOD_SEC,
        },

        "labels": {
            "SAFE":
                0,

            "PRONE":
                1,
        },

        "totals": {
            "frames":
                len(
                    frame_rows
                ),

            "sequences":
                len(
                    sequence_rows
                ),

            "safe_frames":
                total_by_label[
                    "SAFE"
                ],

            "prone_frames":
                total_by_label[
                    "PRONE"
                ],

            "safe_sequences":
                sequences_by_label[
                    "SAFE"
                ],

            "prone_sequences":
                sequences_by_label[
                    "PRONE"
                ],
        },

        "segments":
            per_segment_summary,

        "raw_videos":
            raw_video_hashes,

        "methodology": {
            "candidate_inference_used":
                False,

            "baby_detector_used":
                False,

            "rtmpose_used":
                False,

            "body8_classifier_used":
                False,

            "fresh_test3_rerun":
                False,

            "infact_test_used":
                False,

            "infact_rest_used":
                False,

            "purpose":
                (
                    "Development-only frame and temporal "
                    "sequence construction for Candidate V3 "
                    "localizer/posture development."
                ),
        },
    }

    summary_json = (
        TMP_DATASET
        / "summary.json"
    )

    summary_json.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    readme = (
        TMP_DATASET
        / "README.txt"
    )

    readme.write_text(
        (
            "DEVELOPMENT V4 CURATED DATASET V1\n"
            "=================================\n\n"
            "Source: InfAct official TRAIN split only.\n"
            "Sampling: 4 Hz.\n"
            "Sequence length: 5 frames.\n"
            "Sequence span: 1.0 s.\n"
            "Labels: SAFE=0, PRONE=1.\n\n"
            "This dataset was built from visually curated "
            "stable intervals.\n"
            "No Baby Detector, RTMPose, BODY8 classifier, "
            "or Candidate V3 inference was used during "
            "STEP249E.\n"
            "Fresh TEST3 was not rerun.\n"
            "InfAct TEST and REST were not consumed.\n"
        ),
        encoding="utf-8"
    )

    # -----------------------------------------------------------------
    # Dataset file hash list
    # -----------------------------------------------------------------

    file_hash_lines = []

    for path in sorted(
        TMP_DATASET.rglob("*")
    ):

        if not path.is_file():
            continue

        if (
            path.name
            ==
            "DATASET_SHA256.txt"
        ):
            continue

        relative = path.relative_to(
            TMP_DATASET
        )

        file_hash_lines.append(
            f"{sha256(path)}  {relative}"
        )

    dataset_hash_file = (
        TMP_DATASET
        / "DATASET_SHA256.txt"
    )

    dataset_hash_file.write_text(
        "\n".join(
            file_hash_lines
        )
        +
        "\n",
        encoding="utf-8"
    )

    # -----------------------------------------------------------------
    # Finalize atomically
    # -----------------------------------------------------------------

    TMP_DATASET.rename(
        FINAL_DATASET
    )

    # -----------------------------------------------------------------
    # Copy compact metadata to evidence directory
    # -----------------------------------------------------------------

    shutil.copy2(
        FINAL_DATASET
        / "summary.json",
        EVIDENCE
        / "summary.json"
    )

    shutil.copy2(
        FINAL_DATASET
        / "frame_manifest.csv",
        EVIDENCE
        / "frame_manifest.csv"
    )

    shutil.copy2(
        FINAL_DATASET
        / "sequence_manifest.csv",
        EVIDENCE
        / "sequence_manifest.csv"
    )

    # -----------------------------------------------------------------
    # ZIP whole dataset for Windows transfer
    # -----------------------------------------------------------------

    zip_base = (
        EVIDENCE
        / "development_v4_dataset_v1"
    )

    zip_path_text = shutil.make_archive(
        str(
            zip_base
        ),
        "zip",
        root_dir=str(
            FINAL_DATASET.parent
        ),
        base_dir=FINAL_DATASET.name
    )

    zip_path = Path(
        zip_path_text
    )

    # -----------------------------------------------------------------
    # Build final lock
    # -----------------------------------------------------------------

    lock = {
        "step":
            "STEP249E",

        "status":
            "DEVELOPMENT_V4_DATASET_BUILT",

        "dataset":
            str(
                FINAL_DATASET
            ),

        "curated_manifest_sha256":
            manifest_hash,

        "frame_manifest_sha256":
            sha256(
                FINAL_DATASET
                / "frame_manifest.csv"
            ),

        "sequence_manifest_sha256":
            sha256(
                FINAL_DATASET
                / "sequence_manifest.csv"
            ),

        "summary_sha256":
            sha256(
                FINAL_DATASET
                / "summary.json"
            ),

        "dataset_hash_list_sha256":
            sha256(
                FINAL_DATASET
                / "DATASET_SHA256.txt"
            ),

        "zip":
            str(
                zip_path
            ),

        "zip_sha256":
            sha256(
                zip_path
            ),

        "candidate_inference_used":
            False,

        "fresh_test3_rerun":
            False,

        "infact_test_used":
            False,

        "infact_rest_used":
            False,

        "next_action":
            "LOCALIZER_A_B_C_DEVELOPMENT_BENCHMARK",
    }

    lock_path = (
        EVIDENCE
        / "STEP249E_DATASET_LOCK.json"
    )

    lock_path.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # =========================================================================
    # TERMINAL SUMMARY
    # =========================================================================

    print()
    print("=" * 110)

    print(
        "STEP249E RESULT"
    )

    print("=" * 110)

    print(
        "STATUS:",
        lock[
            "status"
        ]
    )

    print(
        "TOTAL FRAMES:",
        len(
            frame_rows
        )
    )

    print(
        "SAFE FRAMES:",
        total_by_label[
            "SAFE"
        ]
    )

    print(
        "PRONE FRAMES:",
        total_by_label[
            "PRONE"
        ]
    )

    print(
        "TOTAL SEQUENCES:",
        len(
            sequence_rows
        )
    )

    print(
        "SAFE SEQUENCES:",
        sequences_by_label[
            "SAFE"
        ]
    )

    print(
        "PRONE SEQUENCES:",
        sequences_by_label[
            "PRONE"
        ]
    )

    print()

    print(
        "DATASET:",
        FINAL_DATASET
    )

    print(
        "ZIP:",
        zip_path
    )

    print(
        "ZIP SHA256:",
        lock[
            "zip_sha256"
        ]
    )

    print(
        "LOCK:",
        lock_path
    )

    print()

    print(
        "Candidate inference used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print()

    print(
        "NEXT ACTION:",
        lock[
            "next_action"
        ]
    )


if __name__ == "__main__":
    main()
