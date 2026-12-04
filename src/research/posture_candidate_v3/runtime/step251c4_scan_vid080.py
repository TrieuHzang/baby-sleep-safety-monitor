#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import math

import cv2
import numpy as np


V3 = Path("/home/pi4/posture_candidate_v3")
TEST4 = V3 / "fresh_test4"

VIDEO = (
    TEST4
    / "raw"
    / "infact_rest_080.mp4"
)

OUT = (
    TEST4
    / "evidence"
    / "step251c4_vid080_alignment"
)

CONTACT = (
    OUT
    / "coarse_contacts"
)

LOCK = (
    TEST4
    / "locks"
    / "TEST4_REPLACEMENT_080_RAW_LOCK.json"
)

EXPECTED_SHA = (
    "01aab32b62671d3d2765c299cb79e5a5"
    "c2a2bc3ea0c965ca760d2bc4e9402c04"
)

STEP_SEC = 2.0
TILES_PER_PAGE = 30
COLS = 5
TILE_W = 300
HEADER_H = 38

OUT.mkdir(parents=True, exist_ok=True)
CONTACT.mkdir(parents=True, exist_ok=True)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def main():

    print("=" * 110)
    print(
        "STEP251C-4 - VID080 RAW LOCK + "
        "SEQUENTIAL COARSE ALIGNMENT SCAN"
    )
    print("=" * 110)

    print("Candidate inference: FALSE")
    print("Baby inference: FALSE")
    print("Pose inference: FALSE")
    print()

    if not VIDEO.exists():
        raise FileNotFoundError(VIDEO)

    actual_sha = sha256(VIDEO)

    if actual_sha != EXPECTED_SHA:
        raise RuntimeError(
            "\nVID080 SHA MISMATCH\n"
            f"Expected: {EXPECTED_SHA}\n"
            f"Actual  : {actual_sha}"
        )

    cap = cv2.VideoCapture(
        str(VIDEO)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open {VIDEO}"
        )

    fps = float(
        cap.get(
            cv2.CAP_PROP_FPS
        )
    )

    frame_count = int(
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
        frame_count / fps
        if fps > 0
        else 0.0
    )

    print(
        f"Video: {width}x{height}"
    )

    print(
        f"FPS: {fps:.6f}"
    )

    print(
        f"Frames: {frame_count}"
    )

    print(
        f"Duration from frames: {duration:.3f}s"
    )

    print(
        f"SHA256: {actual_sha}"
    )

    # ------------------------------------------------------------
    # Sequential decode.
    # No repeated random seeking.
    # ------------------------------------------------------------

    target_t = 0.0
    samples = []

    decoded = 0

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        decoded += 1

        frame_index = int(
            cap.get(
                cv2.CAP_PROP_POS_FRAMES
            )
        ) - 1

        current_t = (
            frame_index / fps
        )

        if current_t + 1e-9 < target_t:
            continue

        samples.append(
            (
                target_t,
                current_t,
                frame.copy()
            )
        )

        target_t += STEP_SEC

        if decoded % 3000 == 0:
            print(
                f"decoded={decoded}/{frame_count} "
                f"t={current_t:.1f}s "
                f"samples={len(samples)}"
            )

    cap.release()

    print()
    print(
        "Sequential decode complete."
    )

    print(
        "Samples:",
        len(samples)
    )

    # ------------------------------------------------------------
    # Contact sheets.
    # ------------------------------------------------------------

    pages = []

    total_pages = math.ceil(
        len(samples)
        /
        TILES_PER_PAGE
    )

    for page_i in range(
        total_pages
    ):

        part = samples[
            page_i * TILES_PER_PAGE:
            (page_i + 1) * TILES_PER_PAGE
        ]

        tiles = []

        for requested_t, decoded_t, frame in part:

            h, w = frame.shape[:2]

            tile_h = max(
                1,
                int(
                    h * TILE_W / w
                )
            )

            image = cv2.resize(
                frame,
                (
                    TILE_W,
                    tile_h
                )
            )

            header = np.zeros(
                (
                    HEADER_H,
                    TILE_W,
                    3
                ),
                dtype=np.uint8
            )

            cv2.putText(
                header,
                (
                    f"080 "
                    f"req={requested_t:.1f}s "
                    f"dec={decoded_t:.1f}s"
                ),
                (
                    5,
                    25
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (
                    255,
                    255,
                    255
                ),
                1,
                cv2.LINE_AA
            )

            tiles.append(
                np.vstack(
                    [
                        header,
                        image
                    ]
                )
            )

        max_h = max(
            tile.shape[0]
            for tile in tiles
        )

        rows = math.ceil(
            len(tiles)
            /
            COLS
        )

        sheet = np.full(
            (
                rows * max_h,
                COLS * TILE_W,
                3
            ),
            255,
            dtype=np.uint8
        )

        for i, tile in enumerate(
            tiles
        ):

            r = i // COLS
            c = i % COLS

            y = r * max_h
            x = c * TILE_W

            sheet[
                y:y + tile.shape[0],
                x:x + tile.shape[1]
            ] = tile

        start_t = part[0][0]
        end_t = part[-1][0]

        output = (
            CONTACT
            /
            (
                f"vid080_"
                f"{start_t:06.1f}_"
                f"{end_t:06.1f}.jpg"
            )
        )

        cv2.imwrite(
            str(output),
            sheet,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                92
            ]
        )

        pages.append(
            str(output)
        )

        print(
            f"page {page_i + 1:02d}: "
            f"{start_t:.1f}..{end_t:.1f}s"
        )

    # ------------------------------------------------------------
    # Raw replacement lock.
    # ------------------------------------------------------------

    lock = {
        "step":
            "STEP251C_4",

        "status":
            "VID080_RAW_LOCKED_PENDING_ALIGNMENT",

        "test":
            "FRESH_TEST4",

        "video_index":
            80,

        "ground_truth":
            "PRONE",

        "source_id":
            "fKNgKuk-rYY",

        "raw_path":
            str(VIDEO),

        "raw_sha256":
            actual_sha,

        "width":
            width,

        "height":
            height,

        "fps":
            fps,

        "frame_count":
            frame_count,

        "duration_sec":
            duration,

        "official_annotation": {
            "annotation_fps":
                25.0,

            "posture1": {
                "class":
                    "PRONE",

                "start_frame":
                    0,

                "end_frame":
                    139,

                "start_sec_relative":
                    0.0,

                "end_sec_relative":
                    5.56
            },

            "transition": {
                "start_frame":
                    140,

                "end_frame":
                    161,

                "start_sec_relative":
                    5.60,

                "end_sec_relative":
                    6.44
            },

            "posture3": {
                "class":
                    "SITTING",

                "start_frame":
                    162,

                "end_frame":
                    222,

                "start_sec_relative":
                    6.48,

                "end_sec_relative":
                    8.88
            },

            "setting":
                "outside"
        },

        "coarse_sampling_sec":
            STEP_SEC,

        "coarse_contact_pages":
            pages,

        "source_offset_sec":
            None,

        "alignment_status":
            "PENDING_VISUAL_ALIGNMENT",

        "candidate_inference_performed":
            False,

        "baby_detector_inference_performed":
            False,

        "pose_inference_performed":
            False,

        "next_action":
            "VISUAL_IDENTIFY_PRONE_TO_SITTING_SOURCE_RANGE"
    }

    LOCK.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    lock_sha = sha256(
        LOCK
    )

    (
        TEST4
        / "locks"
        / "TEST4_REPLACEMENT_080_RAW_LOCK_SHA256.txt"
    ).write_text(
        (
            f"{lock_sha}  "
            f"{LOCK}\n"
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 110)
    print(
        "STEP251C-4 RESULT"
    )
    print("=" * 110)

    print(
        "STATUS:",
        lock["status"]
    )

    print(
        "CONTACT PAGES:",
        len(pages)
    )

    print(
        "RAW LOCK:",
        LOCK
    )

    print(
        "RAW LOCK SHA256:",
        lock_sha
    )

    print(
        "Candidate inference performed: FALSE"
    )


if __name__ == "__main__":
    main()
