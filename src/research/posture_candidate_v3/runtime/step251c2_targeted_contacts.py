#!/usr/bin/env python3

from pathlib import Path
import json
import math

import cv2
import numpy as np


V3 = Path("/home/pi4/posture_candidate_v3")
TEST4 = V3 / "fresh_test4"

RAW = TEST4 / "raw"

OUT = (
    TEST4
    / "evidence"
    / "step251c_alignment"
    / "targeted_contacts"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

# Only short, visually motivated ranges.
RANGES = [
    # Strong candidate: likely source offset 0.
    (29, 0.0, 11.5, "candidate_offset_000"),

    # vid034: two likely continuous scenes from coarse audit.
    (34, 112.0, 132.0, "candidate_A"),
    (34, 132.0, 150.0, "candidate_B"),

    # Strong candidate: likely source offset 0.
    (120, 0.0, 15.0, "candidate_offset_000"),

    # Only outside scene visible in coarse contacts.
    (141, 0.0, 18.0, "outside_scene"),
]

STEP_SEC = 0.25
COLS = 5
TILES_PER_PAGE = 30
TILE_W = 300
HEADER_H = 38


def resolve_video(video_id):

    matches = []

    for ext in [
        ".mp4",
        ".mkv",
        ".webm",
        ".mov",
    ]:

        p = RAW / f"infact_rest_{video_id:03d}{ext}"

        if p.exists():
            matches.append(p)

    if len(matches) != 1:

        raise RuntimeError(
            f"video {video_id}: files={matches}"
        )

    return matches[0]


def collect_frames(
    path,
    start_sec,
    end_sec,
):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open {path}"
        )

    fps = float(
        cap.get(
            cv2.CAP_PROP_FPS
        )
    )

    if fps <= 0:

        raise RuntimeError(
            f"Invalid FPS: {path}"
        )

    # Seek ONCE near the beginning, then decode sequentially.
    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        start_sec * 1000.0
    )

    wanted = np.arange(
        start_sec,
        end_sec + 1e-9,
        STEP_SEC,
        dtype=np.float64
    )

    output = []

    target_i = 0

    while (
        target_i < len(wanted)
    ):

        ok, frame = cap.read()

        if not ok:
            break

        pos_ms = cap.get(
            cv2.CAP_PROP_POS_MSEC
        )

        current_t = (
            pos_ms / 1000.0
        )

        # Some OpenCV backends report poor timestamps.
        if current_t <= 0:

            frame_pos = (
                cap.get(
                    cv2.CAP_PROP_POS_FRAMES
                )
                -
                1
            )

            current_t = (
                frame_pos / fps
            )

        if (
            current_t
            <
            wanted[target_i]
        ):
            continue

        output.append(
            (
                float(
                    wanted[target_i]
                ),
                float(
                    current_t
                ),
                frame.copy(),
            )
        )

        target_i += 1

        if current_t > end_sec + 1.0:
            break

    cap.release()

    return output


def make_pages(
    video_id,
    tag,
    samples,
):

    outputs = []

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

            text = (
                f"{video_id:03d} "
                f"req={requested_t:.2f}s "
                f"dec={decoded_t:.2f}s"
            )

            cv2.putText(
                header,
                text,
                (
                    5,
                    25
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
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

        out = (
            OUT
            /
            (
                f"vid_{video_id:03d}_"
                f"{tag}_"
                f"page_{page_i + 1:02d}.jpg"
            )
        )

        cv2.imwrite(
            str(out),
            sheet,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                92
            ]
        )

        outputs.append(
            str(out)
        )

    return outputs


def main():

    print("=" * 110)
    print(
        "STEP251C-2 - TARGETED FINE VISUAL ALIGNMENT"
    )
    print("=" * 110)

    print("Candidate inference: FALSE")
    print("Baby inference: FALSE")
    print("Pose inference: FALSE")
    print()

    manifest = []

    for (
        video_id,
        start,
        end,
        tag
    ) in RANGES:

        path = resolve_video(
            video_id
        )

        print(
            f"vid={video_id:03d} "
            f"{start:.2f}..{end:.2f}s "
            f"{tag}"
        )

        samples = collect_frames(
            path,
            start,
            end
        )

        pages = make_pages(
            video_id,
            tag,
            samples
        )

        print(
            f"  samples={len(samples)} "
            f"pages={len(pages)}"
        )

        manifest.append({
            "video_id":
                video_id,

            "start_sec":
                start,

            "end_sec":
                end,

            "tag":
                tag,

            "step_sec":
                STEP_SEC,

            "samples":
                len(samples),

            "pages":
                pages,
        })

    result = {
        "step":
            "STEP251C_2",

        "status":
            "TARGETED_CONTACTS_READY",

        "ranges":
            manifest,

        "candidate_inference_performed":
            False,

        "baby_detector_inference_performed":
            False,

        "pose_inference_performed":
            False,

        "provisional_alignment": {
            "29":
                0.0,

            "120":
                0.0,

            "34":
                None,

            "141":
                None,
        },

        "next_action":
            "MANUAL_TARGETED_ALIGNMENT_REVIEW",
    }

    result_path = (
        OUT
        /
        "STEP251C2_RESULT.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 110)
    print("STEP251C-2 RESULT")
    print("=" * 110)

    print(
        "STATUS:",
        result["status"]
    )

    print(
        "RESULT:",
        result_path
    )

    print(
        "Candidate inference performed: FALSE"
    )


if __name__ == "__main__":
    main()
