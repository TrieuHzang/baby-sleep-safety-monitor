#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib
import json
import math

import cv2
import numpy as np


V3 = Path("/home/pi4/posture_candidate_v3")

INFACT = Path(
    "/home/pi4/posture_candidate_v2/fresh_test3/"
    "source/InfAct/InfAct"
)

TEST4 = V3 / "fresh_test4"

ANNO = INFACT / "InfAct_anno.csv"

RAW_LOCK = (
    TEST4
    / "locks"
    / "TEST4_RAW_DOWNLOAD_LOCK.json"
)

OUT = (
    TEST4
    / "evidence"
    / "step251c_alignment"
)

CONTACT_DIR = (
    OUT
    / "fine_contacts"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

CONTACT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


EXPECTED_RAW_LOCK_SHA = (
    "31624fcdf9c167268805d9004514d8b5"
    "5d6190e63f4015ee20fd225145da7e2e"
)

VIDEOS = [
    29,
    34,
    120,
    141,
]

ANNOTATION_FPS = 25.0

STEP_SEC = 0.5

TILES_PER_PAGE = 30

# For short videos inspect everything.
# For long videos split automatically into pages.
SEARCH_RANGES = {
    29:  (0.0, 15.16),
    34:  (0.0, 360.54),
    120: (0.0, 51.94),
    141: (0.0, 123.34),
}


CLASS_NAMES = {
    0: "SUPINE",
    1: "PRONE",
    2: "SITTING",
    3: "STANDING",
    4: "ALL_FOURS",
}


def sha256(path: Path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            b = f.read(
                1024 * 1024
            )

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def require(path: Path):

    if not path.exists():
        raise FileNotFoundError(path)


def read_frame(cap, t):

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        t * 1000.0
    )

    ok, frame = cap.read()

    if not ok:
        return None

    return frame


def build_pages(
    video_id,
    path,
    start,
    end
):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open {path}"
        )

    times = []

    t = start

    while (
        t <= end + 1e-9
    ):

        times.append(
            t
        )

        t += STEP_SEC

    pages = []

    page_count = math.ceil(
        len(times)
        /
        TILES_PER_PAGE
    )

    for page_index in range(
        page_count
    ):

        page_times = times[
            page_index
            *
            TILES_PER_PAGE
            :
            (
                page_index
                +
                1
            )
            *
            TILES_PER_PAGE
        ]

        tiles = []

        for timestamp in page_times:

            frame = read_frame(
                cap,
                timestamp
            )

            if frame is None:
                continue

            h, w = frame.shape[:2]

            tile_w = 260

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

            frame = cv2.resize(
                frame,
                (
                    tile_w,
                    tile_h
                )
            )

            header_h = 38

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
                f"vid {video_id:03d}  t={timestamp:.1f}s",
                (
                    5,
                    25
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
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
                    frame
                ]
            )

            tiles.append(
                tile
            )

        if not tiles:
            continue

        cols = 5

        rows = math.ceil(
            len(tiles)
            /
            cols
        )

        max_h = max(
            x.shape[0]
            for x in tiles
        )

        sheet = np.full(
            (
                rows * max_h,
                cols * 260,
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
            x = c * 260

            sheet[
                y:
                y + tile.shape[0],
                x:
                x + tile.shape[1]
            ] = tile

        page_start = page_times[0]
        page_end = page_times[-1]

        output = (
            CONTACT_DIR
            /
            (
                f"vid_{video_id:03d}_"
                f"{page_start:06.1f}_"
                f"{page_end:06.1f}.jpg"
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

    cap.release()

    return pages


def main():

    print("=" * 118)

    print(
        "STEP251C-1 - PREPARE FRESH TEST4 VISUAL ALIGNMENT"
    )

    print("=" * 118)

    print(
        "Candidate inference: FALSE"
    )

    print(
        "Baby inference: FALSE"
    )

    print(
        "Pose inference: FALSE"
    )

    print()

    require(
        RAW_LOCK
    )

    require(
        ANNO
    )

    raw_lock_sha = sha256(
        RAW_LOCK
    )

    if (
        raw_lock_sha
        !=
        EXPECTED_RAW_LOCK_SHA
    ):

        raise RuntimeError(
            "\nRAW LOCK SHA MISMATCH\n"
            f"Expected: {EXPECTED_RAW_LOCK_SHA}\n"
            f"Actual  : {raw_lock_sha}"
        )

    raw_lock = json.loads(
        RAW_LOCK.read_text(
            encoding="utf-8"
        )
    )

    videos_by_id = {
        int(x["video_index"]):
            x
        for x in raw_lock[
            "videos"
        ]
    }

    with ANNO.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    annotations = {}

    print("=" * 118)

    print(
        "OFFICIAL ANNOTATION ROWS"
    )

    print("=" * 118)

    for video_id in VIDEOS:

        matches = [
            row
            for row in rows
            if int(
                row[
                    "Video Index"
                ]
            )
            ==
            video_id
        ]

        if len(matches) != 1:

            raise RuntimeError(
                f"Unexpected annotation rows "
                f"for video {video_id}: "
                f"{len(matches)}"
            )

        row = matches[0]

        def intval(name):

            return int(
                row[name]
            )

        p1_class = intval(
            "Posture 1 Class"
        )

        p1_start = intval(
            "Posture 1 Start Frame"
        )

        p1_end = intval(
            "Posture 1 End Frame"
        )

        p2_start = intval(
            "Posture 2 Start Frame"
        )

        p2_end = intval(
            "Posture 2 End Frame"
        )

        p3_class = intval(
            "Posture 3 Class"
        )

        p3_start = intval(
            "Posture 3 Start Frame"
        )

        p3_end = intval(
            "Posture 3 End Frame"
        )

        annotations[
            video_id
        ] = {
            "video_index":
                video_id,

            "posture1": {
                "class_id":
                    p1_class,

                "class_name":
                    CLASS_NAMES.get(
                        p1_class,
                        f"CLASS_{p1_class}"
                    ),

                "start_frame":
                    p1_start,

                "end_frame":
                    p1_end,

                "start_sec_relative":
                    p1_start
                    /
                    ANNOTATION_FPS,

                "end_sec_relative":
                    p1_end
                    /
                    ANNOTATION_FPS,
            },

            "transition": {
                "start_frame":
                    p2_start,

                "end_frame":
                    p2_end,

                "start_sec_relative":
                    p2_start
                    /
                    ANNOTATION_FPS,

                "end_sec_relative":
                    p2_end
                    /
                    ANNOTATION_FPS,
            },

            "posture3": {
                "class_id":
                    p3_class,

                "class_name":
                    CLASS_NAMES.get(
                        p3_class,
                        f"CLASS_{p3_class}"
                    ),

                "start_frame":
                    p3_start,

                "end_frame":
                    p3_end,

                "start_sec_relative":
                    p3_start
                    /
                    ANNOTATION_FPS,

                "end_sec_relative":
                    p3_end
                    /
                    ANNOTATION_FPS,
            },

            "setting":
                row.get(
                    "Setting",
                    ""
                ),
        }

        a = annotations[
            video_id
        ]

        print()
        print(
            f"VIDEO {video_id:03d}"
        )

        print(
            "  P1:",
            a[
                "posture1"
            ][
                "class_name"
            ],
            (
                f"{a['posture1']['start_frame']}"
                f".."
                f"{a['posture1']['end_frame']}"
            ),
            (
                f"="
                f"{a['posture1']['start_sec_relative']:.2f}"
                f".."
                f"{a['posture1']['end_sec_relative']:.2f}s"
            )
        )

        print(
            "  TRANSITION:",
            (
                f"{a['transition']['start_frame']}"
                f".."
                f"{a['transition']['end_frame']}"
            ),
            (
                f"="
                f"{a['transition']['start_sec_relative']:.2f}"
                f".."
                f"{a['transition']['end_sec_relative']:.2f}s"
            )
        )

        print(
            "  P3:",
            a[
                "posture3"
            ][
                "class_name"
            ],
            (
                f"{a['posture3']['start_frame']}"
                f".."
                f"{a['posture3']['end_frame']}"
            ),
            (
                f"="
                f"{a['posture3']['start_sec_relative']:.2f}"
                f".."
                f"{a['posture3']['end_sec_relative']:.2f}s"
            )
        )

    print()
    print("=" * 118)

    print(
        "BUILDING 0.5s FINE CONTACT SHEETS"
    )

    print("=" * 118)

    page_manifest = {}

    for video_id in VIDEOS:

        raw = Path(
            videos_by_id[
                video_id
            ][
                "raw_path"
            ]
        )

        require(
            raw
        )

        start, end = (
            SEARCH_RANGES[
                video_id
            ]
        )

        pages = build_pages(
            video_id,
            raw,
            start,
            end
        )

        page_manifest[
            str(video_id)
        ] = pages

        print(
            f"vid {video_id:03d}: "
            f"{len(pages)} pages"
        )

    output = {
        "step":
            "STEP251C_1",

        "status":
            "VISUAL_ALIGNMENT_MATERIAL_READY",

        "raw_lock_sha256":
            raw_lock_sha,

        "annotation_fps":
            ANNOTATION_FPS,

        "annotations":
            annotations,

        "fine_step_sec":
            STEP_SEC,

        "fine_contact_pages":
            page_manifest,

        "candidate_inference_performed":
            False,

        "baby_detector_inference_performed":
            False,

        "pose_inference_performed":
            False,

        "next_action":
            "MANUAL_VISUAL_OFFSET_ALIGNMENT",
    }

    output_path = (
        OUT
        /
        "STEP251C1_ALIGNMENT_MATERIAL.json"
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 118)

    print(
        "STEP251C-1 RESULT"
    )

    print("=" * 118)

    print(
        "STATUS:",
        output[
            "status"
        ]
    )

    print(
        "RESULT:",
        output_path
    )

    print(
        "Candidate inference performed: FALSE"
    )

    print(
        "NEXT ACTION:",
        output[
            "next_action"
        ]
    )


if __name__ == "__main__":
    main()
