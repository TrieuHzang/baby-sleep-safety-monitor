#!/usr/bin/env python3

from pathlib import Path
import cv2
import numpy as np


V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

OUT = (
    V3
    / "evidence"
    / "step249c_gt_alignment"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

ANNOTATION_FPS = 25.0


VIDEOS = {

    10: {
        "path":
            V3 / "raw" / "infact_train_010.mp4",

        "offset":
            0.0,

        "segments": [
            {
                "label": "SAFE",
                "posture": "SUPINE",
                "start": 0,
                "end": 178,
            },
            {
                "label": "PRONE",
                "posture": "PRONE",
                "start": 236,
                "end": 457,
            },
        ],
    },

    75: {
        "path":
            V3 / "raw" / "infact_train_075.mp4",

        "offset":
            10.0,

        "segments": [
            {
                "label": "SAFE",
                "posture": "SUPINE",
                "start": 0,
                "end": 75,
            },
            {
                "label": "PRONE",
                "posture": "PRONE",
                "start": 91,
                "end": 251,
            },
        ],
    },

    113: {
        "path":
            V3 / "raw" / "infact_train_113.mp4",

        "offset":
            0.0,

        "segments": [
            {
                "label": "SAFE",
                "posture": "SUPINE",
                "start": 0,
                "end": 118,
            },
            {
                "label": "PRONE",
                "posture": "PRONE",
                "start": 176,
                "end": 336,
            },
        ],
    },

    51: {
        "path":
            V3 / "raw" / "infact_train_051.mp4",

        "offset":
            56.0,

        "segments": [
            {
                "label": "PRONE",
                "posture": "PRONE",
                "start": 0,
                "end": 80,
            },
            {
                "label": "SAFE",
                "posture": "SUPINE",
                "start": 90,
                "end": 184,
            },
        ],
    },

    89: {
        "path":
            V3 / "raw" / "infact_train_089.mp4",

        "offset":
            60.0,

        "segments": [
            {
                "label": "PRONE",
                "posture": "PRONE",
                "start": 0,
                "end": 119,
            },
            {
                "label": "SAFE",
                "posture": "SUPINE",
                "start": 198,
                "end": 380,
            },
        ],
    },

    116: {
        "path":
            V3 / "raw" / "infact_train_116.mp4",

        "offset":
            0.0,

        "segments": [
            {
                "label": "PRONE",
                "posture": "PRONE",
                "start": 0,
                "end": 91,
            },
            {
                "label": "SAFE",
                "posture": "SUPINE",
                "start": 175,
                "end": 306,
            },
        ],
    },
}


def read_frame(path, sec):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open {path}"
        )

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        sec * 1000.0
    )

    ok, frame = cap.read()

    cap.release()

    if not ok:
        raise RuntimeError(
            f"Cannot read {path} at {sec:.3f}s"
        )

    return frame


def make_tile(
    frame,
    video_id,
    segment,
    anno_frame,
    anno_sec,
    raw_sec,
    offset
):

    width = 420

    h, w = frame.shape[:2]

    height = max(
        1,
        int(
            h * width / w
        )
    )

    frame = cv2.resize(
        frame,
        (
            width,
            height
        )
    )

    header_h = 105

    tile = np.zeros(
        (
            header_h + height,
            width,
            3
        ),
        dtype=np.uint8
    )

    tile[
        header_h:,
        :
    ] = frame

    lines = [
        (
            f"InfAct TRAIN {video_id:03d} "
            f"GT={segment['label']} "
            f"{segment['posture']}"
        ),
        (
            f"anno={anno_frame:.1f} "
            f"anno_t={anno_sec:.2f}s"
        ),
        (
            f"offset={offset:.2f}s "
            f"raw_t={raw_sec:.2f}s"
        ),
    ]

    for i, text in enumerate(
        lines
    ):

        cv2.putText(
            tile,
            text,
            (
                7,
                27 + i * 30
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

    return tile


def main():

    print("=" * 105)

    print(
        "STEP249C - DEVELOPMENT V4 ALIGNED GT AUDIT"
    )

    print("=" * 105)

    print(
        "Candidate V3 inference used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct REST consumed: FALSE"
    )

    print(
        "Annotation FPS:",
        ANNOTATION_FPS
    )

    print()

    for video_id, cfg in VIDEOS.items():

        path = cfg[
            "path"
        ]

        offset = float(
            cfg[
                "offset"
            ]
        )

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        print(
            f"Video {video_id:03d}: "
            f"offset={offset:.2f}s"
        )

        tiles = []

        for segment in cfg[
            "segments"
        ]:

            start = float(
                segment[
                    "start"
                ]
            )

            end = float(
                segment[
                    "end"
                ]
            )

            # Three points well inside each stable interval.
            for fraction in (
                0.20,
                0.50,
                0.80
            ):

                anno_frame = (
                    start
                    +
                    fraction
                    *
                    (
                        end
                        -
                        start
                    )
                )

                anno_sec = (
                    anno_frame
                    /
                    ANNOTATION_FPS
                )

                raw_sec = (
                    offset
                    +
                    anno_sec
                )

                frame = read_frame(
                    path,
                    raw_sec
                )

                tiles.append(
                    make_tile(
                        frame,
                        video_id,
                        segment,
                        anno_frame,
                        anno_sec,
                        raw_sec,
                        offset
                    )
                )

        max_h = max(
            t.shape[0]
            for t in tiles
        )

        sheet = np.full(
            (
                max_h * 2,
                420 * 3,
                3
            ),
            255,
            dtype=np.uint8
        )

        for i, tile in enumerate(
            tiles
        ):

            row = i // 3
            col = i % 3

            y = (
                row
                *
                max_h
            )

            x = (
                col
                *
                420
            )

            sheet[
                y:
                y + tile.shape[0],
                x:
                x + tile.shape[1]
            ] = tile

        output = (
            OUT
            /
            f"infact_train_{video_id:03d}_aligned.jpg"
        )

        cv2.imwrite(
            str(output),
            sheet
        )

        print(
            "  ->",
            output
        )

    print()

    print("=" * 105)

    print(
        "STEP249C COMPLETE"
    )

    print("=" * 105)

    print(
        "Candidate V3 inference used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct REST consumed: FALSE"
    )


if __name__ == "__main__":
    main()
