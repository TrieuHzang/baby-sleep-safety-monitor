#!/usr/bin/env python3

from pathlib import Path
import cv2
import numpy as np


TEST3 = Path(
    "/home/pi4/posture_candidate_v2/fresh_test3"
)

OUT = (
    TEST3
    / "evidence"
    / "step246d_gt_audit_aligned"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

ANNOTATION_FPS = 25.0


VIDEOS = {

    40: {
        "path":
            TEST3 / "raw" / "infact_040.mp4",

        "offset":
            10.0,

        "segments": [
            {
                "label": "SAFE",
                "posture": "SUPINE",
                "start": 0,
                "end": 137
            },
            {
                "label": "PRONE",
                "posture": "PRONE",
                "start": 249,
                "end": 378
            }
        ]
    },

    76: {
        "path":
            TEST3 / "raw" / "infact_076.mp4",

        "offset":
            15.0,

        "segments": [
            {
                "label": "PRONE",
                "posture": "PRONE",
                "start": 0,
                "end": 77
            },
            {
                "label": "SAFE",
                "posture": "SUPINE",
                "start": 92,
                "end": 201
            }
        ]
    },

    78: {
        "path":
            TEST3 / "raw" / "infact_078.mp4",

        "offset":
            10.0,

        "segments": [
            {
                "label": "SAFE",
                "posture": "SUPINE",
                "start": 0,
                "end": 123
            },
            {
                "label": "PRONE",
                "posture": "PRONE",
                "start": 186,
                "end": 245
            }
        ]
    }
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


def tile(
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

    height = int(
        h * width / w
    )

    frame = cv2.resize(
        frame,
        (width, height)
    )

    header_h = 105

    out = np.zeros(
        (
            header_h + height,
            width,
            3
        ),
        dtype=np.uint8
    )

    out[
        header_h:,
        :
    ] = frame

    lines = [
        (
            f"InfAct {video_id:03d} "
            f"GT={segment['label']} "
            f"{segment['posture']}"
        ),
        (
            f"anno_frame={anno_frame:.1f} "
            f"anno_t={anno_sec:.2f}s"
        ),
        (
            f"offset={offset:.2f}s "
            f"raw_t={raw_sec:.2f}s"
        ),
    ]

    for i, text in enumerate(lines):

        cv2.putText(
            out,
            text,
            (
                7,
                27 + i * 30
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return out


def main():

    print("=" * 100)
    print(
        "STEP246D-R5 - OFFSET-ALIGNED GROUND TRUTH AUDIT"
    )
    print("=" * 100)

    print(
        "Candidate V2 inference used: FALSE"
    )

    print(
        "Annotation FPS:",
        ANNOTATION_FPS
    )

    print()

    for video_id, cfg in VIDEOS.items():

        path = cfg["path"]

        offset = float(
            cfg["offset"]
        )

        tiles = []

        print(
            f"Video {video_id}: "
            f"offset={offset:.2f}s"
        )

        for segment in cfg[
            "segments"
        ]:

            start = float(
                segment["start"]
            )

            end = float(
                segment["end"]
            )

            for fraction in (
                0.25,
                0.50,
                0.75
            ):

                anno_frame = (
                    start
                    +
                    fraction
                    * (
                        end - start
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
                    tile(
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

        for i, t in enumerate(
            tiles
        ):

            row = i // 3
            col = i % 3

            y = row * max_h
            x = col * 420

            sheet[
                y:y+t.shape[0],
                x:x+t.shape[1]
            ] = t

        output = (
            OUT
            / f"infact_{video_id:03d}_aligned.jpg"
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
    print(
        "CANDIDATE V2 HAS NOT BEEN RUN"
    )

    print(
        "FRESH TEST2 USED: FALSE"
    )


if __name__ == "__main__":
    main()
