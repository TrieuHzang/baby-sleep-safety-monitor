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
    / "step246d_gt_audit_25hz"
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


def frame_at_time(path, sec):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open: {path}"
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
    sec
):

    target_w = 420

    h, w = frame.shape[:2]

    target_h = int(
        h * target_w / w
    )

    frame = cv2.resize(
        frame,
        (
            target_w,
            target_h
        )
    )

    header_h = 82

    canvas = np.zeros(
        (
            header_h + target_h,
            target_w,
            3
        ),
        dtype=np.uint8
    )

    canvas[
        header_h:,
        :
    ] = frame

    cv2.putText(
        canvas,
        (
            f"InfAct {video_id:03d} "
            f"GT={segment['label']}"
        ),
        (7, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        (
            f"posture={segment['posture']}"
        ),
        (7, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        (
            f"anno={anno_frame:.1f} "
            f"t={sec:.2f}s"
        ),
        (7, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return canvas


def main():

    print("=" * 100)
    print(
        "STEP246D-R2 - FRESH TEST3 GROUND-TRUTH VISUAL AUDIT"
    )
    print("=" * 100)

    print(
        "Candidate V2 inference used: FALSE"
    )

    print(
        "Videos: 40, 76, 78"
    )

    print(
        "Annotation FPS reference:",
        ANNOTATION_FPS
    )

    print()

    for video_id, cfg in VIDEOS.items():

        path = cfg["path"]

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        tiles = []

        for segment in cfg[
            "segments"
        ]:

            start = int(
                segment["start"]
            )

            end = int(
                segment["end"]
            )

            # Stay away from transition boundaries.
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

                sec = (
                    anno_frame
                    /
                    ANNOTATION_FPS
                )

                frame = frame_at_time(
                    path,
                    sec
                )

                tile = make_tile(
                    frame,
                    video_id,
                    segment,
                    anno_frame,
                    sec
                )

                tiles.append(
                    tile
                )

        max_h = max(
            x.shape[0]
            for x in tiles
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

            y = row * max_h
            x = col * 420

            sheet[
                y:y + tile.shape[0],
                x:x + tile.shape[1]
            ] = tile

        output = (
            OUT
            / f"infact_{video_id:03d}_gt_audit.jpg"
        )

        cv2.imwrite(
            str(output),
            sheet
        )

        print(
            f"Video {video_id}: {output}"
        )

    print()
    print(
        "GROUND TRUTH AUDIT IMAGES CREATED"
    )

    print(
        "CANDIDATE V2 HAS NOT BEEN RUN"
    )

    print(
        "FRESH TEST2 USED: FALSE"
    )


if __name__ == "__main__":
    main()
