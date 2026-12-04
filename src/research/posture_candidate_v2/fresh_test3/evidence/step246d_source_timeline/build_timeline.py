#!/usr/bin/env python3

from pathlib import Path
import cv2
import math
import numpy as np


TEST3 = Path(
    "/home/pi4/posture_candidate_v2/fresh_test3"
)

OUT = (
    TEST3
    / "evidence"
    / "step246d_source_timeline"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

VIDEOS = {
    40: TEST3 / "raw" / "infact_040.mp4",
    76: TEST3 / "raw" / "infact_076.mp4",
    78: TEST3 / "raw" / "infact_078.mp4",
}

SAMPLE_STEP_SEC = 1.0
TILE_W = 300
COLS = 5


def read_frame(cap, sec):

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        sec * 1000.0
    )

    ok, frame = cap.read()

    if not ok:
        return None

    return frame


def make_tile(frame, video_id, sec):

    h, w = frame.shape[:2]

    target_h = max(
        1,
        int(h * TILE_W / w)
    )

    image = cv2.resize(
        frame,
        (TILE_W, target_h)
    )

    header = np.zeros(
        (45, TILE_W, 3),
        dtype=np.uint8
    )

    tile = np.vstack(
        [header, image]
    )

    cv2.putText(
        tile,
        f"InfAct {video_id:03d}  t={sec:.1f}s",
        (7, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return tile


def main():

    print("=" * 100)
    print(
        "STEP246D-R4 - RAW SOURCE TIMELINE AUDIT"
    )
    print("=" * 100)

    print(
        "Candidate inference used: FALSE"
    )

    for video_id, path in VIDEOS.items():

        if not path.exists():
            raise FileNotFoundError(
                path
            )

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

        frame_count = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        duration = (
            frame_count / fps
            if fps > 0
            else 0.0
        )

        print()
        print(
            f"Video {video_id}: "
            f"fps={fps:.3f} "
            f"frames={frame_count} "
            f"duration={duration:.2f}s"
        )

        times = np.arange(
            0.0,
            max(
                0.0,
                duration - 0.05
            ),
            SAMPLE_STEP_SEC
        )

        tiles = []

        for sec in times:

            frame = read_frame(
                cap,
                float(sec)
            )

            if frame is None:
                continue

            tiles.append(
                make_tile(
                    frame,
                    video_id,
                    float(sec)
                )
            )

        cap.release()

        if not tiles:
            raise RuntimeError(
                f"No frames for video {video_id}"
            )

        max_h = max(
            x.shape[0]
            for x in tiles
        )

        rows = math.ceil(
            len(tiles) / COLS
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

        output = (
            OUT
            / f"infact_{video_id:03d}_timeline_1s.jpg"
        )

        cv2.imwrite(
            str(output),
            sheet
        )

        print(
            "Timeline:",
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
