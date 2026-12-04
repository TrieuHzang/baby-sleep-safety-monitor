#!/usr/bin/env python3

from pathlib import Path
import cv2
import math


OUT = Path(
    "/home/pi4/real_baby_fix_v1/"
    "results/step240b_video_audit"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


VIDEOS = [
    # ========================================================
    # OLD REAL-BABY DEVELOPMENT
    # ========================================================

    Path(
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_safe_01.mp4"
    ),

    Path(
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_safe_02.mp4"
    ),

    Path(
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_prone_01.mp4"
    ),

    Path(
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_prone_02_trim.mp4"
    ),

    # ========================================================
    # PLUS DEVELOPMENT
    # ========================================================

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_01.mp4"
    ),

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_02.mp4"
    ),

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_03.mp4"
    ),

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_04.mp4"
    ),

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_01.mp4"
    ),

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_02.mp4"
    ),

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_03.mp4"
    ),

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_04.mp4"
    ),

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_05.mp4"
    ),

    Path(
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_06.mp4"
    ),

    # ========================================================
    # WEB DEVELOPMENT
    # ========================================================

    Path(
        "/home/pi4/web_external_v2/raw/"
        "prone_tummy_01.mp4"
    ),

    Path(
        "/home/pi4/web_external_v2/raw/"
        "safe_crib_01.mp4"
    ),

    Path(
        "/home/pi4/web_external_v2/raw/"
        "safe_sleep_02.mp4"
    ),

    Path(
        "/home/pi4/web_external_v2/raw/"
        "safe_sleep_03.mp4"
    ),
]


def read_frame(
    cap,
    frame_index,
):

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        int(frame_index),
    )

    ok, frame = cap.read()

    if not ok:
        return None

    return frame


def make_video_row(
    path,
    samples=8,
):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():

        print(
            "OPEN FAILED:",
            path
        )

        return None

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

    duration = (
        total_frames / fps
        if fps > 0
        else 0.0
    )

    indices = []

    if total_frames > 1:

        for i in range(samples):

            idx = int(
                round(
                    i
                    * (total_frames - 1)
                    / max(
                        1,
                        samples - 1
                    )
                )
            )

            indices.append(idx)

    else:

        indices = [0]

    thumbs = []

    thumb_w = 240
    thumb_h = 150

    for idx in indices:

        frame = read_frame(
            cap,
            idx,
        )

        if frame is None:
            continue

        h, w = frame.shape[:2]

        scale = min(
            thumb_w / w,
            thumb_h / h,
        )

        nw = max(
            1,
            int(w * scale)
        )

        nh = max(
            1,
            int(h * scale)
        )

        resized = cv2.resize(
            frame,
            (nw, nh),
            interpolation=cv2.INTER_AREA,
        )

        tile = (
            0 * cv2.copyMakeBorder(
                resized,
                0,
                max(
                    0,
                    thumb_h - nh
                ),
                0,
                max(
                    0,
                    thumb_w - nw
                ),
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
        )

        # Recreate proper canvas.
        import numpy as np

        tile = np.zeros(
            (
                thumb_h + 28,
                thumb_w,
                3,
            ),
            dtype=np.uint8,
        )

        x = (
            thumb_w - nw
        ) // 2

        y = (
            thumb_h - nh
        ) // 2

        tile[
            y:y+nh,
            x:x+nw
        ] = resized

        t = (
            idx / fps
            if fps > 0
            else 0.0
        )

        cv2.putText(
            tile,
            f"{t:.1f}s",
            (5, thumb_h + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        thumbs.append(
            tile
        )

    cap.release()

    if not thumbs:
        return None

    import numpy as np

    row = np.hstack(
        thumbs
    )

    header_h = 48

    header = np.zeros(
        (
            header_h,
            row.shape[1],
            3,
        ),
        dtype=np.uint8,
    )

    title = (
        f"{path.parent.name}/{path.name} "
        f"| duration={duration:.2f}s"
    )

    cv2.putText(
        header,
        title,
        (8, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return np.vstack(
        [
            header,
            row,
        ]
    )


def main():

    print("=" * 100)
    print(
        "STEP240B - DEVELOPMENT RAW VIDEO VISUAL AUDIT"
    )
    print("=" * 100)

    rows = []

    valid = 0

    for path in VIDEOS:

        if not path.exists():

            print(
                "MISSING:",
                path
            )

            continue

        print(
            "PROCESS:",
            path
        )

        row = make_video_row(
            path,
            samples=8,
        )

        if row is not None:

            rows.append(
                row
            )

            valid += 1

    if not rows:

        raise RuntimeError(
            "No video rows created."
        )

    # Same width should already be guaranteed.
    sheet = cv2.vconcat(
        rows
    )

    out = (
        OUT
        / "step240b_development_video_contact_sheet.jpg"
    )

    cv2.imwrite(
        str(out),
        sheet,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            92,
        ],
    )

    print()
    print("=" * 100)
    print(
        "STEP240B RESULT"
    )
    print("=" * 100)

    print(
        "VIDEOS:",
        valid
    )

    print(
        "CONTACT:",
        out
    )


if __name__ == "__main__":
    main()
