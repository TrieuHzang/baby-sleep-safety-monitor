from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw

OUT = Path(
    "/home/pi4/real_baby_validation_v2/results/"
    "step232c0_old_dev_contact.jpg"
)

VIDEOS = [
    (
        "01 real_safe_01",
        "/home/pi4/posture_real_baby_test/videos/real_baby_safe_01.mp4",
    ),
    (
        "02 real_safe_02",
        "/home/pi4/posture_real_baby_test/videos/real_baby_safe_02.mp4",
    ),
    (
        "03 real_prone_01",
        "/home/pi4/posture_real_baby_test/videos/real_baby_prone_01.mp4",
    ),
    (
        "04 real_prone_02",
        "/home/pi4/posture_real_baby_test/videos/real_baby_prone_02.mp4",
    ),
    (
        "05 real_prone_02_TRIM_DUPLICATE",
        "/home/pi4/posture_real_baby_test/videos/real_baby_prone_02_trim.mp4",
    ),
    (
        "06 covered_base_01",
        "/home/pi4/web_external_v2/raw/covered_base_01.mp4",
    ),
    (
        "07 prone_tummy_01",
        "/home/pi4/web_external_v2/raw/prone_tummy_01.mp4",
    ),
    (
        "08 safe_crib_01",
        "/home/pi4/web_external_v2/raw/safe_crib_01.mp4",
    ),
    (
        "09 safe_sleep_02",
        "/home/pi4/web_external_v2/raw/safe_sleep_02.mp4",
    ),
    (
        "10 safe_sleep_03",
        "/home/pi4/web_external_v2/raw/safe_sleep_03.mp4",
    ),
]

N = 8
W = 280
H = 180
HEADER = 45
MARGIN = 10


def sample(path):
    cap = cv2.VideoCapture(path)

    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = float(
        cap.get(cv2.CAP_PROP_FPS)
    )

    frames = []

    for idx in np.linspace(
        0,
        max(0, total - 1),
        N,
        dtype=int,
    ):
        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(idx),
        )

        ok, frame = cap.read()

        if not ok:
            continue

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        im = Image.fromarray(frame)

        im = ImageOps.contain(
            im,
            (W, H),
            Image.Resampling.BILINEAR,
        )

        canvas = Image.new(
            "RGB",
            (W, H),
            "black",
        )

        x = (W - im.width) // 2
        y = (H - im.height) // 2

        canvas.paste(
            im,
            (x, y),
        )

        d = ImageDraw.Draw(canvas)

        d.text(
            (5, H - 18),
            f"frame {idx+1}/{total}",
            fill="white",
        )

        frames.append(canvas)

    cap.release()

    return frames, total, fps


rows = []

for name, path in VIDEOS:
    p = Path(path)

    if not p.exists():
        continue

    frames, total, fps = sample(
        str(p)
    )

    rows.append(
        (
            name,
            p,
            frames,
            total,
            fps,
        )
    )


sheet = Image.new(
    "RGB",
    (
        MARGIN * 2 + N * W,
        MARGIN * 2 + len(rows) * (HEADER + H),
    ),
    "white",
)

draw = ImageDraw.Draw(sheet)

y = MARGIN

for name, path, frames, total, fps in rows:

    duration = (
        total / fps
        if fps > 0
        else 0
    )

    draw.text(
        (MARGIN, y + 5),
        (
            f"{name} | "
            f"{total} frames | "
            f"{fps:.2f} fps | "
            f"{duration:.2f}s"
        ),
        fill="black",
    )

    draw.text(
        (MARGIN, y + 23),
        str(path),
        fill="black",
    )

    y += HEADER

    for i, im in enumerate(frames):

        sheet.paste(
            im,
            (
                MARGIN + i * W,
                y,
            ),
        )

    y += H


sheet.save(
    OUT,
    quality=92,
)

print("STEP232C-0 CONTACT: PASS")
print(OUT)
