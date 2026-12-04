from pathlib import Path
import subprocess
import shutil

from PIL import Image, ImageDraw


ROOT = Path(
    "/home/pi4/real_baby_validation_v2"
)

TMP = (
    ROOT
    / "results"
    / "step232c0_thumbs"
)

OUT = (
    ROOT
    / "results"
    / "step232c0_old_dev_contact.jpg"
)

TMP.mkdir(
    parents=True,
    exist_ok=True,
)


VIDEOS = [
    (
        "01 REAL SAFE 01",
        "/home/pi4/posture_real_baby_test/videos/"
        "real_baby_safe_01.mp4",
    ),
    (
        "02 REAL SAFE 02",
        "/home/pi4/posture_real_baby_test/videos/"
        "real_baby_safe_02.mp4",
    ),
    (
        "03 REAL PRONE 01",
        "/home/pi4/posture_real_baby_test/videos/"
        "real_baby_prone_01.mp4",
    ),
    (
        "04 REAL PRONE 02",
        "/home/pi4/posture_real_baby_test/videos/"
        "real_baby_prone_02.mp4",
    ),
    (
        "05 PRONE 02 TRIM - DUPLICATE SOURCE",
        "/home/pi4/posture_real_baby_test/videos/"
        "real_baby_prone_02_trim.mp4",
    ),
    (
        "06 COVERED BASE 01",
        "/home/pi4/web_external_v2/raw/"
        "covered_base_01.mp4",
    ),
    (
        "07 PRONE TUMMY 01",
        "/home/pi4/web_external_v2/raw/"
        "prone_tummy_01.mp4",
    ),
    (
        "08 SAFE CRIB 01",
        "/home/pi4/web_external_v2/raw/"
        "safe_crib_01.mp4",
    ),
    (
        "09 SAFE SLEEP 02",
        "/home/pi4/web_external_v2/raw/"
        "safe_sleep_02.mp4",
    ),
    (
        "10 SAFE SLEEP 03",
        "/home/pi4/web_external_v2/raw/"
        "safe_sleep_03.mp4",
    ),
]


N = 6

CELL_W = 240
CELL_H = 150

HEADER_H = 42

MARGIN = 10


def duration(path):

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]

    x = subprocess.check_output(
        cmd,
        text=True,
    ).strip()

    return float(x)


def extract_frame(
    path,
    t,
    output,
):

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",

        # input-side seek = much faster
        "-ss",
        f"{t:.3f}",

        "-i",
        str(path),

        "-frames:v",
        "1",

        "-vf",
        (
            f"scale={CELL_W}:{CELL_H}:"
            "force_original_aspect_ratio=decrease,"
            f"pad={CELL_W}:{CELL_H}:"
            "(ow-iw)/2:(oh-ih)/2:black"
        ),

        "-q:v",
        "4",

        "-y",
        str(output),
    ]

    subprocess.run(
        cmd,
        check=True,
    )


rows = []


for video_index, (
    label,
    filename,
) in enumerate(VIDEOS):

    path = Path(filename)

    if not path.exists():

        print(
            "MISSING:",
            path,
        )

        continue

    dur = duration(
        path
    )

    # Avoid exact first/last frame.
    times = [
        dur * (i + 1) / (N + 1)
        for i in range(N)
    ]

    images = []

    print()
    print(
        f"[{video_index + 1:02d}]",
        label,
    )

    print(
        f"  duration={dur:.2f}s"
    )

    for i, t in enumerate(times):

        jpg = (
            TMP
            / f"{video_index:02d}_{i:02d}.jpg"
        )

        print(
            f"  thumbnail {i + 1}/{N}"
            f" @ {t:.2f}s"
        )

        extract_frame(
            path,
            t,
            jpg,
        )

        images.append(
            Image.open(
                jpg
            ).convert(
                "RGB"
            )
        )

    rows.append(
        (
            label,
            str(path),
            dur,
            images,
        )
    )


sheet_w = (
    MARGIN * 2
    + N * CELL_W
)

sheet_h = (
    MARGIN * 2
    + len(rows)
    * (
        HEADER_H
        + CELL_H
    )
)


sheet = Image.new(
    "RGB",
    (
        sheet_w,
        sheet_h,
    ),
    "white",
)

draw = ImageDraw.Draw(
    sheet
)


y = MARGIN


for (
    label,
    path,
    dur,
    images,
) in rows:

    draw.text(
        (
            MARGIN,
            y + 3,
        ),
        (
            f"{label}"
            f" | {dur:.2f}s"
        ),
        fill="black",
    )

    draw.text(
        (
            MARGIN,
            y + 20,
        ),
        path,
        fill="black",
    )

    y += HEADER_H

    for i, im in enumerate(
        images
    ):

        sheet.paste(
            im,
            (
                MARGIN
                + i * CELL_W,
                y,
            ),
        )

    y += CELL_H


sheet.save(
    OUT,
    quality=90,
)


print()
print("=" * 90)
print("STEP232C-0B: PASS")
print("=" * 90)
print(OUT)
