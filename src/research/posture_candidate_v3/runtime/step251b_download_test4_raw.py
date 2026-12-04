#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import math
import re
import shutil
import subprocess

import cv2
import numpy as np


V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

TEST4 = (
    V3
    / "fresh_test4"
)

RAW_DIR = (
    TEST4
    / "raw"
)

OUT = (
    TEST4
    / "evidence"
    / "step251b_raw_download"
)

CONTACT_DIR = (
    OUT
    / "contact_sheets"
)

SELECTION_LOCK = (
    TEST4
    / "locks"
    / "TEST4_SELECTION_AMENDMENT_01.json"
)

RAW_LOCK = (
    TEST4
    / "locks"
    / "TEST4_RAW_DOWNLOAD_LOCK.json"
)

YTDLP = Path(
    "/home/pi4/baby_monitor_venvs/"
    "data_tools/bin/yt-dlp"
)

FFPROBE = Path(
    "/usr/bin/ffprobe"
)

EXPECTED_SELECTION_SHA = (
    "ee570fde387a338240c031174689de38"
    "4a75a4e930e0e4d09d15faf9932c5225"
)

ANNOTATION_FPS = 25.0

COARSE_STEP_SEC = 3.0
MAX_TILES_PER_SHEET = 30

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

CONTACT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def sha256(path: Path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def require(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            path
        )


def parse_fraction(value):

    if not value:
        return 0.0

    if "/" in value:

        a, b = value.split(
            "/",
            1
        )

        try:

            a = float(a)
            b = float(b)

            if b == 0:
                return 0.0

            return a / b

        except Exception:
            return 0.0

    try:
        return float(value)

    except Exception:
        return 0.0


def probe_video(path: Path):

    proc = subprocess.run(
        [
            str(FFPROBE),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            (
                "stream=width,height,"
                "r_frame_rate,avg_frame_rate,"
                "nb_frames:"
                "format=duration,size"
            ),
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    data = json.loads(
        proc.stdout
    )

    stream = (
        data.get(
            "streams",
            [{}]
        )[0]
    )

    fmt = data.get(
        "format",
        {}
    )

    fps = parse_fraction(
        stream.get(
            "avg_frame_rate"
        )
    )

    if fps <= 0:

        fps = parse_fraction(
            stream.get(
                "r_frame_rate"
            )
        )

    duration = float(
        fmt.get(
            "duration",
            0.0
        )
        or 0.0
    )

    return {
        "width":
            int(
                stream.get(
                    "width",
                    0
                )
                or 0
            ),

        "height":
            int(
                stream.get(
                    "height",
                    0
                )
                or 0
            ),

        "fps":
            fps,

        "duration_sec":
            duration,

        "nb_frames":
            stream.get(
                "nb_frames"
            ),

        "size_bytes":
            int(
                fmt.get(
                    "size",
                    path.stat().st_size
                )
                or
                path.stat().st_size
            ),
    }


def extract_url_time_hint(url):

    patterns = [
        r"[?&]t=(\d+)s?",
        r"[?&]start=(\d+)",
    ]

    for pattern in patterns:

        m = re.search(
            pattern,
            url
        )

        if m:

            return int(
                m.group(1)
            )

    return None


def download_video(
    video_id,
    source_id
):

    prefix = (
        RAW_DIR
        / f"infact_rest_{video_id:03d}"
    )

    existing = []

    for ext in [
        ".mp4",
        ".mkv",
        ".webm",
        ".mov",
    ]:

        candidate = Path(
            str(prefix)
            +
            ext
        )

        if candidate.exists():
            existing.append(
                candidate
            )

    if len(existing) > 1:

        raise RuntimeError(
            f"Multiple raw files exist for video {video_id}: "
            f"{existing}"
        )

    if len(existing) == 1:

        print(
            "Existing raw file reused:",
            existing[0]
        )

        return existing[0]

    # Always download complete source video.
    # Do NOT carry YouTube ?t= timestamp into download logic.
    canonical_url = (
        "https://www.youtube.com/watch?v="
        +
        source_id
    )

    output_template = (
        str(prefix)
        +
        ".%(ext)s"
    )

    command = [
        str(YTDLP),

        "--no-playlist",

        "-f",
        (
            "bv*[height<=1080]+ba/"
            "b[height<=1080]/"
            "best"
        ),

        "--merge-output-format",
        "mp4",

        "-o",
        output_template,

        canonical_url,
    ]

    print()
    print(
        "Downloading:",
        canonical_url
    )

    proc = subprocess.run(
        command
    )

    if proc.returncode != 0:

        raise RuntimeError(
            f"yt-dlp failed for video {video_id}"
        )

    matches = []

    for ext in [
        ".mp4",
        ".mkv",
        ".webm",
        ".mov",
    ]:

        candidate = Path(
            str(prefix)
            +
            ext
        )

        if candidate.exists():
            matches.append(
                candidate
            )

    if len(matches) != 1:

        raise RuntimeError(
            f"Cannot resolve downloaded file for "
            f"video {video_id}: {matches}"
        )

    return matches[0]


def read_frame_at(
    cap,
    timestamp
):

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        float(timestamp)
        *
        1000.0
    )

    ok, frame = cap.read()

    if not ok:
        return None

    return frame


def make_contact_pages(
    video_id,
    path,
    duration
):

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open for contact sheet: {path}"
        )

    timestamps = []

    t = 0.0

    while (
        t
        <=
        duration
        +
        1e-6
    ):

        timestamps.append(
            t
        )

        t += COARSE_STEP_SEC

    if (
        timestamps
        and
        duration
        -
        timestamps[-1]
        >
        1.0
    ):

        timestamps.append(
            max(
                0.0,
                duration
                -
                0.1
            )
        )

    page_paths = []

    for page_index in range(
        math.ceil(
            len(timestamps)
            /
            MAX_TILES_PER_SHEET
        )
    ):

        page_times = timestamps[
            page_index
            *
            MAX_TILES_PER_SHEET
            :
            (
                page_index
                +
                1
            )
            *
            MAX_TILES_PER_SHEET
        ]

        tiles = []

        for timestamp in page_times:

            frame = read_frame_at(
                cap,
                timestamp
            )

            if frame is None:
                continue

            h, w = frame.shape[:2]

            tile_w = 320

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

            header_h = 42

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
                (
                    f"vid {video_id:03d} "
                    f"t={timestamp:.1f}s"
                ),
                (
                    8,
                    28
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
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
                        frame
                    ]
                )
            )

        if not tiles:
            continue

        cols = 5

        rows = math.ceil(
            len(tiles)
            /
            cols
        )

        tile_w = max(
            x.shape[1]
            for x in tiles
        )

        tile_h = max(
            x.shape[0]
            for x in tiles
        )

        sheet = np.full(
            (
                rows * tile_h,
                cols * tile_w,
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

            y = r * tile_h
            x = c * tile_w

            sheet[
                y:
                y + tile.shape[0],
                x:
                x + tile.shape[1]
            ] = tile

        output = (
            CONTACT_DIR
            /
            (
                f"infact_rest_{video_id:03d}_"
                f"coarse_page_{page_index + 1:02d}.jpg"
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

        page_paths.append(
            str(output)
        )

    cap.release()

    return page_paths


def main():

    print("=" * 120)

    print(
        "STEP251B - FRESH TEST4 RAW DOWNLOAD + HASH + COARSE ALIGNMENT CONTACTS"
    )

    print("=" * 120)

    print(
        "Candidate inference performed: FALSE"
    )

    print(
        "Pose inference performed: FALSE"
    )

    print(
        "Baby detector inference performed: FALSE"
    )

    print()

    require(
        SELECTION_LOCK
    )

    require(
        YTDLP
    )

    require(
        FFPROBE
    )

    selection_sha = sha256(
        SELECTION_LOCK
    )

    print(
        "Selection lock SHA256:",
        selection_sha
    )

    if (
        selection_sha
        !=
        EXPECTED_SELECTION_SHA
    ):

        raise RuntimeError(
            "\nTEST4 SELECTION LOCK SHA MISMATCH\n"
            f"Expected: {EXPECTED_SELECTION_SHA}\n"
            f"Actual  : {selection_sha}"
        )

    selection = json.loads(
        SELECTION_LOCK.read_text(
            encoding="utf-8"
        )
    )

    if (
        selection[
            "status"
        ]
        !=
        "PRELOCKED_STABLE_STATE_TEST4"
    ):

        raise RuntimeError(
            "TEST4 R1 is not prelocked."
        )

    selected = selection[
        "selected"
    ]

    if len(selected) != 4:

        raise RuntimeError(
            "Expected exactly four TEST4 videos."
        )

    raw_entries = []

    for item in selected:

        video_id = int(
            item[
                "video_index"
            ]
        )

        label = item[
            "label"
        ]

        source_id = item[
            "source_id"
        ]

        original_url = item[
            "url"
        ]

        print()
        print(
            "-" * 120
        )

        print(
            f"VIDEO {video_id:03d} "
            f"GT={label}"
        )

        path = download_video(
            video_id,
            source_id
        )

        file_sha = sha256(
            path
        )

        metadata = probe_video(
            path
        )

        url_hint = extract_url_time_hint(
            original_url
        )

        annotation_start_sec = (
            float(
                item[
                    "start_frame"
                ]
            )
            /
            ANNOTATION_FPS
        )

        annotation_end_sec = (
            float(
                item[
                    "end_frame"
                ]
            )
            /
            ANNOTATION_FPS
        )

        annotation_duration = (
            annotation_end_sec
            -
            annotation_start_sec
        )

        pages = make_contact_pages(
            video_id,
            path,
            metadata[
                "duration_sec"
            ]
        )

        entry = {
            "video_index":
                video_id,

            "ground_truth":
                label,

            "annotation_segment":
                item[
                    "annotation_segment"
                ],

            "annotation_fps":
                ANNOTATION_FPS,

            "annotation_start_frame":
                int(
                    item[
                        "start_frame"
                    ]
                ),

            "annotation_end_frame":
                int(
                    item[
                        "end_frame"
                    ]
                ),

            "annotation_start_sec_relative":
                annotation_start_sec,

            "annotation_end_sec_relative":
                annotation_end_sec,

            "annotation_duration_sec":
                annotation_duration,

            "source_id":
                source_id,

            "original_url":
                original_url,

            "canonical_full_source_url":
                (
                    "https://www.youtube.com/watch?v="
                    +
                    source_id
                ),

            "url_time_hint_sec":
                url_hint,

            "url_time_hint_is_annotation_offset":
                False,

            "raw_path":
                str(path),

            "raw_sha256":
                file_sha,

            "raw_size_bytes":
                path.stat().st_size,

            "video_metadata":
                metadata,

            "coarse_contact_sheets":
                pages,

            "source_offset_sec":
                None,

            "alignment_status":
                "PENDING_VISUAL_ALIGNMENT",
        }

        raw_entries.append(
            entry
        )

        print(
            "RAW:",
            path
        )

        print(
            "SHA256:",
            file_sha
        )

        print(
            (
                "Video:"
                f" {metadata['width']}x"
                f"{metadata['height']} "
                f"{metadata['fps']:.6f} fps "
                f"{metadata['duration_sec']:.3f}s"
            )
        )

        print(
            (
                "Annotation relative:"
                f" {annotation_start_sec:.2f}"
                f"..{annotation_end_sec:.2f}s"
                f" ({label})"
            )
        )

        print(
            "URL timestamp hint:",
            url_hint
        )

        print(
            "Contact pages:",
            len(pages)
        )

    lock = {
        "step":
            "STEP251B",

        "status":
            "RAW_DOWNLOADED_PENDING_ALIGNMENT",

        "test":
            "FRESH_TEST4",

        "selection_lock":
            str(
                SELECTION_LOCK
            ),

        "selection_lock_sha256":
            selection_sha,

        "annotation_fps":
            ANNOTATION_FPS,

        "videos":
            raw_entries,

        "candidate_inference_performed":
            False,

        "baby_detector_inference_performed":
            False,

        "pose_inference_performed":
            False,

        "ground_truth_modified":
            False,

        "membership_modified":
            False,

        "note":
            (
                "YouTube URL timestamp hints are metadata only. "
                "They are not treated as InfAct annotation-to-source "
                "offsets. Source offsets must be established by "
                "visual alignment before candidate inference."
            ),

        "next_action":
            "STEP251C_VISUAL_SOURCE_OFFSET_ALIGNMENT",
    }

    RAW_LOCK.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    raw_lock_sha = sha256(
        RAW_LOCK
    )

    (
        TEST4
        / "locks"
        / "TEST4_RAW_DOWNLOAD_LOCK_SHA256.txt"
    ).write_text(
        (
            f"{raw_lock_sha}  "
            f"{RAW_LOCK}\n"
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 120)

    print(
        "STEP251B RESULT"
    )

    print("=" * 120)

    print(
        "STATUS:",
        lock[
            "status"
        ]
    )

    for entry in raw_entries:

        meta = entry[
            "video_metadata"
        ]

        print()
        print(
            (
                f"vid={entry['video_index']:03d} "
                f"GT={entry['ground_truth']:5s} "
                f"duration={meta['duration_sec']:.2f}s "
                f"fps={meta['fps']:.3f}"
            )
        )

        print(
            "  SHA256:",
            entry[
                "raw_sha256"
            ]
        )

        print(
            (
                "  annotation relative:"
                f" {entry['annotation_start_sec_relative']:.2f}"
                f"..{entry['annotation_end_sec_relative']:.2f}s"
            )
        )

        print(
            "  URL hint:",
            entry[
                "url_time_hint_sec"
            ]
        )

    print()
    print(
        "RAW LOCK:",
        RAW_LOCK
    )

    print(
        "RAW LOCK SHA256:",
        raw_lock_sha
    )

    print()

    print(
        "Candidate inference performed: FALSE"
    )

    print(
        "NEXT ACTION:",
        lock[
            "next_action"
        ]
    )


if __name__ == "__main__":
    main()
