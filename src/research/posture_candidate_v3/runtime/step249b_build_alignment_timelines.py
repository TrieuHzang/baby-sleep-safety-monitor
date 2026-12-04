#!/usr/bin/env python3

from pathlib import Path
import csv
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np


V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

INFACT = Path(
    "/home/pi4/posture_candidate_v2/fresh_test3/"
    "source/InfAct/InfAct"
)

ANNO = (
    INFACT
    / "InfAct_anno.csv"
)

XLSX = (
    INFACT
    / "YouTube_Link_InfAct.xlsx"
)

OUT = (
    V3
    / "evidence"
    / "step249b_source_alignment"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


SELECTED = [
    10,
    75,
    113,
    51,
    89,
    116,
]

RAW_PATHS = {
    10:
        V3 / "raw" / "infact_train_010.mp4",

    75:
        V3 / "raw" / "infact_train_075.mp4",

    113:
        V3 / "raw" / "infact_train_113.mp4",

    51:
        V3 / "raw" / "infact_train_051.mp4",

    89:
        V3 / "raw" / "infact_train_089.mp4",

    116:
        V3 / "raw" / "infact_train_116.mp4",
}


ANNOTATION_FPS = 25.0

TILE_W = 300
COLS = 5
MAX_TILES_PER_PAGE = 30


NS = {
    "m":
        "http://schemas.openxmlformats.org/"
        "spreadsheetml/2006/main"
}


def read_urls():

    result = {}

    with zipfile.ZipFile(
        XLSX
    ) as z:

        shared = []

        if (
            "xl/sharedStrings.xml"
            in z.namelist()
        ):

            root = ET.fromstring(
                z.read(
                    "xl/sharedStrings.xml"
                )
            )

            for si in root.findall(
                "m:si",
                NS
            ):

                value = "".join(
                    t.text or ""
                    for t in si.iter(
                        "{http://schemas.openxmlformats.org/"
                        "spreadsheetml/2006/main}t"
                    )
                )

                shared.append(
                    value
                )

        root = ET.fromstring(
            z.read(
                "xl/worksheets/sheet1.xml"
            )
        )

        def decode(cell):

            t = cell.attrib.get(
                "t"
            )

            v = cell.find(
                "m:v",
                NS
            )

            if v is None:

                inline = cell.find(
                    "m:is",
                    NS
                )

                if inline is None:
                    return ""

                return "".join(
                    x.text or ""
                    for x in inline.iter(
                        "{http://schemas.openxmlformats.org/"
                        "spreadsheetml/2006/main}t"
                    )
                )

            value = (
                v.text
                or ""
            )

            if t == "s":

                try:
                    return shared[
                        int(value)
                    ]

                except Exception:
                    return value

            return value

        for row in root.findall(
            ".//m:sheetData/m:row",
            NS
        ):

            values = [
                decode(cell).strip()
                for cell in row.findall(
                    "m:c",
                    NS
                )
            ]

            url = next(
                (
                    value
                    for value in values
                    if value.startswith(
                        "http"
                    )
                ),
                None
            )

            if url is None:
                continue

            indices = []

            for value in values:

                if re.fullmatch(
                    r"\d+",
                    value
                ):

                    n = int(
                        value
                    )

                    if (
                        1
                        <= n
                        <= 206
                    ):
                        indices.append(
                            n
                        )

            if indices:

                result[
                    indices[-1]
                ] = url

    return result


def parse_time_hint(url):

    if not url:
        return None

    parsed = urlparse(
        url
    )

    query = parse_qs(
        parsed.query
    )

    if "t" in query:

        value = (
            query["t"][0]
        )

        match = re.search(
            r"(\d+)",
            value
        )

        if match:
            return float(
                match.group(1)
            )

    match = re.search(
        r"[?&]t=(\d+)",
        url
    )

    if match:
        return float(
            match.group(1)
        )

    return None


def load_annotations():

    with ANNO.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    return {
        int(
            row["Video Index"]
        ):
            row
        for row in rows
    }


def read_frame(
    cap,
    sec
):

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        sec * 1000.0
    )

    ok, frame = cap.read()

    if not ok:
        return None

    return frame


def make_tile(
    frame,
    video_id,
    sec
):

    h, w = frame.shape[:2]

    target_h = max(
        1,
        int(
            h
            * TILE_W
            / w
        )
    )

    image = cv2.resize(
        frame,
        (
            TILE_W,
            target_h
        )
    )

    header = np.zeros(
        (
            48,
            TILE_W,
            3
        ),
        dtype=np.uint8
    )

    tile = np.vstack(
        [
            header,
            image
        ]
    )

    cv2.putText(
        tile,
        (
            f"InfAct TRAIN {video_id:03d} "
            f"t={sec:.1f}s"
        ),
        (
            6,
            30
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

    return tile


def save_pages(
    tiles,
    video_id,
    suffix
):

    outputs = []

    for page_index in range(
        0,
        len(tiles),
        MAX_TILES_PER_PAGE
    ):

        page_tiles = tiles[
            page_index:
            page_index
            +
            MAX_TILES_PER_PAGE
        ]

        max_h = max(
            tile.shape[0]
            for tile in page_tiles
        )

        rows = math.ceil(
            len(page_tiles)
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
            page_tiles
        ):

            row = (
                i // COLS
            )

            col = (
                i % COLS
            )

            y = (
                row
                * max_h
            )

            x = (
                col
                * TILE_W
            )

            sheet[
                y:
                y + tile.shape[0],
                x:
                x + tile.shape[1]
            ] = tile

        number = (
            page_index
            //
            MAX_TILES_PER_PAGE
            +
            1
        )

        output = (
            OUT
            / (
                f"infact_train_{video_id:03d}_"
                f"{suffix}_page{number}.jpg"
            )
        )

        cv2.imwrite(
            str(output),
            sheet
        )

        outputs.append(
            output
        )

    return outputs


def main():

    urls = read_urls()

    annotations = (
        load_annotations()
    )

    print("=" * 110)

    print(
        "STEP249B - DEVELOPMENT V4 SOURCE ALIGNMENT AUDIT"
    )

    print("=" * 110)

    print(
        "Candidate inference used: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print(
        "Annotation reference FPS:",
        ANNOTATION_FPS
    )

    for video_id in SELECTED:

        print()

        print(
            "-" * 110
        )

        path = RAW_PATHS[
            video_id
        ]

        if not path.exists():

            raise FileNotFoundError(
                path
            )

        annotation = (
            annotations[
                video_id
            ]
        )

        url = urls.get(
            video_id,
            ""
        )

        url_hint = (
            parse_time_hint(
                url
            )
        )

        p1 = int(
            annotation[
                "Posture 1 Class"
            ]
        )

        p1_start = int(
            annotation[
                "Posture 1 Start Frame"
            ]
        )

        p1_end = int(
            annotation[
                "Posture 1 End Frame"
            ]
        )

        p2_start = int(
            annotation[
                "Posture 2 Start Frame"
            ]
        )

        p2_end = int(
            annotation[
                "Posture 2 End Frame"
            ]
        )

        p3 = int(
            annotation[
                "Posture 3 Class"
            ]
        )

        p3_start = int(
            annotation[
                "Posture 3 Start Frame"
            ]
        )

        p3_end = int(
            annotation[
                "Posture 3 End Frame"
            ]
        )

        expected_duration = (
            p3_end
            -
            p1_start
        ) / ANNOTATION_FPS

        transition_start = (
            p2_start
            /
            ANNOTATION_FPS
        )

        transition_end = (
            p2_end
            /
            ANNOTATION_FPS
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
            frame_count
            /
            fps
            if fps > 0
            else 0.0
        )

        direction = (
            "SUPINE->PRONE"
            if (
                p1 == 0
                and p3 == 1
            )
            else
            "PRONE->SUPINE"
        )

        print(
            f"Video      : {video_id}"
        )

        print(
            f"Direction  : {direction}"
        )

        print(
            f"URL        : {url}"
        )

        print(
            f"URL t hint : "
            f"{url_hint if url_hint is not None else 'NONE'}"
        )

        print(
            f"Raw FPS    : {fps:.4f}"
        )

        print(
            f"Raw duration: {duration:.2f}s"
        )

        print(
            f"Expected annotation clip duration: "
            f"{expected_duration:.2f}s"
        )

        print(
            f"P1 frames  : "
            f"{p1_start}..{p1_end}"
        )

        print(
            f"Transition : "
            f"{p2_start}..{p2_end} "
            f"({transition_start:.2f}"
            f"..{transition_end:.2f}s "
            f"relative to clip)"
        )

        print(
            f"P3 frames  : "
            f"{p3_start}..{p3_end}"
        )

        # ------------------------------------------------------------
        # Coarse timeline
        # ------------------------------------------------------------

        if duration <= 60:

            step = 2.0

        else:

            step = 4.0

        times = np.arange(
            0.0,
            max(
                0.01,
                duration - 0.05
            ),
            step
        )

        coarse_tiles = []

        for sec in times:

            frame = read_frame(
                cap,
                float(sec)
            )

            if frame is None:
                continue

            coarse_tiles.append(
                make_tile(
                    frame,
                    video_id,
                    float(sec)
                )
            )

        coarse_outputs = save_pages(
            coarse_tiles,
            video_id,
            "coarse"
        )

        print(
            "Coarse timeline:"
        )

        for output in coarse_outputs:

            print(
                "  ",
                output
            )

        # ------------------------------------------------------------
        # Fine timeline around URL time hint, if available
        # ------------------------------------------------------------

        if url_hint is not None:

            fine_start = max(
                0.0,
                url_hint - 5.0
            )

            fine_end = min(
                duration,
                url_hint
                +
                expected_duration
                +
                8.0
            )

            fine_times = np.arange(
                fine_start,
                fine_end,
                1.0
            )

            fine_tiles = []

            for sec in fine_times:

                frame = read_frame(
                    cap,
                    float(sec)
                )

                if frame is None:
                    continue

                fine_tiles.append(
                    make_tile(
                        frame,
                        video_id,
                        float(sec)
                    )
                )

            fine_outputs = save_pages(
                fine_tiles,
                video_id,
                "urlhint_fine"
            )

            print(
                "Fine URL-hint timeline:"
            )

            for output in fine_outputs:

                print(
                    "  ",
                    output
                )

        cap.release()

    print()

    print("=" * 110)

    print(
        "STEP249B COMPLETE"
    )

    print("=" * 110)

    print(
        "Candidate inference used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct REST consumed: FALSE"
    )


if __name__ == "__main__":
    main()
