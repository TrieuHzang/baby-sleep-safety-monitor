#!/usr/bin/env python3

from pathlib import Path
from itertools import combinations
import csv
import hashlib
import json
import re
import subprocess
import zipfile
import xml.etree.ElementTree as ET

import numpy as np


V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

INFACT = Path(
    "/home/pi4/posture_candidate_v2/fresh_test3/"
    "source/InfAct/InfAct"
)

TEST4 = (
    V3
    / "fresh_test4"
)

LOCK_DIR = (
    TEST4
    / "locks"
)

EVIDENCE = (
    TEST4
    / "evidence"
)

LOCK_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EVIDENCE.mkdir(
    parents=True,
    exist_ok=True
)


ANNO = (
    INFACT
    / "InfAct_anno.csv"
)

REST = (
    INFACT
    / "InfAct_images_dataset"
    / "rest_videos.npy"
)

XLSX = (
    INFACT
    / "YouTube_Link_InfAct.xlsx"
)

YTDLP = Path(
    "/home/pi4/baby_monitor_venvs/"
    "data_tools/bin/yt-dlp"
)

CANDIDATE_MODEL = (
    V3
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v3_1.joblib"
)

CANDIDATE_FREEZE_LOCK = (
    V3
    / "evidence"
    / "step250e_freeze_candidate_v3_1"
    / "CANDIDATE_V3_1_FREEZE_LOCK.json"
)


EXPECTED_CANDIDATE_SHA = (
    "91d1f1907c7636405dad04f12b1e8356"
    "629441a21ffabb46c9629ddec4aae828"
)

MIN_STABLE_FRAMES = 60

REQUIRED_PER_DIRECTION = 2


# Sources already used in Development V4.
FORBIDDEN_SOURCE_IDS = {
    "_-XnmNIppqQ",
    "c04_0Xy1Vuc",
    "ti_Un73YdIA",
    "fkldlTdGAac",
    "O7Qx9vSMyQs",
    "r4Sjg7I3SvU",
}


NS = {
    "m":
        "http://schemas.openxmlformats.org/"
        "spreadsheetml/2006/main"
}


def sha256(path: Path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(
                block
            )

    return h.hexdigest()


def require(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            path
        )


def load_rest_ids():

    data = np.load(
        REST,
        allow_pickle=True
    )

    print(
        "REST array shape:",
        data.shape
    )

    if data.ndim == 1:

        values = data

    else:

        values = data[:, 0]

    ids = set()

    for value in values:

        try:

            ids.add(
                int(value)
            )

        except Exception:
            continue

    return ids


def read_urls():

    mapping = {}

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

                text = "".join(
                    x.text or ""
                    for x in si.iter(
                        "{http://schemas.openxmlformats.org/"
                        "spreadsheetml/2006/main}t"
                    )
                )

                shared.append(
                    text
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

            if not url:
                continue

            indices = []

            for value in values:

                if re.fullmatch(
                    r"\d+",
                    value
                ):

                    number = int(
                        value
                    )

                    if (
                        1
                        <= number
                        <= 206
                    ):
                        indices.append(
                            number
                        )

            if indices:

                mapping[
                    indices[-1]
                ] = url

    return mapping


def source_available(
    url
):

    try:

        proc = subprocess.run(
            [
                str(YTDLP),
                "--simulate",
                "--quiet",
                "--no-warnings",
                "--no-playlist",
                "--print",
                "%(id)s",
                url,
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )

    except subprocess.TimeoutExpired:

        return (
            False,
            None
        )

    if (
        proc.returncode != 0
        or
        not proc.stdout.strip()
    ):

        return (
            False,
            None
        )

    source_id = (
        proc.stdout
        .strip()
        .splitlines()[0]
    )

    return (
        True,
        source_id
    )


def choose_balanced_set(
    eligible
):

    supine_to_prone = [
        x
        for x in eligible
        if x[
            "direction"
        ]
        ==
        "SUPINE_TO_PRONE"
    ]

    prone_to_supine = [
        x
        for x in eligible
        if x[
            "direction"
        ]
        ==
        "PRONE_TO_SUPINE"
    ]

    possible = []

    for a in combinations(
        supine_to_prone,
        REQUIRED_PER_DIRECTION
    ):

        for b in combinations(
            prone_to_supine,
            REQUIRED_PER_DIRECTION
        ):

            combo = list(
                a + b
            )

            sources = [
                x[
                    "source_id"
                ]
                for x in combo
            ]

            if (
                len(
                    set(
                        sources
                    )
                )
                !=
                len(
                    sources
                )
            ):
                continue

            possible.append(
                combo
            )

    if not possible:
        return []

    # Deterministic:
    # lexicographically lowest sorted video-index set.
    possible.sort(
        key=lambda combo:
            tuple(
                sorted(
                    x[
                        "video_index"
                    ]
                    for x in combo
                )
            )
    )

    selected = possible[0]

    selected.sort(
        key=lambda x:
            x[
                "video_index"
            ]
    )

    return selected


def main():

    print("=" * 118)

    print(
        "STEP251A - FRESH TEST4 PRELOCK SELECTION"
    )

    print("=" * 118)

    print(
        "Candidate inference performed: FALSE"
    )

    print(
        "Fresh TEST2 used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST inference used: FALSE"
    )

    print()

    for path in [
        ANNO,
        REST,
        XLSX,
        YTDLP,
        CANDIDATE_MODEL,
        CANDIDATE_FREEZE_LOCK,
    ]:

        require(
            path
        )

    # -----------------------------------------------------------------
    # Candidate identity
    # -----------------------------------------------------------------

    candidate_sha = sha256(
        CANDIDATE_MODEL
    )

    if (
        candidate_sha
        !=
        EXPECTED_CANDIDATE_SHA
    ):

        raise RuntimeError(
            "\nFROZEN CANDIDATE SHA MISMATCH\n"
            f"Expected: {EXPECTED_CANDIDATE_SHA}\n"
            f"Actual  : {candidate_sha}"
        )

    freeze_lock = json.loads(
        CANDIDATE_FREEZE_LOCK.read_text(
            encoding="utf-8"
        )
    )

    if (
        freeze_lock[
            "status"
        ]
        !=
        "FROZEN_FOR_FRESH_TEST4"
    ):

        raise RuntimeError(
            "Candidate V3.1 is not frozen for TEST4."
        )

    print(
        "Candidate SHA256:",
        candidate_sha
    )

    print(
        "Candidate freeze preflight: PASS"
    )

    # -----------------------------------------------------------------
    # Official REST membership
    # -----------------------------------------------------------------

    rest_ids = load_rest_ids()

    print(
        "REST video IDs:",
        len(
            rest_ids
        )
    )

    urls = read_urls()

    with ANNO.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        annotation_rows = list(
            csv.DictReader(f)
        )

    eligible = []

    print()
    print(
        "Checking REST candidates..."
    )

    for row in annotation_rows:

        video_id = int(
            row[
                "Video Index"
            ]
        )

        if video_id not in rest_ids:
            continue

        p1 = int(
            row[
                "Posture 1 Class"
            ]
        )

        p3 = int(
            row[
                "Posture 3 Class"
            ]
        )

        # Fresh TEST4 only evaluates
        # exact SUPINE <-> PRONE transitions.
        if {
            p1,
            p3
        } != {
            0,
            1
        }:
            continue

        p1_start = int(
            row[
                "Posture 1 Start Frame"
            ]
        )

        p1_end = int(
            row[
                "Posture 1 End Frame"
            ]
        )

        p2_start = int(
            row[
                "Posture 2 Start Frame"
            ]
        )

        p2_end = int(
            row[
                "Posture 2 End Frame"
            ]
        )

        p3_start = int(
            row[
                "Posture 3 Start Frame"
            ]
        )

        p3_end = int(
            row[
                "Posture 3 End Frame"
            ]
        )

        p1_frames = (
            p1_end
            -
            p1_start
            +
            1
        )

        p3_frames = (
            p3_end
            -
            p3_start
            +
            1
        )

        if (
            p1_frames
            <
            MIN_STABLE_FRAMES
            or
            p3_frames
            <
            MIN_STABLE_FRAMES
        ):
            continue

        url = urls.get(
            video_id,
            ""
        )

        if not url:
            continue

        available, source_id = (
            source_available(
                url
            )
        )

        if not available:
            continue

        if (
            source_id
            in
            FORBIDDEN_SOURCE_IDS
        ):
            continue

        direction = (
            "SUPINE_TO_PRONE"
            if p1 == 0
            else
            "PRONE_TO_SUPINE"
        )

        eligible.append({
            "video_index":
                video_id,

            "direction":
                direction,

            "posture1_class":
                p1,

            "posture1_start_frame":
                p1_start,

            "posture1_end_frame":
                p1_end,

            "posture1_frames":
                p1_frames,

            "transition_start_frame":
                p2_start,

            "transition_end_frame":
                p2_end,

            "posture3_class":
                p3,

            "posture3_start_frame":
                p3_start,

            "posture3_end_frame":
                p3_end,

            "posture3_frames":
                p3_frames,

            "setting":
                row.get(
                    "Setting",
                    ""
                ),

            "url":
                url,

            "source_id":
                source_id,
        })

    eligible.sort(
        key=lambda x:
            x[
                "video_index"
            ]
    )

    print()
    print("=" * 118)

    print(
        "ELIGIBLE AVAILABLE REST VIDEOS"
    )

    print("=" * 118)

    for item in eligible:

        print(
            f"vid={item['video_index']:3d} "
            f"{item['direction']:16s} "
            f"P1={item['posture1_frames']:3d} "
            f"P3={item['posture3_frames']:3d} "
            f"setting={item['setting']:12s} "
            f"source={item['source_id']}"
        )

    selected = choose_balanced_set(
        eligible
    )

    status = (
        "PRELOCKED"
        if len(selected) == 4
        else
        "INSUFFICIENT"
    )

    print()
    print("=" * 118)

    print(
        "FRESH TEST4 SELECTED"
    )

    print("=" * 118)

    if selected:

        for item in selected:

            print(
                f"vid={item['video_index']:3d} "
                f"{item['direction']:16s} "
                f"source={item['source_id']} "
                f"URL={item['url']}"
            )

    else:

        print(
            "No valid 2+2 distinct-source combination."
        )

    print()

    print(
        "SELECTION STATUS:",
        status
    )

    # -----------------------------------------------------------------
    # PRELOCK
    # -----------------------------------------------------------------

    prelock = {
        "step":
            "STEP251A",

        "status":
            status,

        "test":
            "FRESH_TEST4",

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1",

        "candidate_model":
            str(
                CANDIDATE_MODEL
            ),

        "candidate_model_sha256":
            candidate_sha,

        "source_split":
            "InfAct official REST",

        "selection_rule": {
            "task":
                "binary SUPINE vs PRONE",

            "required_videos":
                4,

            "required_per_direction":
                2,

            "min_stable_frames":
                MIN_STABLE_FRAMES,

            "distinct_youtube_source":
                True,

            "exclude_development_v4_source_ids":
                sorted(
                    FORBIDDEN_SOURCE_IDS
                ),

            "deterministic_choice":
                (
                    "Lexicographically lowest video-index "
                    "2+2 combination satisfying all rules."
                ),
        },

        "selected":
            selected,

        "candidate_inference_performed":
            False,

        "fresh_test2_used":
            False,

        "fresh_test3_rerun":
            False,

        "infact_test_used":
            False,

        "infact_rest_used_for_inference":
            False,

        "mutation_policy":
            (
                "TEST4 membership may not be changed after "
                "Candidate V3.1 inference. Any Candidate V3.1 "
                "inference on selected TEST4 raw data consumes "
                "Fresh TEST4."
            ),

        "next_action":
            (
                "DOWNLOAD_AND_RAW_HASH_LOCK"
                if status == "PRELOCKED"
                else
                "STOP_AND_REVIEW_SELECTION_POLICY"
            ),
    }

    output = (
        LOCK_DIR
        / "TEST4_SELECTION_PRELOCK.json"
    )

    output.write_text(
        json.dumps(
            prelock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    output_sha = sha256(
        output
    )

    (
        LOCK_DIR
        / "TEST4_SELECTION_PRELOCK_SHA256.txt"
    ).write_text(
        (
            f"{output_sha}  "
            f"{output}\n"
        ),
        encoding="utf-8"
    )

    print(
        "PRELOCK:",
        output
    )

    print(
        "PRELOCK SHA256:",
        output_sha
    )

    print()

    print(
        "Candidate inference performed: FALSE"
    )

    print(
        "InfAct REST used for inference: FALSE"
    )

    print(
        "NEXT ACTION:",
        prelock[
            "next_action"
        ]
    )


if __name__ == "__main__":
    main()
