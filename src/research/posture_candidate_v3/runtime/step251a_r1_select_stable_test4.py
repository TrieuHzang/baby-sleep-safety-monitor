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

OUT = (
    TEST4
    / "evidence"
    / "step251a_r1_stable_selection"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

LOCK_DIR.mkdir(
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

FREEZE_LOCK = (
    V3
    / "evidence"
    / "step250e_freeze_candidate_v3_1"
    / "CANDIDATE_V3_1_FREEZE_LOCK.json"
)

OLD_PRELOCK = (
    LOCK_DIR
    / "TEST4_SELECTION_PRELOCK.json"
)


EXPECTED_MODEL_SHA = (
    "91d1f1907c7636405dad04f12b1e8356"
    "629441a21ffabb46c9629ddec4aae828"
)

MIN_STABLE_FRAMES = 60

SAFE_REQUIRED = 2
PRONE_REQUIRED = 2


# Development V4 YouTube sources.
FORBIDDEN_DEVELOPMENT_SOURCES = {
    "_-XnmNIppqQ",
    "c04_0Xy1Vuc",
    "ti_Un73YdIA",
    "fkldlTdGAac",
    "O7Qx9vSMyQs",
    "r4Sjg7I3SvU",
}


# Fresh TEST3 sources.
FORBIDDEN_TEST3_SOURCES = {
    "n5V2W1KZRqI",
    "swcJmDX1bVM",
    "AA9kYMKFN1I",
}


FORBIDDEN_SOURCES = (
    FORBIDDEN_DEVELOPMENT_SOURCES
    |
    FORBIDDEN_TEST3_SOURCES
)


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

            h.update(block)

    return h.hexdigest()


def require(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            path
        )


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

                value = "".join(
                    x.text or ""
                    for x in si.iter(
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
                decode(c).strip()
                for c in row.findall(
                    "m:c",
                    NS
                )
            ]

            url = next(
                (
                    x
                    for x in values
                    if x.startswith(
                        "http"
                    )
                ),
                None
            )

            if not url:
                continue

            ids = []

            for value in values:

                if re.fullmatch(
                    r"\d+",
                    value
                ):

                    n = int(value)

                    if 1 <= n <= 206:
                        ids.append(n)

            if ids:

                mapping[
                    ids[-1]
                ] = url

    return mapping


def check_source(url):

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

    return (
        True,
        proc.stdout
        .strip()
        .splitlines()[0]
    )


def main():

    print("=" * 120)

    print(
        "STEP251A-R1 - FRESH TEST4 STABLE-STATE SELECTION"
    )

    print("=" * 120)

    print(
        "Candidate inference performed: FALSE"
    )

    print(
        "InfAct REST inference performed: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print()

    for path in [
        ANNO,
        REST,
        XLSX,
        YTDLP,
        CANDIDATE_MODEL,
        FREEZE_LOCK,
        OLD_PRELOCK,
    ]:

        require(path)

    # -----------------------------------------------------------------
    # Frozen model identity
    # -----------------------------------------------------------------

    model_sha = sha256(
        CANDIDATE_MODEL
    )

    if (
        model_sha
        !=
        EXPECTED_MODEL_SHA
    ):

        raise RuntimeError(
            "Frozen Candidate V3.1 SHA mismatch."
        )

    freeze = json.loads(
        FREEZE_LOCK.read_text(
            encoding="utf-8"
        )
    )

    if (
        freeze[
            "status"
        ]
        !=
        "FROZEN_FOR_FRESH_TEST4"
    ):

        raise RuntimeError(
            "Candidate is not frozen."
        )

    old = json.loads(
        OLD_PRELOCK.read_text(
            encoding="utf-8"
        )
    )

    if (
        old[
            "status"
        ]
        !=
        "INSUFFICIENT"
    ):

        raise RuntimeError(
            "Original TEST4 prelock was not INSUFFICIENT."
        )

    print(
        "Frozen candidate preflight: PASS"
    )

    print(
        "Original TEST4 selection:",
        old[
            "status"
        ]
    )

    # -----------------------------------------------------------------
    # REST IDs
    # -----------------------------------------------------------------

    rest = np.load(
        REST,
        allow_pickle=True
    )

    if rest.ndim == 1:

        rest_values = rest

    else:

        rest_values = rest[
            :,
            0
        ]

    rest_ids = {
        int(x)
        for x in rest_values
    }

    print(
        "REST IDs:",
        len(
            rest_ids
        )
    )

    urls = read_urls()

    with ANNO.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    # -----------------------------------------------------------------
    # Build candidate stable segments
    # -----------------------------------------------------------------

    candidates = []

    availability_cache = {}

    for row in rows:

        video_id = int(
            row[
                "Video Index"
            ]
        )

        if video_id not in rest_ids:
            continue

        url = urls.get(
            video_id,
            ""
        )

        if not url:
            continue

        if url not in availability_cache:

            availability_cache[
                url
            ] = check_source(
                url
            )

        (
            available,
            source_id
        ) = availability_cache[
            url
        ]

        if not available:
            continue

        if (
            source_id
            in
            FORBIDDEN_SOURCES
        ):
            continue

        # Stable P1 and P3 only.
        segment_defs = [
            (
                "P1",
                int(
                    row[
                        "Posture 1 Class"
                    ]
                ),
                int(
                    row[
                        "Posture 1 Start Frame"
                    ]
                ),
                int(
                    row[
                        "Posture 1 End Frame"
                    ]
                ),
            ),

            (
                "P3",
                int(
                    row[
                        "Posture 3 Class"
                    ]
                ),
                int(
                    row[
                        "Posture 3 Start Frame"
                    ]
                ),
                int(
                    row[
                        "Posture 3 End Frame"
                    ]
                ),
            ),
        ]

        # One best segment per class per video.
        per_label = {}

        for (
            segment_name,
            posture_class,
            start,
            end
        ) in segment_defs:

            if posture_class not in (
                0,
                1
            ):
                continue

            frames = (
                end
                -
                start
                +
                1
            )

            if (
                frames
                <
                MIN_STABLE_FRAMES
            ):
                continue

            label = (
                "SAFE"
                if posture_class == 0
                else "PRONE"
            )

            item = {
                "video_index":
                    video_id,

                "label":
                    label,

                "posture_class":
                    posture_class,

                "annotation_segment":
                    segment_name,

                "start_frame":
                    start,

                "end_frame":
                    end,

                "stable_frames":
                    frames,

                "setting":
                    row.get(
                        "Setting",
                        ""
                    ),

                "url":
                    url,

                "source_id":
                    source_id,
            }

            previous = per_label.get(
                label
            )

            if (
                previous is None
                or
                item[
                    "stable_frames"
                ]
                >
                previous[
                    "stable_frames"
                ]
            ):

                per_label[
                    label
                ] = item

        candidates.extend(
            per_label.values()
        )

    safe = sorted(
        [
            x
            for x in candidates
            if x[
                "label"
            ]
            ==
            "SAFE"
        ],
        key=lambda x:
            x[
                "video_index"
            ]
    )

    prone = sorted(
        [
            x
            for x in candidates
            if x[
                "label"
            ]
            ==
            "PRONE"
        ],
        key=lambda x:
            x[
                "video_index"
            ]
    )

    print()
    print("=" * 120)

    print(
        "ELIGIBLE SAFE STABLE SEGMENTS"
    )

    print("=" * 120)

    for x in safe:

        print(
            f"vid={x['video_index']:3d} "
            f"{x['annotation_segment']} "
            f"frames={x['stable_frames']:3d} "
            f"setting={x['setting']:12s} "
            f"source={x['source_id']}"
        )

    print()
    print("=" * 120)

    print(
        "ELIGIBLE PRONE STABLE SEGMENTS"
    )

    print("=" * 120)

    for x in prone:

        print(
            f"vid={x['video_index']:3d} "
            f"{x['annotation_segment']} "
            f"frames={x['stable_frames']:3d} "
            f"setting={x['setting']:12s} "
            f"source={x['source_id']}"
        )

    # -----------------------------------------------------------------
    # Find deterministic 2 SAFE + 2 PRONE combination.
    # -----------------------------------------------------------------

    valid_combos = []

    for safe_pair in combinations(
        safe,
        SAFE_REQUIRED
    ):

        for prone_pair in combinations(
            prone,
            PRONE_REQUIRED
        ):

            combo = list(
                safe_pair
                +
                prone_pair
            )

            video_ids = [
                x[
                    "video_index"
                ]
                for x in combo
            ]

            source_ids = [
                x[
                    "source_id"
                ]
                for x in combo
            ]

            if (
                len(
                    set(
                        video_ids
                    )
                )
                != 4
            ):
                continue

            if (
                len(
                    set(
                        source_ids
                    )
                )
                != 4
            ):
                continue

            valid_combos.append(
                combo
            )

    if valid_combos:

        valid_combos.sort(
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

        selected = (
            valid_combos[0]
        )

        selected.sort(
            key=lambda x:
                (
                    x[
                        "label"
                    ],
                    x[
                        "video_index"
                    ]
                )
        )

        status = (
            "PRELOCKED_STABLE_STATE_TEST4"
        )

    else:

        selected = []

        status = (
            "INSUFFICIENT_STABLE_STATE_TEST4"
        )

    print()
    print("=" * 120)

    print(
        "FRESH TEST4 R1 SELECTED"
    )

    print("=" * 120)

    for x in selected:

        print(
            f"GT={x['label']:5s} "
            f"vid={x['video_index']:3d} "
            f"{x['annotation_segment']} "
            f"frames={x['stable_frames']:3d} "
            f"source={x['source_id']} "
            f"URL={x['url']}"
        )

    print()

    print(
        "SELECTION STATUS:",
        status
    )

    # -----------------------------------------------------------------
    # Amendment lock
    # -----------------------------------------------------------------

    amendment = {
        "step":
            "STEP251A_R1",

        "status":
            status,

        "supersedes":
            str(
                OLD_PRELOCK
            ),

        "reason":
            (
                "Original transition-pair TEST4 policy "
                "was infeasible on available InfAct REST. "
                "Policy changed before any Candidate V3.1 "
                "inference to independent stable-state "
                "binary evaluation."
            ),

        "test":
            "FRESH_TEST4",

        "candidate":
            (
                "POSTURE_DIRECT_TEMPORAL_"
                "BODY8_V3_1"
            ),

        "candidate_sha256":
            model_sha,

        "source_split":
            "InfAct official REST",

        "task":
            "Stable-state SAFE vs PRONE",

        "selection_policy": {
            "safe_videos":
                SAFE_REQUIRED,

            "prone_videos":
                PRONE_REQUIRED,

            "total_videos":
                SAFE_REQUIRED
                +
                PRONE_REQUIRED,

            "minimum_stable_frames":
                MIN_STABLE_FRAMES,

            "one_selected_segment_per_video":
                True,

            "distinct_video":
                True,

            "distinct_youtube_source":
                True,

            "development_sources_excluded":
                True,

            "fresh_test3_sources_excluded":
                True,

            "deterministic_rule":
                (
                    "Lexicographically lowest video-index "
                    "combination satisfying all criteria."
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

        "infact_rest_inference_used":
            False,

        "mutation_policy":
            (
                "After first Candidate V3.1 inference "
                "on selected TEST4 raw data, membership, "
                "ground truth and evaluation policy "
                "may not be changed."
            ),

        "next_action":
            (
                "STEP251B_DOWNLOAD_RAW"
                if selected
                else
                "STOP_AND_USE_NON_INFACT_FRESH_SOURCE"
            ),
    }

    output = (
        LOCK_DIR
        /
        "TEST4_SELECTION_AMENDMENT_01.json"
    )

    output.write_text(
        json.dumps(
            amendment,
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
        /
        "TEST4_SELECTION_AMENDMENT_01_SHA256.txt"
    ).write_text(
        (
            f"{output_sha}  "
            f"{output}\n"
        ),
        encoding="utf-8"
    )

    print(
        "AMENDMENT:",
        output
    )

    print(
        "SHA256:",
        output_sha
    )

    print()

    print(
        "Candidate inference performed: FALSE"
    )

    print(
        "InfAct REST inference used: FALSE"
    )

    print(
        "NEXT ACTION:",
        amendment[
            "next_action"
        ]
    )


if __name__ == "__main__":
    main()
