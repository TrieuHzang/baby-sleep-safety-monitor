#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import re
import subprocess
import zipfile
import xml.etree.ElementTree as ET

import numpy as np


TEST3 = Path(
    "/home/pi4/posture_candidate_v2/fresh_test3"
)

ROOT = (
    TEST3
    / "source"
    / "InfAct"
    / "InfAct"
)

YTDLP = Path(
    "/home/pi4/baby_monitor_venvs/data_tools/bin/yt-dlp"
)

OUT = (
    TEST3
    / "evidence"
    / "step246d_replacement_audit"
)

XLSX = (
    ROOT
    / "YouTube_Link_InfAct.xlsx"
)

ANNO = (
    ROOT
    / "InfAct_anno.csv"
)

TEST_NPY = (
    ROOT
    / "InfAct_images_dataset"
    / "test_videos.npy"
)

MIN_STABLE_FRAMES = 60

# Historical selection:
ORIGINAL_SELECTION = [39, 40, 70]

# Already proven unavailable before model inference.
UNAVAILABLE_ORIGINAL = {39, 70}

# Keep this one.
FIXED_AVAILABLE = 40


# ---------------------------------------------------------------------
# Read URL table directly from XLSX
# ---------------------------------------------------------------------

NS = {
    "m":
    "http://schemas.openxmlformats.org/"
    "spreadsheetml/2006/main"
}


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

            cell_type = (
                cell.attrib.get("t")
            )

            value_node = (
                cell.find(
                    "m:v",
                    NS
                )
            )

            if value_node is None:

                inline = (
                    cell.find(
                        "m:is",
                        NS
                    )
                )

                if inline is None:
                    return ""

                return "".join(
                    t.text or ""
                    for t in inline.iter(
                        "{http://schemas.openxmlformats.org/"
                        "spreadsheetml/2006/main}t"
                    )
                )

            value = (
                value_node.text
                or ""
            )

            if cell_type == "s":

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
                for cell
                in row.findall(
                    "m:c",
                    NS
                )
            ]

            url = next(
                (
                    v
                    for v in values
                    if v.startswith(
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

                # There should be one dataset index
                # in a normal row.
                mapping[
                    indices[-1]
                ] = url

    return mapping


# ---------------------------------------------------------------------
# Annotation candidates
# ---------------------------------------------------------------------

test_array = np.load(
    TEST_NPY,
    allow_pickle=True
)

official_test_ids = {
    int(x)
    for x
    in test_array[:, 0]
}


with ANNO.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    annotation_rows = list(
        csv.DictReader(f)
    )


urls = read_urls()


candidates = []

for row in annotation_rows:

    vid = int(
        row[
            "Video Index"
        ]
    )

    if vid not in official_test_ids:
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

    # Must be exactly Supine/Prone pair.
    if {p1, p3} != {0, 1}:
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

    p1_len = (
        p1_end
        -
        p1_start
        +
        1
    )

    p3_len = (
        p3_end
        -
        p3_start
        +
        1
    )

    if (
        p1_len
        < MIN_STABLE_FRAMES
        or
        p3_len
        < MIN_STABLE_FRAMES
    ):
        continue

    candidates.append({
        "video_index":
            vid,

        "p1_class":
            p1,

        "p1_start":
            p1_start,

        "p1_end":
            p1_end,

        "p1_frames":
            p1_len,

        "p3_class":
            p3,

        "p3_start":
            p3_start,

        "p3_end":
            p3_end,

        "p3_frames":
            p3_len,

        "setting":
            row["Setting"],

        "url":
            urls.get(
                vid,
                ""
            )
    })


candidates.sort(
    key=lambda x:
        x["video_index"]
)


# ---------------------------------------------------------------------
# Probe source availability only.
# NO candidate model is involved.
# ---------------------------------------------------------------------

for item in candidates:

    url = item[
        "url"
    ]

    if not url:

        item[
            "availability"
        ] = "NO_URL"

        item[
            "source_id"
        ] = ""

        continue

    cmd = [
        str(YTDLP),
        "--simulate",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "--print",
        "%(id)s",
        url
    ]

    try:

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120
        )

        if (
            result.returncode == 0
            and
            result.stdout.strip()
        ):

            item[
                "availability"
            ] = "AVAILABLE"

            item[
                "source_id"
            ] = (
                result.stdout
                .strip()
                .splitlines()[0]
            )

        else:

            item[
                "availability"
            ] = "UNAVAILABLE"

            item[
                "source_id"
            ] = ""

    except subprocess.TimeoutExpired:

        item[
            "availability"
        ] = "PROBE_TIMEOUT"

        item[
            "source_id"
        ] = ""


# ---------------------------------------------------------------------
# Deterministic replacement selection
# ---------------------------------------------------------------------

selected = []

# Keep video 40.
vid40 = next(
    (
        x
        for x in candidates
        if x[
            "video_index"
        ] == FIXED_AVAILABLE
    ),
    None
)

if vid40 is None:
    raise RuntimeError(
        "Video 40 missing from eligible candidates."
    )

selected.append(
    vid40
)


used_urls = {
    vid40[
        "url"
    ]
}

used_source_ids = set()

if vid40.get(
    "source_id"
):
    used_source_ids.add(
        vid40[
            "source_id"
        ]
    )


for item in candidates:

    vid = item[
        "video_index"
    ]

    if vid in ORIGINAL_SELECTION:
        continue

    if (
        item[
            "availability"
        ]
        != "AVAILABLE"
    ):
        continue

    if (
        item[
            "url"
        ]
        in used_urls
    ):
        continue

    sid = item.get(
        "source_id",
        ""
    )

    if (
        sid
        and
        sid in used_source_ids
    ):
        continue

    selected.append(
        item
    )

    used_urls.add(
        item[
            "url"
        ]
    )

    if sid:
        used_source_ids.add(
            sid
        )

    if len(selected) == 3:
        break


# ---------------------------------------------------------------------
# Save evidence
# ---------------------------------------------------------------------

csv_path = (
    OUT
    / "availability_audit.csv"
)

fields = [
    "video_index",
    "p1_class",
    "p1_start",
    "p1_end",
    "p1_frames",
    "p3_class",
    "p3_start",
    "p3_end",
    "p3_frames",
    "setting",
    "url",
    "availability",
    "source_id",
]

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fields
    )

    writer.writeheader()

    writer.writerows(
        candidates
    )


draft = {
    "step":
        "STEP246D_R1",

    "status":
        (
            "REPLACEMENT_SELECTION_DRAFT_"
            "BEFORE_INFERENCE"
        ),

    "reason":
        (
            "Original InfAct video 39 and video 70 "
            "were unavailable from their recorded source URLs."
        ),

    "selection_rule":
        (
            "Keep video 40. Replacements are the lowest "
            "Video Index official-test SUPINE/PRONE videos "
            "with both stable segments >=60 annotation frames, "
            "currently available source, and distinct source URL."
        ),

    "original_selection":
        ORIGINAL_SELECTION,

    "unavailable_original":
        sorted(
            UNAVAILABLE_ORIGINAL
        ),

    "selected_after_availability_audit":
        [
            {
                k: item[k]
                for k in fields
            }
            for item in selected
        ],

    "candidate_v2_inference_performed":
        False,

    "fresh_test2_used":
        False
}

draft_path = (
    OUT
    / "TEST3_SELECTION_AMENDMENT_01_DRAFT.json"
)

draft_path.write_text(
    json.dumps(
        draft,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ---------------------------------------------------------------------
# Terminal output
# ---------------------------------------------------------------------

print("=" * 120)
print(
    "STEP246D-R1 - SOURCE AVAILABILITY AUDIT"
)
print("=" * 120)

print()
print(
    "Class mapping:"
)
print(
    "0=SUPINE / SAFE"
)
print(
    "1=PRONE"
)

print()
print(
    "Eligible official-test SUPINE<->PRONE videos "
    f"with >= {MIN_STABLE_FRAMES} frames per stable segment:"
)

print()

for item in candidates:

    print(
        f"vid={item['video_index']:3d} "
        f"P1={item['p1_class']} "
        f"len={item['p1_frames']:3d} "
        f"P3={item['p3_class']} "
        f"len={item['p3_frames']:3d} "
        f"{item['availability']:12s} "
        f"source={item['source_id']}"
    )


print()
print("=" * 120)
print(
    "DETERMINISTIC TEST3 SELECTION"
)
print("=" * 120)

for item in selected:

    print(
        f"vid={item['video_index']:3d} "
        f"URL={item['url']}"
    )


if len(selected) < 3:

    print()
    print(
        "STATUS: INSUFFICIENT AVAILABLE SOURCES"
    )

else:

    print()
    print(
        "STATUS: THREE SOURCES AVAILABLE"
    )


print()
print(
    "Candidate V2 inference performed: FALSE"
)

print(
    "Fresh TEST2 used: FALSE"
)

print()
print(
    "AUDIT CSV:",
    csv_path
)

print(
    "DRAFT:",
    draft_path
)
