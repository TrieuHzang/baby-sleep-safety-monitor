#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import csv
import json
import re
import subprocess
import zipfile
import xml.etree.ElementTree as ET

import numpy as np


V3 = Path("/home/pi4/posture_candidate_v3")

INFACT = Path(
    "/home/pi4/posture_candidate_v2/fresh_test3/"
    "source/InfAct/InfAct"
)

ANNO = INFACT / "InfAct_anno.csv"

TRAIN = (
    INFACT
    / "InfAct_images_dataset"
    / "train_videos.npy"
)

XLSX = (
    INFACT
    / "YouTube_Link_InfAct.xlsx"
)

YTDLP = Path(
    "/home/pi4/baby_monitor_venvs/"
    "data_tools/bin/yt-dlp"
)

OUT = (
    V3
    / "evidence"
    / "step249a_train_selection"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

MIN_FRAMES = 60

FORBIDDEN_IDS = {
    40, 76, 78
}

NS = {
    "m":
    "http://schemas.openxmlformats.org/"
    "spreadsheetml/2006/main"
}


def read_urls():

    mapping = {}

    with zipfile.ZipFile(XLSX) as z:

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

                shared.append(text)

        root = ET.fromstring(
            z.read(
                "xl/worksheets/sheet1.xml"
            )
        )

        def decode(cell):

            t = cell.attrib.get("t")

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

            value = v.text or ""

            if t == "s":
                return shared[
                    int(value)
                ]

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
                    v for v in values
                    if v.startswith("http")
                ),
                None
            )

            if not url:
                continue

            nums = [
                int(v)
                for v in values
                if re.fullmatch(
                    r"\d+",
                    v
                )
                and
                1 <= int(v) <= 206
            ]

            if nums:
                mapping[
                    nums[-1]
                ] = url

    return mapping


train = np.load(
    TRAIN,
    allow_pickle=True
)

train_ids = {
    int(x)
    for x in train[:, 0]
}

urls = read_urls()

with ANNO.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    rows = list(
        csv.DictReader(f)
    )


eligible = []

for r in rows:

    vid = int(
        r["Video Index"]
    )

    if (
        vid not in train_ids
        or
        vid in FORBIDDEN_IDS
    ):
        continue

    p1 = int(
        r["Posture 1 Class"]
    )

    p3 = int(
        r["Posture 3 Class"]
    )

    if {
        p1,
        p3
    } != {
        0,
        1
    }:
        continue

    p1s = int(
        r["Posture 1 Start Frame"]
    )

    p1e = int(
        r["Posture 1 End Frame"]
    )

    p3s = int(
        r["Posture 3 Start Frame"]
    )

    p3e = int(
        r["Posture 3 End Frame"]
    )

    len1 = p1e - p1s + 1
    len3 = p3e - p3s + 1

    if (
        len1 < MIN_FRAMES
        or
        len3 < MIN_FRAMES
    ):
        continue

    url = urls.get(
        vid,
        ""
    )

    if not url:
        continue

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
            timeout=90
        )

        if (
            proc.returncode != 0
            or
            not proc.stdout.strip()
        ):
            continue

        source_id = (
            proc.stdout
            .strip()
            .splitlines()[0]
        )

    except subprocess.TimeoutExpired:
        continue

    eligible.append({
        "video_index":
            vid,

        "direction":
            (
                "SUPINE_TO_PRONE"
                if p1 == 0
                else
                "PRONE_TO_SUPINE"
            ),

        "p1_class":
            p1,

        "p1_start":
            p1s,

        "p1_end":
            p1e,

        "p1_frames":
            len1,

        "p3_class":
            p3,

        "p3_start":
            p3s,

        "p3_end":
            p3e,

        "p3_frames":
            len3,

        "setting":
            r["Setting"],

        "url":
            url,

        "source_id":
            source_id,
    })


eligible.sort(
    key=lambda x:
        x["video_index"]
)


selected = []

used_sources = set()

for direction in [
    "SUPINE_TO_PRONE",
    "PRONE_TO_SUPINE",
]:

    count = 0

    for item in eligible:

        if (
            item["direction"]
            != direction
        ):
            continue

        if (
            item["source_id"]
            in used_sources
        ):
            continue

        selected.append(
            item
        )

        used_sources.add(
            item["source_id"]
        )

        count += 1

        if count == 3:
            break


print("=" * 120)
print(
    "STEP249A - INFACT TRAIN DEVELOPMENT V4 SELECTION"
)
print("=" * 120)

print(
    "TRAIN split only: TRUE"
)

print(
    "InfAct TEST split used: FALSE"
)

print(
    "InfAct REST split used: FALSE"
)

print()

print(
    "ELIGIBLE AVAILABLE:"
)

for x in eligible:

    print(
        f"vid={x['video_index']:3d} "
        f"{x['direction']:16s} "
        f"P1={x['p1_frames']:3d} "
        f"P3={x['p3_frames']:3d} "
        f"setting={x['setting']:12s} "
        f"source={x['source_id']}"
    )


print()
print("=" * 120)
print(
    "SELECTED DEVELOPMENT V4"
)
print("=" * 120)

for x in selected:

    print(
        f"vid={x['video_index']:3d} "
        f"{x['direction']:16s} "
        f"URL={x['url']}"
    )


status = (
    "PASS"
    if len(selected) == 6
    else "INSUFFICIENT"
)

print()

print(
    "SELECTION STATUS:",
    status
)

print(
    "Selected:",
    len(selected)
)

print(
    "Candidate V3 inference performed: FALSE"
)

print(
    "Fresh TEST3 rerun: FALSE"
)

print(
    "InfAct REST consumed: FALSE"
)


output = (
    OUT
    / "DEVELOPMENT_V4_SELECTION.json"
)

output.write_text(
    json.dumps(
        {
            "step":
                "STEP249A",

            "status":
                status,

            "source":
                "InfAct official TRAIN split",

            "selection_rule":
                (
                    "First 3 available distinct-source "
                    "SUPINE->PRONE and first 3 available "
                    "distinct-source PRONE->SUPINE videos "
                    "with both stable segments >=60 frames."
                ),

            "selected":
                selected,

            "fresh_test3_rerun":
                False,

            "infact_rest_consumed":
                False,
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print()

print(
    "MANIFEST:",
    output
)
