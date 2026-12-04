#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict, Counter
import csv
import hashlib
import importlib.util
import json
import shutil

import cv2


ROOT = Path(
    "/home/pi4/real_baby_fix_v1"
)

PILOT_V3 = (
    ROOT
    / "runtime_step238c_canonical_pilot_v3.py"
)

SOURCE_DATASET = Path(
    "/home/pi4/real_baby_validation_v2/"
    "data/real_infant_posture_v4"
)

OUT_ROOT = (
    ROOT
    / "data"
    / "real_infant_posture_canonical_v1"
)

OUT_DATA = (
    OUT_ROOT
    / "data"
)

MANIFEST = (
    OUT_ROOT
    / "manifest.csv"
)

SESSION_SUMMARY = (
    OUT_ROOT
    / "session_summary.csv"
)

PROVENANCE = (
    OUT_ROOT
    / "provenance.json"
)

CONTACT_SHEET = (
    OUT_ROOT
    / "canonical_contact_sheet.jpg"
)


def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def load_module(
    name,
    path,
):

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import: {path}"
        )

    module = (
        importlib.util
        .module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    return module


def build_contact_sheet(
    kept_by_session,
):

    selected = []

    for key in sorted(
        kept_by_session
    ):

        paths = sorted(
            kept_by_session[key]
        )

        if not paths:
            continue

        indices = sorted(
            {
                0,
                len(paths) // 2,
                len(paths) - 1,
            }
        )

        for idx in indices:

            path = paths[idx]

            img = cv2.imread(
                str(path)
            )

            if img is None:
                continue

            img = cv2.resize(
                img,
                (224, 224),
                interpolation=cv2.INTER_AREA,
            )

            canvas = cv2.copyMakeBorder(
                img,
                0,
                34,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )

            label, session = key

            text = (
                f"{label} | {session}"
            )

            cv2.putText(
                canvas,
                text[:34],
                (4, 248),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            selected.append(
                canvas
            )

    if not selected:
        return

    cols = 6

    blank = (
        selected[0].copy()
        * 0
    )

    while (
        len(selected)
        % cols
        != 0
    ):
        selected.append(
            blank.copy()
        )

    rows = []

    for i in range(
        0,
        len(selected),
        cols,
    ):

        rows.append(
            cv2.hconcat(
                selected[
                    i:i + cols
                ]
            )
        )

    sheet = cv2.vconcat(
        rows
    )

    cv2.imwrite(
        str(
            CONTACT_SHEET
        ),
        sheet,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            92,
        ],
    )


def main():

    print("=" * 100)
    print(
        "STEP238C-D - BUILD FULL CANONICAL REAL-INFANT DEVELOPMENT DATASET"
    )
    print("=" * 100)

    if not PILOT_V3.exists():
        raise RuntimeError(
            "Pilot V3 script missing."
        )

    if not SOURCE_DATASET.exists():
        raise RuntimeError(
            "Development dataset missing."
        )

    # --------------------------------------------------------
    # Safety: do not accidentally use fresh TEST2 videos.
    # --------------------------------------------------------

    forbidden = Path(
        "/home/pi4/real_baby_validation_v2/videos"
    )

    if (
        SOURCE_DATASET.resolve()
        ==
        forbidden.resolve()
    ):
        raise RuntimeError(
            "REFUSING TO USE FRESH TEST2"
        )

    # Clean only our new generated dataset.
    if OUT_ROOT.exists():
        shutil.rmtree(
            OUT_ROOT
        )

    OUT_DATA.mkdir(
        parents=True,
        exist_ok=True,
    )

    pilot = load_module(
        "step238c_v3",
        PILOT_V3,
    )

    worker = pilot.load_module(
        "vision_worker_step238cd",
        pilot.WORKER,
    )

    worker.verify_artifacts()

    runtime = (
        worker.load_runtime()
    )

    sources = sorted(
        list(
            SOURCE_DATASET.glob(
                "safe/*/*.jpg"
            )
        )
        +
        list(
            SOURCE_DATASET.glob(
                "prone/*/*.jpg"
            )
        )
    )

    print(
        "Source images:",
        len(sources),
    )

    if len(sources) != 351:

        print(
            "WARNING: expected 351, "
            f"found {len(sources)}"
        )

    manifest_rows = []

    stats = defaultdict(
        Counter
    )

    kept_by_session = defaultdict(
        list
    )

    for index, source in enumerate(
        sources,
        start=1,
    ):

        label = (
            source.parents[1]
            .name
            .lower()
        )

        session = (
            source.parent.name
        )

        image = cv2.imread(
            str(source)
        )

        if image is None:

            status = (
                "SKIP_UNREADABLE"
            )

            manifest_rows.append({
                "source_path":
                    str(source),

                "source_sha256":
                    sha256(source),

                "label":
                    label,

                "session":
                    session,

                "status":
                    status,

                "method":
                    "",

                "rotation_angle":
                    "",

                "torso_length":
                    "",

                "shoulder_width":
                    "",

                "crop_width":
                    "",

                "output_path":
                    "",

                "output_sha256":
                    "",
            })

            stats[
                (label, session)
            ][status] += 1

            continue

        keypoints, scores = (
            pilot.infer_pose(
                image,
                runtime,
            )
        )

        (
            canonical,
            info,
            status,
        ) = pilot.canonical_crop(
            image,
            keypoints,
            scores,
        )

        method = ""

        if isinstance(
            info,
            dict,
        ):
            method = info.get(
                "method",
                "",
            )

        output_path = ""
        output_hash = ""

        if (
            status == "OK"
            and
            canonical is not None
        ):

            dst_dir = (
                OUT_DATA
                / label
                / session
            )

            dst_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            dst = (
                dst_dir
                / source.name
            )

            ok = cv2.imwrite(
                str(dst),
                canonical,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    95,
                ],
            )

            if not ok:

                raise RuntimeError(
                    f"Could not write {dst}"
                )

            output_path = str(
                dst
            )

            output_hash = sha256(
                dst
            )

            kept_by_session[
                (
                    label.upper(),
                    session,
                )
            ].append(
                dst
            )

        stats[
            (
                label,
                session,
            )
        ][status] += 1

        manifest_rows.append({
            "source_path":
                str(source),

            "source_sha256":
                sha256(source),

            "label":
                label,

            "session":
                session,

            "status":
                status,

            "method":
                method,

            "rotation_angle":
                (
                    ""
                    if not isinstance(
                        info,
                        dict,
                    )
                    else info.get(
                        "rotation_angle",
                        "",
                    )
                ),

            "torso_length":
                (
                    ""
                    if not isinstance(
                        info,
                        dict,
                    )
                    else info.get(
                        "torso_length",
                        "",
                    )
                ),

            "shoulder_width":
                (
                    ""
                    if not isinstance(
                        info,
                        dict,
                    )
                    else info.get(
                        "shoulder_width",
                        "",
                    )
                ),

            "crop_width":
                (
                    ""
                    if not isinstance(
                        info,
                        dict,
                    )
                    else info.get(
                        "crop_width",
                        "",
                    )
                ),

            "output_path":
                output_path,

            "output_sha256":
                output_hash,
        })

        if (
            index % 25 == 0
            or
            index == len(
                sources
            )
        ):

            print(
                f"Processed "
                f"{index}/"
                f"{len(sources)}"
            )

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    with MANIFEST.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                manifest_rows[0]
                .keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            manifest_rows
        )

    # --------------------------------------------------------
    # Session summary
    # --------------------------------------------------------

    summary_rows = []

    total_kept = 0
    total_skipped = 0

    print()
    print("=" * 100)
    print(
        "SESSION SUMMARY"
    )
    print("=" * 100)

    for (
        label,
        session,
    ), counts in sorted(
        stats.items()
    ):

        total = sum(
            counts.values()
        )

        kept = counts[
            "OK"
        ]

        skipped = (
            total - kept
        )

        total_kept += kept
        total_skipped += skipped

        reasons = {
            key:
                value
            for (
                key,
                value
            ) in counts.items()
            if key != "OK"
        }

        print(
            f"{label.upper():5s} "
            f"{session:24s} "
            f"total={total:3d} "
            f"kept={kept:3d} "
            f"rate={kept/total:.3f} "
            f"skip={reasons}"
        )

        summary_rows.append({
            "label":
                label,

            "session":
                session,

            "total":
                total,

            "kept":
                kept,

            "skipped":
                skipped,

            "keep_rate":
                kept / total,

            "skip_no_hip":
                counts[
                    "SKIP_NO_HIP"
                ],

            "skip_outside":
                counts[
                    "SKIP_OUTSIDE"
                ],

            "skip_bad_geometry":
                counts[
                    "SKIP_BAD_GEOMETRY"
                ],

            "failed":
                counts[
                    "FAILED"
                ],

            "skip_unreadable":
                counts[
                    "SKIP_UNREADABLE"
                ],
        })

    with SESSION_SUMMARY.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                summary_rows[0]
                .keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            summary_rows
        )

    # --------------------------------------------------------
    # Contact sheet
    # --------------------------------------------------------

    build_contact_sheet(
        kept_by_session
    )

    # --------------------------------------------------------
    # Provenance
    # --------------------------------------------------------

    provenance = {
        "source_dataset":
            str(
                SOURCE_DATASET
            ),

        "source_count":
            len(
                sources
            ),

        "kept_count":
            total_kept,

        "skipped_count":
            total_skipped,

        "canonical_script":
            str(
                PILOT_V3
            ),

        "canonical_script_sha256":
            sha256(
                PILOT_V3
            ),

        "rtmpose_sha256":
            (
                "5c0a4bf67953e6d2"
                "ac43ce15e77dc9d5"
                "d354ae18430a47d2"
                "c5963a7bc5683e3c"
            ),

        "policy":
            (
                "SHOULDER_HIP only; "
                "neutral per-image median BGR padding; "
                "224x224 HEAD+TORSO canonical crop; "
                "fresh TEST2 excluded"
            ),
    }

    PROVENANCE.write_text(
        json.dumps(
            provenance,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 100)
    print(
        "STEP238C-D RESULT"
    )
    print("=" * 100)

    print(
        "SOURCE :",
        len(sources),
    )

    print(
        "KEPT   :",
        total_kept,
    )

    print(
        "SKIPPED:",
        total_skipped,
    )

    print(
        "KEEP RATE:",
        f"{total_kept/len(sources):.4f}",
    )

    print()
    print(
        "Manifest:",
        MANIFEST,
    )

    print(
        "Summary :",
        SESSION_SUMMARY,
    )

    print(
        "Contact :",
        CONTACT_SHEET,
    )

    print(
        "Provenance:",
        PROVENANCE,
    )


if __name__ == "__main__":
    main()
