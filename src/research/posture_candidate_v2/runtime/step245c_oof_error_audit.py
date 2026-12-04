#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import cv2
import numpy as np

ROOT = Path("/home/pi4/posture_candidate_v2")

OOF = (
    ROOT / "results"
    / "step245b_direct_temporal_logreg"
    / "oof_predictions.csv"
)

SEQ = (
    ROOT / "data"
    / "pose_sequences"
    / "sequences.csv"
)

OUT = (
    ROOT / "evidence"
    / "step245c_oof_error_audit"
)

OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_runs(rows, max_gap=0.6):
    if not rows:
        return []

    rows = sorted(
        rows,
        key=lambda r: float(r["start_sec"])
    )

    runs = []
    current = [rows[0]]

    for row in rows[1:]:
        prev = current[-1]

        gap = (
            float(row["start_sec"])
            -
            float(prev["start_sec"])
        )

        if gap <= max_gap:
            current.append(row)
        else:
            runs.append(current)
            current = [row]

    runs.append(current)
    return runs


def extract_frame(video, t):
    cap = cv2.VideoCapture(video)

    if not cap.isOpened():
        return None

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        t * 1000.0
    )

    ok, frame = cap.read()
    cap.release()

    if not ok:
        return None

    return frame


def make_contact_sheet(items, output):
    if not items:
        return

    tiles = []

    for item in items:
        t = (
            float(item["start_sec"])
            +
            float(item["end_sec"])
        ) / 2.0

        frame = extract_frame(
            item["source_video"],
            t
        )

        if frame is None:
            continue

        h, w = frame.shape[:2]

        tile_w = 360
        tile_h = max(
            1,
            int(h * tile_w / w)
        )

        frame = cv2.resize(
            frame,
            (tile_w, tile_h)
        )

        header = np.zeros(
            (70, tile_w, 3),
            dtype=np.uint8
        )

        tile = np.vstack(
            [header, frame]
        )

        text1 = (
            f"{item['session']} "
            f"GT={item['true_label']} "
            f"P={float(item['p_prone']):.3f}"
        )

        text2 = (
            f"{float(item['start_sec']):.2f}-"
            f"{float(item['end_sec']):.2f}s"
        )

        cv2.putText(
            tile,
            text1,
            (6, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255,255,255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            tile,
            text2,
            (6, 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255,255,255),
            1,
            cv2.LINE_AA
        )

        tiles.append(tile)

    if not tiles:
        return

    cols = 4
    max_h = max(x.shape[0] for x in tiles)

    rows = (
        len(tiles)
        + cols - 1
    ) // cols

    sheet = np.full(
        (
            rows * max_h,
            cols * 360,
            3
        ),
        255,
        dtype=np.uint8
    )

    for i, tile in enumerate(tiles):
        r = i // cols
        c = i % cols

        y = r * max_h
        x = c * 360

        sheet[
            y:y + tile.shape[0],
            x:x + tile.shape[1]
        ] = tile

    cv2.imwrite(
        str(output),
        sheet
    )


def main():
    oof = read_csv(OOF)
    seq = read_csv(SEQ)

    meta = {
        r["sequence_id"]: r
        for r in seq
    }

    rows = []

    for r in oof:
        sid = r["sequence_id"]

        if sid not in meta:
            raise RuntimeError(
                f"Missing sequence metadata: {sid}"
            )

        m = meta[sid]

        rows.append({
            **r,
            "source_video":
                m["source_video"],

            "start_sec":
                float(m["start_sec"]),

            "end_sec":
                float(m["end_sec"]),

            "mean_core_min":
                float(m["mean_core_min"]),
        })

    errors = [
        r
        for r in rows
        if str(r["correct"]).lower()
        not in ("true", "1")
    ]

    false_positive = [
        r for r in errors
        if int(r["y_true"]) == 0
    ]

    false_negative = [
        r for r in errors
        if int(r["y_true"]) == 1
    ]

    print("=" * 100)
    print("STEP245C - DEVELOPMENT OOF ERROR AUDIT")
    print("=" * 100)

    print("Total sequences :", len(rows))
    print("Total errors    :", len(errors))
    print("False positives :", len(false_positive))
    print("False negatives :", len(false_negative))

    print()
    print("ERRORS BY SESSION")

    sessions = sorted(
        set(r["session"] for r in rows)
    )

    session_summary = {}

    for session in sessions:
        rr = [
            r for r in rows
            if r["session"] == session
        ]

        ee = [
            r for r in errors
            if r["session"] == session
        ]

        probs = np.asarray(
            [
                float(r["p_prone"])
                for r in rr
            ],
            dtype=float
        )

        error_runs = get_runs(ee)

        session_summary[session] = {
            "n":
                len(rr),

            "errors":
                len(ee),

            "error_rate":
                len(ee) / len(rr),

            "p_prone_min":
                float(np.min(probs)),

            "p_prone_median":
                float(np.median(probs)),

            "p_prone_max":
                float(np.max(probs)),

            "error_runs":
                [
                    {
                        "count":
                            len(run),

                        "start_sec":
                            float(run[0]["start_sec"]),

                        "end_sec":
                            float(run[-1]["end_sec"]),
                    }
                    for run in error_runs
                ],
        }

        print(
            f"{session:20s} "
            f"n={len(rr):4d} "
            f"errors={len(ee):3d} "
            f"runs={len(error_runs):2d} "
            f"p[min/med/max]="
            f"{np.min(probs):.3f}/"
            f"{np.median(probs):.3f}/"
            f"{np.max(probs):.3f}"
        )

        for i, run in enumerate(
            error_runs,
            start=1
        ):
            print(
                f"    run{i}: "
                f"{run[0]['start_sec']:.2f}"
                f" -> "
                f"{run[-1]['end_sec']:.2f}s "
                f"({len(run)} windows)"
            )

    print()
    print("FALSE POSITIVES")

    for r in sorted(
        false_positive,
        key=lambda x: float(x["p_prone"]),
        reverse=True
    ):
        print(
            f"{r['session']:20s} "
            f"{r['start_sec']:6.2f}-"
            f"{r['end_sec']:6.2f}s "
            f"p={float(r['p_prone']):.4f} "
            f"core={float(r['mean_core_min']):.3f}"
        )

    print()
    print("FALSE NEGATIVES")

    for r in sorted(
        false_negative,
        key=lambda x: float(x["p_prone"])
    ):
        print(
            f"{r['session']:20s} "
            f"{r['start_sec']:6.2f}-"
            f"{r['end_sec']:6.2f}s "
            f"p={float(r['p_prone']):.4f} "
            f"core={float(r['mean_core_min']):.3f}"
        )

    error_csv = OUT / "errors.csv"

    fields = list(rows[0].keys())

    with error_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(errors)

    # Highest-confidence wrong predictions first.
    ranked_errors = sorted(
        errors,
        key=lambda r:
            (
                float(r["p_prone"])
                if int(r["y_true"]) == 0
                else
                1.0 - float(r["p_prone"])
            ),
        reverse=True
    )

    contact_sheet = (
        OUT
        / "error_contact_sheet.jpg"
    )

    make_contact_sheet(
        ranked_errors[:24],
        contact_sheet
    )

    summary = {
        "step":
            "STEP245C",

        "purpose":
            "Development OOF error audit; no model tuning",

        "fresh_test2_used":
            False,

        "total_sequences":
            len(rows),

        "total_errors":
            len(errors),

        "false_positives":
            len(false_positive),

        "false_negatives":
            len(false_negative),

        "session_summary":
            session_summary,
    }

    summary_path = (
        OUT
        / "summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("ERROR CSV :", error_csv)
    print("CONTACT   :", contact_sheet)
    print("SUMMARY   :", summary_path)
    print("FRESH TEST2 USED: FALSE")


if __name__ == "__main__":
    main()
