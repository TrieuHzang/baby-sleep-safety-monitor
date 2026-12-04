#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--step-sec", type=float, default=1.0)
    args = parser.parse_args()

    video_path = Path(args.video)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = (
        frame_count / fps
        if fps > 0
        else 0.0
    )

    print(f"VIDEO      : {video_path}")
    print(f"FPS        : {fps:.3f}")
    print(f"FRAMES     : {frame_count}")
    print(f"DURATION   : {duration:.3f} s")
    print(f"SAMPLE STEP: {args.step_sec:.3f} s")

    records = []
    thumbs = []

    t = 0.0
    index = 0

    while t <= duration + 1e-6:
        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            t * 1000.0
        )

        ok, frame = cap.read()

        if not ok:
            t += args.step_sec
            continue

        frame_index = int(
            cap.get(cv2.CAP_PROP_POS_FRAMES)
        ) - 1

        image_name = (
            f"frame_{index:03d}_"
            f"{t:06.2f}s.jpg"
        )

        image_path = (
            out_dir / image_name
        )

        cv2.imwrite(
            str(image_path),
            frame
        )

        h, w = frame.shape[:2]

        thumb_w = 320
        thumb_h = int(
            h * thumb_w / w
        )

        thumb = cv2.resize(
            frame,
            (thumb_w, thumb_h)
        )

        cv2.rectangle(
            thumb,
            (0, 0),
            (thumb_w, 32),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            thumb,
            f"{t:.1f}s  frame={frame_index}",
            (8, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        thumbs.append(
            thumb
        )

        records.append({
            "sample_index": index,
            "timestamp_sec": round(t, 3),
            "frame_index": frame_index,
            "image": image_name,
            "manual_semantic": "",
            "quality": "",
            "notes": "",
        })

        index += 1
        t += args.step_sec

    cap.release()

    csv_path = (
        out_dir /
        "semantic_audit_manifest.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_index",
                "timestamp_sec",
                "frame_index",
                "image",
                "manual_semantic",
                "quality",
                "notes",
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    if thumbs:
        cols = 4
        rows = (
            len(thumbs) + cols - 1
        ) // cols

        max_h = max(
            x.shape[0]
            for x in thumbs
        )

        sheet = np.full(
            (
                rows * max_h,
                cols * 320,
                3
            ),
            255,
            dtype=np.uint8
        )

        for i, thumb in enumerate(thumbs):
            r = i // cols
            c = i % cols

            y1 = r * max_h
            x1 = c * 320

            sheet[
                y1:y1 + thumb.shape[0],
                x1:x1 + thumb.shape[1]
            ] = thumb

        sheet_path = (
            out_dir /
            "contact_sheet.jpg"
        )

        cv2.imwrite(
            str(sheet_path),
            sheet
        )

        print(
            "CONTACT SHEET:",
            sheet_path
        )

    print(
        "MANIFEST     :",
        csv_path
    )


if __name__ == "__main__":
    main()
