#!/usr/bin/env python3
"""R48: visualize frozen Baby V4 detections on existing R46 snapshots.

No camera/microphone/network/speaker.
Creates only new annotated JPGs.
Never changes frozen models, previous snapshots or SQLite.
"""

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path('/home/pi4')

RUN = (
    ROOT /
    'step260r28_candidate/runs/20261108_003830_260DFF17'
)

INPUT = RUN / 'evidence/snapshots'
OUTPUT = ROOT / 'step260r48_candidate/outputs'
SOURCE = ROOT / 'step260r19_candidate'

sys.path.insert(0, str(SOURCE))

FILES = (
    'FACE_COVERED_000001.jpg',
    'CRY_000002.jpg',
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('inspect',))
    parser.parse_args()

    from step260r19_unified_shadow import build_real_vision

    import cv2
    import numpy as np

    output_files = [
        OUTPUT / ('V4_BOXES_' + name)
        for name in FILES
    ]

    for path in output_files:
        if path.exists():
            raise SystemExit(
                'STOP: existing output; no overwrite: ' + str(path)
            )

    for name in FILES:
        if not (INPUT / name).is_file():
            raise SystemExit(
                'MISSING_INPUT: ' + str(INPUT / name)
            )

    adapter = build_real_vision()

    detector = adapter.runtime.engine.engine.detector
    original_predict = detector.predict

    calls = []

    def inspect_predict(*args, **kwargs):
        prediction = original_predict(*args, **kwargs)
        detected = []

        try:
            result = prediction[0]

            if (
                result.boxes is not None
                and len(result.boxes)
            ):
                scores = (
                    result.boxes.conf
                    .detach()
                    .cpu()
                    .numpy()
                )

                boxes = (
                    result.boxes.xyxy
                    .detach()
                    .cpu()
                    .numpy()
                )

                for score, box in zip(scores, boxes):
                    numbers = [float(n) for n in box]

                    if (
                        all(np.isfinite(numbers))
                        and np.isfinite(float(score))
                    ):
                        detected.append(
                            (float(score), numbers)
                        )

        finally:
            calls.append(detected)

        return prediction

    print("=" * 76)
    print("STEP260R-48 - FROZEN V4 DETECTOR BOUNDING-BOX AUDIT")
    print("=" * 76)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    detector.predict = inspect_predict

    try:
        for name, dest in zip(FILES, output_files):

            frame = cv2.imread(str(INPUT / name))

            if frame is None:
                raise RuntimeError(
                    'UNREADABLE_IMAGE: ' + name
                )

            # R46 snapshots are already rotated.
            before = len(calls)

            result = adapter.process(frame)

            captured = calls[before:]

            # Match GatedEngine's maximum-box-count selection.
            chosen = (
                max(captured, key=len)
                if captured else []
            )

            ranked = sorted(
                chosen,
                reverse=True,
                key=lambda row: row[0],
            )

            print("-" * 76)
            print("FILE:", name)

            print(
                "INPUT_SHA256:",
                hashlib.sha256(
                    (INPUT / name).read_bytes()
                ).hexdigest(),
            )

            print("IMAGE_SHAPE:", list(frame.shape))
            print("PREDICT_CALLS:", len(captured))

            print(
                "BOX_COUNTS:",
                [len(x) for x in captured],
            )

            print(
                "STATIC_GATE:",
                result['vision']['gate'],
            )

            print(
                "BOXES_IN_SELECTED_CALL:",
                len(chosen),
            )

            height, width = frame.shape[:2]

            for index, (score, coords) in enumerate(
                ranked[:15], 1
            ):
                print(
                    f"BOX_{index:02d} "
                    f"CONF={score:.6f} "
                    f"XYXY={[round(v, 1) for v in coords]}"
                )

                if score < 0.020:
                    continue

                x1, y1, x2, y2 = coords

                x1 = max(
                    0, min(width - 1, int(round(x1)))
                )
                x2 = max(
                    0, min(width - 1, int(round(x2)))
                )
                y1 = max(
                    0, min(height - 1, int(round(y1)))
                )
                y2 = max(
                    0, min(height - 1, int(round(y2)))
                )

                if x2 <= x1 or y2 <= y1:
                    continue

                color = (
                    (0, 0, 255)
                    if index == 1
                    else (0, 210, 255)
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    3,
                )

                cv2.putText(
                    frame,
                    f"V4 #{index} {score:.3f}",
                    (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            if not cv2.imwrite(str(dest), frame):
                raise RuntimeError(
                    'FAILED_TO_SAVE: ' + str(dest)
                )

            print("ANNOTATED:", dest)

    finally:
        detector.predict = original_predict

    print("=" * 76)
    print("R48 STATIC BBOX AUDIT: COMPLETED")
    print("FROZEN MODELS/SOURCES/ORIGINAL SNAPSHOTS: UNMODIFIED")
    print("CAMERA OFF | MIC OFF | TG OFF | SMS OFF | SPEAKER OFF")


if __name__ == '__main__':
    main()
