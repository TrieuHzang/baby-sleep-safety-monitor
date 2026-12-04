#!/usr/bin/env python3
"""R46G: in-memory head-ROI validation for the R46F Real Baby test runtime.

Preserves all frozen Real V31, R23, R46/B/E, and R46F source files. The
underlying Face V2 pipeline already handles a missing head ROI as UNKNOWN;
this wrapper rejects invalid head boxes before crop_head() can make a zero-
pixel image and crash cv2.resize().

Research testing only, NOT a validated infant safety device. Live Telegram,
SMS and speaker output remain subject to R46F's explicit opt-in flags.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys


ROOT = Path('/home/pi4')
THIS_DIR = Path(__file__).resolve().parent
EXPECTED_DIR = ROOT / 'step260r46f_candidate'


def _valid_box(roi, image_shape) -> bool:
    """Return True only for a non-empty ROI entirely inside the input image."""
    try:
        height, width = int(image_shape[0]), int(image_shape[1])
        if width <= 0 or height <= 0:
            return False
        box = roi.box
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
            return False
        x1, y1, x2, y2 = (int(v) for v in box)
        return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
    except (AttributeError, IndexError, ValueError, TypeError, OverflowError):
        return False


def _guard_real_vision(vision):
    """Guard the exact adapter path observed in the R46F failure traceback."""
    try:
        # R15 adapter -> V31 runtime -> step259j gate -> V31 face engine
        face = vision.runtime.engine.engine.face
        localizer = face.head_localizer
        original_locate = localizer.locate
    except AttributeError as exc:
        raise RuntimeError(
            'R46G_FACE_PATH_CHANGED: refusing to run without verified guard'
        ) from exc

    rejected = [0]

    def locate_checked(image_shape, keypoints, scores):
        roi = original_locate(image_shape, keypoints, scores)
        if roi is None or _valid_box(roi, image_shape):
            return roi

        rejected[0] += 1
        # Invalid boxes can be cached for LAST_VALID_HOLD. Discard that cache.
        localizer.reset()
        if rejected[0] <= 5 or rejected[0] % 100 == 0:
            print(
                'R46G_HEAD_ROI_REJECTED |'
                f' count={rejected[0]}'
                f' box={getattr(roi, "box", None)}'
                f' image_shape={tuple(image_shape[:2])}'
                ' -> FACE_UNKNOWN',
                flush=True,
            )
        # The frozen Face V2 implementation handles head=None as UNKNOWN.
        return None

    localizer.locate = locate_checked
    print('R46G_HEAD_ROI_GUARD: ACTIVE (in memory; invalid -> UNKNOWN)', flush=True)
    return vision


def main():
    if THIS_DIR != EXPECTED_DIR:
        raise RuntimeError('R46G_INSTALL_PATH_MISMATCH: ' + str(THIS_DIR))

    # Ensure R46F and every frozen dependency still match its expected SHA.
    import step260r46f_continuous as r46f
    r46f.verify_sources()

    parity_dir = str(ROOT / 'step260r23_candidate')
    if parity_dir not in sys.path:
        sys.path.insert(0, parity_dir)
    import step260r23_unified_parity as parity

    original_build = parity.build_real_vision

    def build_guarded_vision(*args, **kwargs):
        return _guard_real_vision(original_build(*args, **kwargs))

    parity.build_real_vision = build_guarded_vision
    print('R46G | frozen files unchanged; guarding Real V31 head ROI', flush=True)
    try:
        # R46F will import this patched R23 function at run_live() time.
        # Its existing R46E baby gate and Telegram/SMS policies stay active.
        r46f.main()
    finally:
        parity.build_real_vision = original_build


if __name__ == '__main__':
    main()
