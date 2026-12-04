from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "runtime"))
from head_roi import DynamicHeadLocalizer


def main():
    points = np.zeros((17, 2), dtype=float)
    scores = np.zeros(17, dtype=float)
    points[:5] = [[150, 80], [140, 75], [160, 75], [135, 85], [165, 85]]
    scores[:5] = 0.9
    points[5], points[6], scores[5:7] = [120, 140], [180, 140], 0.8
    points[11], points[12], scores[11:13] = [125, 230], [175, 230], 0.8
    localizer = DynamicHeadLocalizer(hold_frames=2)
    primary = localizer.locate((300, 300, 3), points, scores)
    scores[:5] = 0.01
    fallback = localizer.locate((300, 300, 3), points, scores)
    scores[:] = 0.0
    hold1 = localizer.locate((300, 300, 3), points, scores)
    hold2 = localizer.locate((300, 300, 3), points, scores)
    exhausted = localizer.locate((300, 300, 3), points, scores)
    checks = {
        "primary_landmarks": primary is not None and primary.method == "FACE_LANDMARKS",
        "body_axis_fallback": fallback is not None and fallback.method == "SHOULDER_HIP_AXIS",
        "two_frame_hold": hold1 is not None and hold2 is not None and hold1.method == "LAST_VALID_HOLD",
        "hold_exhausted": exhausted is None,
        "bounds_valid": all(0 <= value <= 300 for value in primary.box + fallback.box),
    }
    result = {"scope": "DETERMINISTIC_GEOMETRY_UNIT_TEST", "checks": checks,
              "overall": "PASS" if all(checks.values()) else "FAIL"}
    output = PACKAGE / "evidence" / "head_roi_unit_test.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["overall"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
