"""Pose-based dynamic head localization.

Facial confidence is used only to select a localization strategy.  It is never
interpreted as evidence that the face is covered.  COCO body-17 conventions are
used throughout.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class HeadROI:
    box: tuple[int, int, int, int]
    method: str
    localization_score: float

    def as_dict(self) -> dict:
        return asdict(self)


def _square_box(cx: float, cy: float, side: float, width: int, height: int):
    side = max(1.0, min(float(side), float(min(width, height))))
    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x2 = int(round(cx + side / 2.0))
    y2 = int(round(cy + side / 2.0))
    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > width:
        x1 -= x2 - width
        x2 = width
    if y2 > height:
        y1 -= y2 - height
        y2 = height
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    return (x1, y1, x2, y2)


class DynamicHeadLocalizer:
    """Landmarks first, body-axis fallback, then a short last-box hold."""

    def __init__(self, *, landmark_min_score: float = 0.15, hold_frames: int = 2):
        self.landmark_min_score = float(landmark_min_score)
        self.hold_frames = int(hold_frames)
        self._last: HeadROI | None = None
        self._held = 0

    def reset(self) -> None:
        self._last = None
        self._held = 0

    def locate(self, image_shape, keypoints, scores) -> HeadROI | None:
        height, width = int(image_shape[0]), int(image_shape[1])
        points = np.asarray(keypoints, dtype=np.float64).reshape(17, 2)
        confidence = np.asarray(scores, dtype=np.float64).reshape(17)
        finite = np.all(np.isfinite(points), axis=1) & np.isfinite(confidence)

        face_mask = finite[:5] & (confidence[:5] >= self.landmark_min_score)
        shoulders_ok = bool(
            finite[5] and finite[6]
            and confidence[5] >= 0.10 and confidence[6] >= 0.10
        )
        shoulder_distance = (
            float(np.linalg.norm(points[5] - points[6])) if shoulders_ok else 0.0
        )

        if int(np.sum(face_mask)) >= 3:
            face = points[:5][face_mask]
            center = np.median(face, axis=0)
            span = np.max(face, axis=0) - np.min(face, axis=0)
            side = max(
                float(span[0]) * 2.2,
                float(span[1]) * 2.6,
                shoulder_distance * 0.90,
                96.0,
            )
            roi = HeadROI(
                _square_box(center[0], center[1], side, width, height),
                "FACE_LANDMARKS",
                float(np.median(confidence[:5][face_mask])),
            )
            self._last, self._held = roi, 0
            return roi

        hips_ok = bool(
            finite[11] and finite[12]
            and confidence[11] >= 0.10 and confidence[12] >= 0.10
        )
        if shoulders_ok and hips_ok and shoulder_distance >= 10.0:
            shoulder_mid = (points[5] + points[6]) / 2.0
            hip_mid = (points[11] + points[12]) / 2.0
            away_from_torso = shoulder_mid - hip_mid
            norm = float(np.linalg.norm(away_from_torso))
            if norm >= 10.0:
                direction = away_from_torso / norm
                center = shoulder_mid + direction * (0.60 * shoulder_distance)
                side = max(1.80 * shoulder_distance, 96.0)
                roi = HeadROI(
                    _square_box(center[0], center[1], side, width, height),
                    "SHOULDER_HIP_AXIS",
                    float(min(confidence[[5, 6, 11, 12]])),
                )
                self._last, self._held = roi, 0
                return roi

        if self._last is not None and self._held < self.hold_frames:
            self._held += 1
            return HeadROI(self._last.box, "LAST_VALID_HOLD", self._last.localization_score)
        return None


def crop_head(image: np.ndarray, roi: HeadROI) -> np.ndarray:
    x1, y1, x2, y2 = roi.box
    return image[y1:y2, x1:x2].copy()
