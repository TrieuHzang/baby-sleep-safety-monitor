"""Frozen STEP242C posture runtime contract (independent TEST2: REJECT)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np


FEATURE_NAMES = ("p_supine", "p_prone", "p_sitting", "p_standing")


@dataclass
class PostureState:
    raw_label: str
    p_prone: float | None
    confirmed_label: str
    temporal_confirmed: bool
    quality_valid: bool
    core_min_score: float | None


class PostureRuntime:
    def __init__(self, calibrator: str | Path, threshold=0.5, core_min=0.15):
        self.model = joblib.load(calibrator)
        self.threshold = float(threshold)
        self.core_min = float(core_min)
        self.confirmed = False
        self.risk_streak = 0
        self.safe_streak = 0

    def reset(self):
        self.confirmed = False
        self.risk_streak = self.safe_streak = 0

    def predict(self, probabilities: Mapping[str, float] | Sequence[float] | None, core_min):
        valid = core_min is not None and math.isfinite(float(core_min)) and float(core_min) >= self.core_min
        if probabilities is None or not valid:
            self.risk_streak = self.safe_streak = 0
            return asdict(PostureState("UNKNOWN", None, "PRONE" if self.confirmed else "SAFE", self.confirmed, False, core_min))
        values = ([probabilities[name] for name in FEATURE_NAMES]
                  if isinstance(probabilities, Mapping) else probabilities)
        feature = np.asarray(values, dtype=np.float64).reshape(1, 4)
        p_prone = float(self.model.predict_proba(feature)[0, 1])
        raw = "PRONE" if p_prone >= self.threshold else "SAFE"
        if raw == "PRONE":
            self.risk_streak += 1
            self.safe_streak = 0
            if self.risk_streak >= 3:
                self.confirmed = True
        else:
            self.safe_streak += 1
            self.risk_streak = 0
            if self.safe_streak >= 3:
                self.confirmed = False
        return asdict(PostureState(raw, p_prone, "PRONE" if self.confirmed else "SAFE", self.confirmed, True, float(core_min)))
