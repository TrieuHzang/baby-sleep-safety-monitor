"""Frozen YAMNet cry inference and 2-of-3 temporal policy."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

import yamnet_helper


class CryEngine:
    def __init__(self, model_dir: str | Path, *, threads=4, threshold=0.53):
        model_dir = Path(model_dir)
        Interpreter, self.runtime_name = yamnet_helper.import_interpreter()
        self.yamnet = yamnet_helper.create_interpreter(
            Interpreter, model_dir / "yamnet_embedding_frontend_float32.tflite", threads
        )
        self.classifier = yamnet_helper.create_interpreter(
            Interpreter, model_dir / "classifier_v2_dynamic.tflite", threads
        )
        self.threshold = float(threshold)
        self.history = deque(maxlen=3)
        self.confirmed = False

    def reset(self):
        self.history.clear()
        self.confirmed = False

    def infer_window(self, waveform):
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if waveform.size != 80000:
            raise ValueError("CryEngine requires exactly 5 seconds at 16 kHz")
        embeddings, yamnet_ms = yamnet_helper.run_yamnet(self.yamnet, waveform)
        probabilities, classifier_ms = yamnet_helper.run_classifier_batch(self.classifier, embeddings)
        p_cry = float(yamnet_helper.aggregate(probabilities, "mean"))
        raw = p_cry >= self.threshold
        self.history.append(raw)
        previous = self.confirmed
        self.confirmed = len(self.history) >= 2 and sum(self.history) >= 2
        return {
            "p_cry": p_cry,
            "raw_cry": raw,
            "confirmed": self.confirmed,
            "started": self.confirmed and not previous,
            "cleared": previous and not self.confirmed,
            "votes": int(sum(self.history)),
            "history_size": len(self.history),
            "yamnet_ms": float(yamnet_ms),
            "classifier_ms": float(classifier_ms),
        }
