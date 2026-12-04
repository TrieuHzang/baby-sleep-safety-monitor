"""Single-load vision engine for Raspberry Pi prerecorded/live adapters.

The frame must already follow the deployed ROTATE_90_CLOCKWISE orientation.
Posture predictions are emitted for research/demo use, but the supplied final
configuration disables posture alerts because independent TEST2 was rejected.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from head_roi import DynamicHeadLocalizer, crop_head
from posture_runtime import PostureRuntime


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact_crop(frame, bbox):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = np.asarray(bbox, dtype=np.float32).reshape(-1)[:4]
    x1, y1 = max(0, min(width - 1, int(np.floor(x1)))), max(0, min(height - 1, int(np.floor(y1))))
    x2, y2 = max(x1 + 1, min(width, int(np.ceil(x2)))), max(y1 + 1, min(height, int(np.ceil(y2))))
    return frame[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def expanded_crop(frame, bbox, factor=1.20):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = np.asarray(bbox, dtype=float).reshape(-1)[:4]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_w, half_h = (x2 - x1) * factor / 2.0, (y2 - y1) * factor / 2.0
    return exact_crop(frame, (cx - half_w, cy - half_h, cx + half_w, cy + half_h))


def official_feature(keypoints, scores):
    values = []
    for joint in range(5, 17):
        values.extend(keypoints[joint].tolist() if float(scores[joint]) > 0.0 else [0.0, 0.0])
    feature = np.asarray(values, dtype=np.float32)
    xs, ys = feature[0::2].copy(), feature[1::2].copy()
    len_x, len_y = float(np.max(xs) - np.min(xs)), float(np.max(ys) - np.min(ys))
    if len_x <= 1e-6 or len_y <= 1e-6:
        return None
    feature[0::2] = xs / len_x - 0.5
    feature[1::2] = ys / len_y - 0.5
    return feature


class ConsecutiveFacePolicy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.confirmed = False
        self.risk = self.safe = 0

    def update(self, raw):
        if raw is None:
            self.risk = self.safe = 0
        elif raw:
            self.risk += 1
            self.safe = 0
            if self.risk >= 3:
                self.confirmed = True
        else:
            self.safe += 1
            self.risk = 0
            if self.safe >= 3:
                self.confirmed = False
        return self.confirmed


class VisionEngine:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.root = self.config_path.parent.parent
        cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.cfg = cfg
        model = lambda key: self.root / cfg["models"][key]["path"]

        self.detector = YOLO(str(model("baby_detector")), task="detect")
        self.pose_module = load_module("rtmpose_runtime", model("pose_helper"))
        self.pose_session = self.pose_module.build_session(str(model("pose")), "cpu")

        official_root = self.root / cfg["models"]["official_classifier_code"]["path"]
        sys.path.insert(0, str(official_root))
        from models import Classifier_kpts
        self.official = Classifier_kpts()
        checkpoint = torch.load(model("official_checkpoint"), map_location="cpu", weights_only=False)
        state = checkpoint["net"] if isinstance(checkpoint, dict) and "net" in checkpoint else checkpoint
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        self.official.load_state_dict(state, strict=True)
        self.official.eval()

        self.posture = PostureRuntime(model("posture_calibrator"))
        self.face_session = ort.InferenceSession(str(model("face")), providers=["CPUExecutionProvider"])
        self.face_input = self.face_session.get_inputs()[0].name
        self.face_threshold = float(cfg["face"]["threshold"])
        self.face_policy = ConsecutiveFacePolicy()
        self.head_localizer = DynamicHeadLocalizer()
        self.mean = np.asarray([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
        self.std = np.asarray([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)

    def _detect(self, frame):
        output = self.detector.predict(source=frame, imgsz=416, conf=0.001, verbose=False, device="cpu")[0]
        if output.boxes is None or len(output.boxes) == 0:
            return False, 0.0, None
        confidence = output.boxes.conf.detach().cpu().numpy()
        index = int(np.argmax(confidence))
        score = float(confidence[index])
        box = output.boxes.xyxy[index].detach().cpu().numpy()
        return score >= 0.020, score, box

    def _pose(self, crop):
        shape = self.pose_session.get_inputs()[0].shape
        model_h, model_w = int(shape[2]), int(shape[3])
        tensor, center, scale = self.pose_module.preprocess(crop, (model_w, model_h))
        output = self.pose_module.inference(self.pose_session, tensor)
        keypoints, scores = self.pose_module.postprocess(output, (model_w, model_h), center, scale)
        return np.asarray(keypoints[0], np.float32), np.asarray(scores[0], np.float32)

    def _face(self, crop):
        rgb = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_BGR2RGB)
        tensor = ((rgb.astype(np.float32) / 255.0 - self.mean) / self.std)
        tensor = np.transpose(tensor, (2, 0, 1))[None].astype(np.float32)
        logits = np.asarray(self.face_session.run(None, {self.face_input: tensor})[0], np.float32)
        logits -= np.max(logits, axis=1, keepdims=True)
        probability = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
        return float(probability[0, 1])

    def reset(self):
        self.posture.reset()
        self.face_policy.reset()
        self.head_localizer.reset()

    def infer(self, frame):
        baby, baby_confidence, bbox = self._detect(frame)
        if not baby:
            self.reset()
            return {"baby_present": False, "baby_confidence": baby_confidence,
                    "posture": None, "face": None}

        posture_crop, exact_box = exact_crop(frame, bbox)
        keypoints, scores = self._pose(posture_crop)
        feature = official_feature(keypoints, scores)
        probabilities = None
        if feature is not None:
            with torch.no_grad():
                probabilities = self.official(torch.from_numpy(feature).reshape(1, 24))[0].detach().cpu().numpy()
        core_min = float(np.min(scores[[5, 6, 11, 12]]))
        posture = self.posture.predict(probabilities, core_min)
        if probabilities is not None:
            posture["official_probabilities"] = [float(v) for v in probabilities]

        face_roi, expanded_box = expanded_crop(frame, bbox)
        # Reuse the single pose inference by mapping keypoints through frame space.
        mapped = keypoints.copy()
        mapped[:, 0] += exact_box[0] - expanded_box[0]
        mapped[:, 1] += exact_box[1] - expanded_box[1]
        head = self.head_localizer.locate(face_roi.shape, mapped, scores)
        if head is None:
            face_confirmed = self.face_policy.update(None)
            face = {"raw_label": "UNKNOWN", "p_covered": None,
                    "confirmed": face_confirmed, "head_roi": None}
        else:
            p_covered = self._face(crop_head(face_roi, head))
            raw = p_covered >= self.face_threshold
            face_confirmed = self.face_policy.update(raw)
            face = {"raw_label": "COVERED" if raw else "CLEAR", "p_covered": p_covered,
                    "confirmed": face_confirmed, "head_roi": head.as_dict(),
                    "expanded_baby_box": expanded_box}
        return {"baby_present": True, "baby_confidence": baby_confidence,
                "baby_box": exact_box, "posture": posture, "face": face}
