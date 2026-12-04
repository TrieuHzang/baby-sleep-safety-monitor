#!/usr/bin/env python3

from pathlib import Path
from collections import deque

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
import time

import cv2
import joblib
import numpy as np
import onnxruntime as ort

from ultralytics import YOLO


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(
    "/home/pi4/real_baby_unified_v31"
)

V31_ROOT = Path(
    "/home/pi4/posture_candidate_v3"
)

CURRENT = Path(
    "/home/pi4/baby_monitor_runtime_v1"
)

V31_MODEL = (
    V31_ROOT
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v3_1.joblib"
)

V31_SOURCE = (
    V31_ROOT
    / "runtime"
    / "step250b_evaluate_full_pipeline.py"
)

BABY_MODEL = (
    CURRENT
    / "models"
    / "baby_detector_v4.onnx"
)

POSE_MODEL = (
    CURRENT
    / "models"
    / "rtmpose_m_body17_256x192.onnx"
)

POSE_HELPER = (
    CURRENT
    / "models"
    / "rtmpose_helper.py"
)

FACE_MODEL = (
    ROOT
    / "models"
    / "face_v2.onnx"
)

CURRENT_VISION_ENGINE = (
    CURRENT
    / "runtime"
    / "vision_engine.py"
)

LOCK_PATH = (
    ROOT
    / "locks"
    / "STEP257A2_UNIFIED_RUNTIME_LOCK.json"
)


# =============================================================================
# FROZEN HASHES
# =============================================================================

EXPECTED_V31_SHA = (
    "91d1f1907c7636405dad04f12b1e8356"
    "629441a21ffabb46c9629ddec4aae828"
)

EXPECTED_BABY_SHA = (
    "8d0437ff61781a7c4db7a22794c3ae96"
    "627c39553bdc74ed4690011e02d187dd"
)

EXPECTED_POSE_SHA = (
    "5c0a4bf67953e6d2ac43ce15e77dc9d"
    "5d354ae18430a47d2c5963a7bc5683e3c"
)

EXPECTED_FACE_SHA = (
    "5965e7a95eb9c966a183684bcf7da162"
    "550971d62ced82490dae767d44b9f08a"
)


# =============================================================================
# FROZEN CONTRACT
# =============================================================================

POSTURE_THRESHOLD = 0.5

POSTURE_SAMPLE_HZ = 4.0

POSTURE_PERIOD_SEC = (
    1.0
    /
    POSTURE_SAMPLE_HZ
)

POSTURE_SEQUENCE_LENGTH = 5

POSTURE_FRAME_FEATURE_DIM = 24

POSTURE_SEQUENCE_FEATURE_DIM = 120

BODY8_IDS = [
    5,
    6,
    11,
    12,
    13,
    14,
    15,
    16,
]

CORE_IDS = [
    5,
    6,
    11,
    12,
]

CORE_MIN_THRESHOLD = 0.15

FACE_THRESHOLD = (
    0.5010843194322661
)

FACE_BABY_THRESHOLD = 0.020

BABY_INFER_FLOOR = 0.001


# =============================================================================
# HELPERS
# =============================================================================

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(
                block
            )

    return h.hexdigest()


def require(path):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


def load_module(
    name,
    path,
):

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path
        )
    )

    if (
        spec is None
        or
        spec.loader is None
    ):

        raise RuntimeError(
            f"Cannot load module: {path}"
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


# =============================================================================
# EXACT V3.1 POSTURE ADAPTER
#
# Không viết lại BODY8 / Localizer C.
# Sử dụng trực tiếp frozen development implementation:
#
# step250b_evaluate_full_pipeline.py
#   body8_feature()
#   extract_feature_c()
# =============================================================================

class ExactPostureV31:

    def __init__(
        self,
        detector,
        pose_module,
        pose_session,
    ):

        require(
            V31_MODEL
        )

        require(
            V31_SOURCE
        )

        self.payload = joblib.load(
            V31_MODEL
        )

        if not isinstance(
            self.payload,
            dict
        ):

            raise RuntimeError(
                "V3.1 payload must be dict."
            )

        if (
            self.payload.get(
                "candidate"
            )
            !=
            "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1"
        ):

            raise RuntimeError(
                "Unexpected V3.1 candidate."
            )

        self.model = (
            self.payload[
                "model"
            ]
        )

        if int(
            self.model.n_features_in_
        ) != 120:

            raise RuntimeError(
                "V3.1 classifier input != 120."
            )

        if float(
            self.payload[
                "threshold"
            ]
        ) != POSTURE_THRESHOLD:

            raise RuntimeError(
                "V3.1 threshold mismatch."
            )

        if float(
            self.payload[
                "sample_hz"
            ]
        ) != POSTURE_SAMPLE_HZ:

            raise RuntimeError(
                "V3.1 sample rate mismatch."
            )

        if int(
            self.payload[
                "sequence_length"
            ]
        ) != POSTURE_SEQUENCE_LENGTH:

            raise RuntimeError(
                "V3.1 sequence length mismatch."
            )

        if int(
            self.payload[
                "feature_dim"
            ]
        ) != POSTURE_SEQUENCE_FEATURE_DIM:

            raise RuntimeError(
                "V3.1 feature dim mismatch."
            )

        if (
            list(
                self.payload[
                    "body8_joint_ids"
                ]
            )
            !=
            BODY8_IDS
        ):

            raise RuntimeError(
                "BODY8 joint IDs mismatch."
            )

        if (
            list(
                self.payload[
                    "core_joint_ids"
                ]
            )
            !=
            CORE_IDS
        ):

            raise RuntimeError(
                "Core joint IDs mismatch."
            )

        if float(
            self.payload[
                "core_min_threshold"
            ]
        ) != CORE_MIN_THRESHOLD:

            raise RuntimeError(
                "Core threshold mismatch."
            )

        localizer = (
            self.payload[
                "localizer"
            ]
        )

        if (
            localizer[
                "policy"
            ]
            !=
            "C"
        ):

            raise RuntimeError(
                "Localizer is not C."
            )

        if float(
            localizer[
                "baby_proposal_threshold"
            ]
        ) != BABY_INFER_FLOOR:

            raise RuntimeError(
                "Baby proposal threshold mismatch."
            )

        self.source = load_module(
            "exact_v31_step250b",
            V31_SOURCE
        )

        for name in [
            "body8_feature",
            "extract_feature_c",
        ]:

            if not hasattr(
                self.source,
                name
            ):

                raise RuntimeError(
                    f"Missing exact V3.1 function: {name}"
                )

        self.extract_fn = (
            self.source
            .extract_feature_c
        )

        self.detector = detector

        self.pose_module = (
            pose_module
        )

        self.pose_session = (
            pose_session
        )

        self.buffer = deque(
            maxlen=
                POSTURE_SEQUENCE_LENGTH
        )

        self.last_sample_time = None

        self.last_result = {
            "state":
                "WARMUP",

            "p_prone":
                None,

            "valid_features":
                0,

            "updated":
                False,
        }

        self.prone_class_index = (
            self._find_prone_class()
        )

        self._validate_signature()


    def _find_prone_class(self):

        classes = list(
            self.model.classes_
        )

        for target in [
            1,
            "1",
            "PRONE",
            "prone",
        ]:

            for i, value in enumerate(
                classes
            ):

                if (
                    value == target
                    or
                    str(value)
                    ==
                    str(target)
                ):

                    return i

        raise RuntimeError(
            "Cannot identify PRONE class "
            f"from classes={classes}"
        )


    @staticmethod
    def recognized_parameters():

        return {
            "frame",
            "image",
            "img",

            "detector",
            "baby_detector",
            "yolo",
            "baby_model",

            "pose_module",
            "rtmpose_module",
            "pose_helper",
            "helper",

            "pose_session",
            "rtmpose_session",
            "pose_sess",
            "session",
        }


    def _validate_signature(self):

        sig = inspect.signature(
            self.extract_fn
        )

        unknown = []

        recognized = (
            self.recognized_parameters()
        )

        for param in (
            sig.parameters.values()
        ):

            if param.kind in {
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            }:

                continue

            if (
                param.name
                not in
                recognized
                and
                param.default
                is
                inspect.Parameter.empty
            ):

                unknown.append(
                    param.name
                )

        if unknown:

            raise RuntimeError(
                "\nUnsupported required "
                "extract_feature_c parameters.\n"
                f"Signature: {sig}\n"
                f"Unknown: {unknown}"
            )

        self.extract_signature = str(
            sig
        )


    def _exact_extract(
        self,
        frame,
    ):

        mapping = {
            "frame":
                frame,

            "image":
                frame,

            "img":
                frame,

            "detector":
                self.detector,

            "baby_detector":
                self.detector,

            "yolo":
                self.detector,

            "baby_model":
                self.detector,

            "pose_module":
                self.pose_module,

            "rtmpose_module":
                self.pose_module,

            "pose_helper":
                self.pose_module,

            "helper":
                self.pose_module,

            "pose_session":
                self.pose_session,

            "rtmpose_session":
                self.pose_session,

            "pose_sess":
                self.pose_session,

            "session":
                self.pose_session,
        }

        sig = inspect.signature(
            self.extract_fn
        )

        args = []

        kwargs = {}

        for param in (
            sig.parameters.values()
        ):

            if param.kind == (
                inspect.Parameter
                .VAR_POSITIONAL
            ):

                continue

            if param.kind == (
                inspect.Parameter
                .VAR_KEYWORD
            ):

                continue

            if param.name in mapping:

                value = mapping[
                    param.name
                ]

                if param.kind == (
                    inspect.Parameter
                    .POSITIONAL_ONLY
                ):

                    args.append(
                        value
                    )

                else:

                    kwargs[
                        param.name
                    ] = value

                continue

            if (
                param.default
                is
                inspect.Parameter.empty
            ):

                raise RuntimeError(
                    "Cannot resolve exact "
                    "extract_feature_c argument: "
                    +
                    param.name
                )

        return self.extract_fn(
            *args,
            **kwargs
        )


    @staticmethod
    def _parse_feature(
        result,
    ):

        if result is None:

            return (
                None,
                {}
            )

        if isinstance(
            result,
            dict
        ):

            feature = result.get(
                "feature"
            )

            if feature is None:

                return (
                    None,
                    result
                )

            if (
                "valid"
                in result
                and
                not bool(
                    result[
                        "valid"
                    ]
                )
            ):

                return (
                    None,
                    result
                )

            arr = np.asarray(
                feature,
                dtype=np.float32
            ).reshape(
                -1
            )

            return (
                arr,
                result
            )

        if isinstance(
            result,
            np.ndarray
        ):

            return (
                np.asarray(
                    result,
                    dtype=np.float32
                ).reshape(
                    -1
                ),
                {}
            )

        if isinstance(
            result,
            (
                tuple,
                list
            )
        ):

            for item in result:

                try:

                    arr = np.asarray(
                        item,
                        dtype=np.float32
                    ).reshape(
                        -1
                    )

                except Exception:

                    continue

                if arr.size == 24:

                    return (
                        arr,
                        {
                            "raw_return_type":
                                type(
                                    result
                                ).__name__,
                        }
                    )

        raise RuntimeError(
            "Unexpected exact V3.1 "
            "extract_feature_c return type: "
            +
            str(
                type(
                    result
                )
            )
        )


    def reset(self):

        self.buffer.clear()

        self.last_sample_time = None

        self.last_result = {
            "state":
                "WARMUP",

            "p_prone":
                None,

            "valid_features":
                0,

            "updated":
                False,
        }


    def update(
        self,
        frame,
        now=None,
        force=False,
    ):

        if now is None:

            now = time.monotonic()

        if (
            not force
            and
            self.last_sample_time
            is not None
            and
            (
                now
                -
                self.last_sample_time
            )
            <
            POSTURE_PERIOD_SEC
        ):

            result = dict(
                self.last_result
            )

            result[
                "updated"
            ] = False

            return result

        self.last_sample_time = now

        raw = self._exact_extract(
            frame
        )

        feature, metadata = (
            self._parse_feature(
                raw
            )
        )

        if feature is None:

            # Không ghép các frame bị đứt quãng
            # thành một sequence 5-frame giả.
            self.buffer.clear()

            self.last_result = {
                "state":
                    "UNKNOWN",

                "p_prone":
                    None,

                "valid_features":
                    0,

                "updated":
                    True,

                "localizer_meta":
                    self._safe_meta(
                        metadata
                    ),
            }

            return dict(
                self.last_result
            )

        if feature.size != (
            POSTURE_FRAME_FEATURE_DIM
        ):

            raise RuntimeError(
                "Exact per-frame BODY8 feature "
                f"must be 24-D, got {feature.size}"
            )

        if not np.isfinite(
            feature
        ).all():

            raise RuntimeError(
                "BODY8 feature contains NaN/Inf."
            )

        self.buffer.append(
            feature.copy()
        )

        if len(
            self.buffer
        ) < POSTURE_SEQUENCE_LENGTH:

            self.last_result = {
                "state":
                    "WARMUP",

                "p_prone":
                    None,

                "valid_features":
                    len(
                        self.buffer
                    ),

                "updated":
                    True,

                "localizer_meta":
                    self._safe_meta(
                        metadata
                    ),
            }

            return dict(
                self.last_result
            )

        sequence = np.concatenate(
            list(
                self.buffer
            )
        ).astype(
            np.float32
        )

        if sequence.size != (
            POSTURE_SEQUENCE_FEATURE_DIM
        ):

            raise RuntimeError(
                "Temporal BODY8 sequence "
                f"must be 120-D, got {sequence.size}"
            )

        probabilities = (
            self.model
            .predict_proba(
                sequence.reshape(
                    1,
                    -1
                )
            )[0]
        )

        p_prone = float(
            probabilities[
                self.prone_class_index
            ]
        )

        state = (
            "PRONE"
            if
            p_prone
            >=
            POSTURE_THRESHOLD
            else
            "SAFE"
        )

        self.last_result = {
            "state":
                state,

            "p_prone":
                p_prone,

            "valid_features":
                POSTURE_SEQUENCE_LENGTH,

            "updated":
                True,

            "localizer_meta":
                self._safe_meta(
                    metadata
                ),
        }

        return dict(
            self.last_result
        )


    @staticmethod
    def _safe_meta(
        metadata,
    ):

        if not isinstance(
            metadata,
            dict
        ):

            return {}

        result = {}

        for key in [
            "valid",
            "localizer",
            "source",
            "mode",
            "fallback",
            "pose_source",
            "baby_confidence",
            "core_min",
        ]:

            if key not in metadata:
                continue

            value = metadata[
                key
            ]

            if isinstance(
                value,
                (
                    str,
                    int,
                    float,
                    bool,
                    type(None),
                )
            ):

                result[
                    key
                ] = value

        return result


# =============================================================================
# FACE V2 BRANCH
#
# Helper geometry / temporal policy được lấy trực tiếp từ
# baby_monitor_runtime_v1/runtime/vision_engine.py
# =============================================================================

class ExactFaceV2Branch:

    def __init__(
        self,
        detector,
        pose_module,
        pose_session,
        current_helpers,
    ):

        self.detector = detector

        self.pose_module = (
            pose_module
        )

        self.pose_session = (
            pose_session
        )

        self.helpers = (
            current_helpers
        )

        required = [
            "exact_crop",
            "expanded_crop",
            "crop_head",
            "DynamicHeadLocalizer",
            "ConsecutiveFacePolicy",
        ]

        for name in required:

            if not hasattr(
                self.helpers,
                name
            ):

                raise RuntimeError(
                    "Current Face V2 helper "
                    f"missing: {name}"
                )

        self.face_session = (
            ort.InferenceSession(
                str(
                    FACE_MODEL
                ),
                providers=[
                    "CPUExecutionProvider"
                ],
            )
        )

        self.face_input = (
            self.face_session
            .get_inputs()[0]
            .name
        )

        self.face_policy = (
            self.helpers
            .ConsecutiveFacePolicy()
        )

        self.head_localizer = (
            self.helpers
            .DynamicHeadLocalizer()
        )

        self.mean = np.asarray(
            [
                0.485,
                0.456,
                0.406,
            ],
            dtype=np.float32
        ).reshape(
            1,
            1,
            3
        )

        self.std = np.asarray(
            [
                0.229,
                0.224,
                0.225,
            ],
            dtype=np.float32
        ).reshape(
            1,
            1,
            3
        )


    def reset(self):

        self.face_policy.reset()

        self.head_localizer.reset()


    def _detect(
        self,
        frame,
    ):

        output = (
            self.detector.predict(
                source=frame,
                imgsz=416,
                conf=BABY_INFER_FLOOR,
                verbose=False,
                device="cpu",
            )[0]
        )

        if (
            output.boxes is None
            or
            len(
                output.boxes
            )
            ==
            0
        ):

            return (
                False,
                0.0,
                None
            )

        confidence = (
            output.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )

        index = int(
            np.argmax(
                confidence
            )
        )

        score = float(
            confidence[
                index
            ]
        )

        box = (
            output.boxes.xyxy[
                index
            ]
            .detach()
            .cpu()
            .numpy()
        )

        return (
            score
            >=
            FACE_BABY_THRESHOLD,
            score,
            box,
        )


    def _pose(
        self,
        crop,
    ):

        shape = (
            self.pose_session
            .get_inputs()[0]
            .shape
        )

        model_h = int(
            shape[2]
        )

        model_w = int(
            shape[3]
        )

        tensor, center, scale = (
            self.pose_module.preprocess(
                crop,
                (
                    model_w,
                    model_h
                )
            )
        )

        output = (
            self.pose_module.inference(
                self.pose_session,
                tensor
            )
        )

        keypoints, scores = (
            self.pose_module.postprocess(
                output,
                (
                    model_w,
                    model_h
                ),
                center,
                scale
            )
        )

        return (
            np.asarray(
                keypoints[0],
                np.float32
            ),

            np.asarray(
                scores[0],
                np.float32
            ),
        )


    def _classify_face(
        self,
        crop,
    ):

        rgb = cv2.cvtColor(
            cv2.resize(
                crop,
                (
                    224,
                    224
                )
            ),
            cv2.COLOR_BGR2RGB
        )

        tensor = (
            (
                rgb.astype(
                    np.float32
                )
                /
                255.0
                -
                self.mean
            )
            /
            self.std
        )

        tensor = np.transpose(
            tensor,
            (
                2,
                0,
                1
            )
        )[
            None
        ].astype(
            np.float32
        )

        logits = np.asarray(
            self.face_session.run(
                None,
                {
                    self.face_input:
                        tensor
                }
            )[0],
            np.float32
        )

        logits -= np.max(
            logits,
            axis=1,
            keepdims=True
        )

        probability = (
            np.exp(
                logits
            )
            /
            np.sum(
                np.exp(
                    logits
                ),
                axis=1,
                keepdims=True
            )
        )

        return float(
            probability[
                0,
                1
            ]
        )


    def update(
        self,
        frame,
    ):

        baby, confidence, bbox = (
            self._detect(
                frame
            )
        )

        if not baby:

            self.reset()

            return {
                "baby_present":
                    False,

                "baby_confidence":
                    confidence,

                "raw_label":
                    "UNKNOWN",

                "p_covered":
                    None,

                "confirmed":
                    False,

                "head_roi":
                    None,
            }

        posture_crop, exact_box = (
            self.helpers
            .exact_crop(
                frame,
                bbox
            )
        )

        keypoints, scores = (
            self._pose(
                posture_crop
            )
        )

        face_roi, expanded_box = (
            self.helpers
            .expanded_crop(
                frame,
                bbox
            )
        )

        mapped = (
            keypoints.copy()
        )

        mapped[
            :,
            0
        ] += (
            exact_box[0]
            -
            expanded_box[0]
        )

        mapped[
            :,
            1
        ] += (
            exact_box[1]
            -
            expanded_box[1]
        )

        head = (
            self.head_localizer.locate(
                face_roi.shape,
                mapped,
                scores
            )
        )

        if head is None:

            confirmed = (
                self.face_policy
                .update(
                    None
                )
            )

            return {
                "baby_present":
                    True,

                "baby_confidence":
                    confidence,

                "baby_box":
                    [
                        int(v)
                        for v in
                        exact_box
                    ],

                "raw_label":
                    "UNKNOWN",

                "p_covered":
                    None,

                "confirmed":
                    bool(
                        confirmed
                    ),

                "head_roi":
                    None,
            }

        head_crop = (
            self.helpers
            .crop_head(
                face_roi,
                head
            )
        )

        p_covered = (
            self._classify_face(
                head_crop
            )
        )

        raw_risk = (
            p_covered
            >=
            FACE_THRESHOLD
        )

        confirmed = (
            self.face_policy
            .update(
                raw_risk
            )
        )

        return {
            "baby_present":
                True,

            "baby_confidence":
                confidence,

            "baby_box":
                [
                    int(v)
                    for v in
                    exact_box
                ],

            "raw_label":
                (
                    "COVERED"
                    if raw_risk
                    else
                    "CLEAR"
                ),

            "p_covered":
                p_covered,

            "confirmed":
                bool(
                    confirmed
                ),

            "head_roi":
                head.as_dict(),

            "expanded_baby_box":
                [
                    int(v)
                    for v in
                    expanded_box
                ],
        }


# =============================================================================
# UNIFIED ENGINE
# =============================================================================

class UnifiedRealInfantVisionV31:

    def __init__(self):

        # -------------------------------------------------------------
        # Integrity
        # -------------------------------------------------------------

        artifacts = {
            V31_MODEL:
                EXPECTED_V31_SHA,

            BABY_MODEL:
                EXPECTED_BABY_SHA,

            POSE_MODEL:
                EXPECTED_POSE_SHA,

            FACE_MODEL:
                EXPECTED_FACE_SHA,
        }

        for path, expected in (
            artifacts.items()
        ):

            require(
                path
            )

            actual = sha256(
                path
            )

            if actual != expected:

                raise RuntimeError(
                    "\nFrozen artifact "
                    "hash mismatch:\n"
                    f"{path}\n"
                    f"Expected: {expected}\n"
                    f"Actual  : {actual}"
                )

        require(
            V31_SOURCE
        )

        require(
            POSE_HELPER
        )

        require(
            CURRENT_VISION_ENGINE
        )

        # -------------------------------------------------------------
        # Existing helper modules
        # -------------------------------------------------------------

        current_runtime = str(
            CURRENT
            /
            "runtime"
        )

        if current_runtime not in sys.path:

            sys.path.insert(
                0,
                current_runtime
            )

        self.pose_module = (
            load_module(
                "rtmpose_helper_v31",
                POSE_HELPER
            )
        )

        self.pose_session = (
            self.pose_module
            .build_session(
                str(
                    POSE_MODEL
                ),
                "cpu"
            )
        )

        self.current_helpers = (
            load_module(
                "current_vision_helpers_v31",
                CURRENT_VISION_ENGINE
            )
        )

        # -------------------------------------------------------------
        # Shared frozen Baby V4 object
        # -------------------------------------------------------------

        self.detector = YOLO(
            str(
                BABY_MODEL
            ),
            task="detect"
        )

        # -------------------------------------------------------------
        # Branches
        # -------------------------------------------------------------

        self.posture = (
            ExactPostureV31(
                detector=
                    self.detector,

                pose_module=
                    self.pose_module,

                pose_session=
                    self.pose_session,
            )
        )

        self.face = (
            ExactFaceV2Branch(
                detector=
                    self.detector,

                pose_module=
                    self.pose_module,

                pose_session=
                    self.pose_session,

                current_helpers=
                    self.current_helpers,
            )
        )


    def reset(self):

        self.posture.reset()

        self.face.reset()


    @staticmethod
    def _unify(
        posture,
        face,
    ):

        posture_risk = (
            posture.get(
                "state"
            )
            ==
            "PRONE"
        )

        face_risk = bool(
            face.get(
                "confirmed",
                False
            )
        )

        if (
            posture_risk
            and
            face_risk
        ):

            return "MULTI_RISK"

        if posture_risk:

            return "PRONE"

        if face_risk:

            return "FACE_COVERED"

        if (
            posture.get(
                "state"
            )
            ==
            "WARMUP"
        ):

            return "WARMUP"

        if (
            posture.get(
                "state"
            )
            ==
            "UNKNOWN"
            and
            not face.get(
                "baby_present",
                False
            )
        ):

            return "NO_BABY"

        if (
            posture.get(
                "state"
            )
            ==
            "UNKNOWN"
        ):

            return "UNKNOWN"

        return "NORMAL"


    def infer(
        self,
        frame,
        now=None,
        force_posture=False,
    ):

        if now is None:

            now = time.monotonic()

        posture = (
            self.posture.update(
                frame,
                now=now,
                force=force_posture
            )
        )

        face = (
            self.face.update(
                frame
            )
        )

        unified = (
            self._unify(
                posture,
                face
            )
        )

        # -------------------------------------------------------------
        # HARD SAFETY POLICY
        #
        # Integration only.
        # Không phát Telegram từ runtime này.
        # -------------------------------------------------------------

        return {
            "candidate":
                "REAL_INFANT_UNIFIED_V31_FACE_V2",

            "unified_state":
                unified,

            "posture":
                posture,

            "face":
                face,

            "alerts": {
                "PRONE":
                    False,

                "FACE_COVERED":
                    False,

                "MULTI_RISK":
                    False,
            },

            "telegram_allowed":
                False,

            "validation_scope":
                "INTEGRATION_FUNCTIONAL_ONLY",
        }


# =============================================================================
# SELF TEST — NO INFERENCE
# =============================================================================

def self_test():

    print("=" * 120)

    print(
        "STEP257A-2 - BUILD EXACT "
        "POSTURE V3.1 + FACE V2 UNIFIED RUNTIME"
    )

    print("=" * 120)

    engine = (
        UnifiedRealInfantVisionV31()
    )

    payload = (
        engine.posture.payload
    )

    pipeline = (
        payload[
            "model"
        ]
    )

    source_sha = sha256(
        V31_SOURCE
    )

    helper_sha = sha256(
        CURRENT_VISION_ENGINE
    )

    runtime_sha = sha256(
        Path(
            __file__
        )
    )

    checks = {
        "v31_sha":
            (
                sha256(
                    V31_MODEL
                )
                ==
                EXPECTED_V31_SHA
            ),

        "baby_sha":
            (
                sha256(
                    BABY_MODEL
                )
                ==
                EXPECTED_BABY_SHA
            ),

        "pose_sha":
            (
                sha256(
                    POSE_MODEL
                )
                ==
                EXPECTED_POSE_SHA
            ),

        "face_sha":
            (
                sha256(
                    FACE_MODEL
                )
                ==
                EXPECTED_FACE_SHA
            ),

        "candidate_v31":
            (
                payload[
                    "candidate"
                ]
                ==
                "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1"
            ),

        "pipeline_input_120":
            (
                int(
                    pipeline.n_features_in_
                )
                ==
                120
            ),

        "sample_hz_4":
            (
                float(
                    payload[
                        "sample_hz"
                    ]
                )
                ==
                4.0
            ),

        "sequence_5":
            (
                int(
                    payload[
                        "sequence_length"
                    ]
                )
                ==
                5
            ),

        "threshold_05":
            (
                float(
                    payload[
                        "threshold"
                    ]
                )
                ==
                0.5
            ),

        "localizer_c":
            (
                payload[
                    "localizer"
                ][
                    "policy"
                ]
                ==
                "C"
            ),

        "proposal_0001":
            (
                float(
                    payload[
                        "localizer"
                    ][
                        "baby_proposal_threshold"
                    ]
                )
                ==
                0.001
            ),

        "exact_extract_imported":
            (
                engine.posture
                .extract_fn
                is not None
            ),

        "face_threshold":
            (
                FACE_THRESHOLD
                ==
                0.5010843194322661
            ),

        "prone_alert_off":
            True,

        "face_alert_off":
            True,

        "telegram_off":
            True,
    }

    passed = all(
        checks.values()
    )

    if not passed:

        raise RuntimeError(
            f"STEP257A-2 self-test FAIL: "
            f"{checks}"
        )

    lock = {
        "step":
            "STEP257A_2",

        "status":
            "REAL_INFANT_V31_FACE_V2_UNIFIED_RUNTIME_READY",

        "candidate":
            "REAL_INFANT_UNIFIED_V31_FACE_V2",

        "scope":
            "INTEGRATION_FUNCTIONAL_ONLY",

        "posture": {
            "candidate":
                payload[
                    "candidate"
                ],

            "artifact":
                str(
                    V31_MODEL
                ),

            "sha256":
                sha256(
                    V31_MODEL
                ),

            "exact_source":
                str(
                    V31_SOURCE
                ),

            "exact_source_sha256":
                source_sha,

            "extract_feature_signature":
                engine.posture
                .extract_signature,

            "feature":
                payload[
                    "feature"
                ],

            "sample_hz":
                payload[
                    "sample_hz"
                ],

            "sequence_length":
                payload[
                    "sequence_length"
                ],

            "feature_dim":
                payload[
                    "feature_dim"
                ],

            "threshold":
                payload[
                    "threshold"
                ],

            "localizer":
                payload[
                    "localizer"
                ],

            "implementation_rewritten":
                False,

            "exact_step250b_functions_reused":
                True,
        },

        "face": {
            "candidate":
                "FACE_V2",

            "artifact":
                str(
                    FACE_MODEL
                ),

            "sha256":
                sha256(
                    FACE_MODEL
                ),

            "threshold":
                FACE_THRESHOLD,

            "dynamic_head_roi":
                True,

            "current_helper_source":
                str(
                    CURRENT_VISION_ENGINE
                ),

            "current_helper_sha256":
                helper_sha,
        },

        "unified_states": [
            "NO_BABY",
            "WARMUP",
            "NORMAL",
            "PRONE",
            "FACE_COVERED",
            "MULTI_RISK",
            "UNKNOWN",
        ],

        "alert_policy": {
            "PRONE":
                False,

            "FACE_COVERED":
                False,

            "MULTI_RISK":
                False,

            "telegram_allowed":
                False,
        },

        "runtime": {
            "path":
                str(
                    Path(
                        __file__
                    )
                ),

            "sha256":
                runtime_sha,
        },

        "checks":
            checks,

        "inference_performed":
            False,

        "fresh_test_used":
            False,

        "training_performed":
            False,

        "model_mutated":
            False,

        "alert_sent":
            False,

        "next_action":
            "STEP257B_CONTROLLED_UNIFIED_RUNTIME_SMOKE",
    }

    LOCK_PATH.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "V3.1 candidate     :",
        payload[
            "candidate"
        ]
    )

    print(
        "V3.1 model SHA     :",
        sha256(
            V31_MODEL
        )
    )

    print(
        "V3.1 input dim     :",
        pipeline.n_features_in_
    )

    print(
        "V3.1 sample rate   :",
        payload[
            "sample_hz"
        ]
    )

    print(
        "V3.1 sequence      :",
        payload[
            "sequence_length"
        ]
    )

    print(
        "V3.1 threshold     :",
        payload[
            "threshold"
        ]
    )

    print(
        "V3.1 localizer     :",
        payload[
            "localizer"
        ][
            "policy"
        ]
    )

    print(
        "extract_feature_c  :",
        engine.posture
        .extract_signature
    )

    print()

    print(
        "Face V2 SHA        :",
        sha256(
            FACE_MODEL
        )
    )

    print(
        "Face threshold     :",
        FACE_THRESHOLD
    )

    print(
        "Dynamic head ROI   : TRUE"
    )

    print()

    print(
        "PRONE alert        : OFF"
    )

    print(
        "FACE_COVERED alert : OFF"
    )

    print(
        "MULTI_RISK alert   : OFF"
    )

    print(
        "Telegram allowed   : FALSE"
    )

    print()

    print(
        "Inference performed: FALSE"
    )

    print(
        "Fresh test used    : FALSE"
    )

    print(
        "Model mutated      : FALSE"
    )

    print()

    print(
        "CHECKS:",
        checks
    )

    print()

    print("=" * 120)

    print(
        "STEP257A-2 RESULT"
    )

    print("=" * 120)

    print(
        "STATUS:",
        lock[
            "status"
        ]
    )

    print(
        "LOCK:",
        LOCK_PATH
    )

    print(
        "LOCK SHA256:",
        sha256(
            LOCK_PATH
        )
    )

    print(
        "NEXT ACTION:",
        lock[
            "next_action"
        ]
    )


def main():

    parser = (
        argparse.ArgumentParser()
    )

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.self_test:

        parser.error(
            "STEP257A-2 currently permits "
            "--self-test only. "
            "No live inference in this step."
        )

    self_test()


if __name__ == "__main__":

    main()
