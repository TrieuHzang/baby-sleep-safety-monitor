#!/usr/bin/env python3

from pathlib import Path
import ast
import csv
import hashlib
import json
import shutil

import joblib


ROOT = Path(
    "/home/pi4/real_baby_unified_v31"
)

V31_ROOT = Path(
    "/home/pi4/posture_candidate_v3"
)

CURRENT = Path(
    "/home/pi4/baby_monitor_runtime_v1"
)

OUT = (
    ROOT
    / "evidence"
    / "step257a"
)

MODEL_OUT = (
    ROOT
    / "models"
)

RUNTIME_OUT = (
    ROOT
    / "runtime"
)

CONFIG_OUT = (
    ROOT
    / "config"
)


# =====================================================================
# FROZEN ARTIFACTS
# =====================================================================

V31_MODEL = (
    V31_ROOT
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v3_1.joblib"
)

EXPECTED_V31_SHA = (
    "91d1f1907c7636405dad04f12b1e8356"
    "629441a21ffabb46c9629ddec4aae828"
)

V31_FREEZE_LOCK = (
    V31_ROOT
    / "evidence"
    / "step250e_freeze_candidate_v3_1"
    / "CANDIDATE_V3_1_FREEZE_LOCK.json"
)

BABY_MODEL = (
    CURRENT
    / "models"
    / "baby_detector_v4.onnx"
)

EXPECTED_BABY_SHA = (
    "8d0437ff61781a7c4db7a22794c3ae96"
    "627c39553bdc74ed4690011e02d187dd"
)

POSE_MODEL = (
    CURRENT
    / "models"
    / "rtmpose_m_body17_256x192.onnx"
)

EXPECTED_POSE_SHA = (
    "5c0a4bf67953e6d2ac43ce15e77dc9d"
    "5d354ae18430a47d2c5963a7bc5683e3c"
)

POSE_HELPER = (
    CURRENT
    / "models"
    / "rtmpose_helper.py"
)

HEAD_ROI = (
    CURRENT
    / "runtime"
    / "head_roi.py"
)

VISION_ENGINE_OLD = (
    CURRENT
    / "runtime"
    / "vision_engine.py"
)

SYSTEM_CONFIG = (
    CURRENT
    / "config"
    / "system_config.json"
)

FINAL_MANIFEST = (
    CURRENT
    / "FINAL_DEPLOYMENT_MANIFEST.json"
)


EXPECTED_FACE_SHA = (
    "5965e7a95eb9c966a183684bcf7da162"
    "550971d62ced82490dae767d44b9f08a"
)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            b = f.read(
                1024 * 1024
            )

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def require(path):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


def copy_exact(
    src,
    dst,
):

    require(src)

    dst.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        src,
        dst
    )

    if sha256(src) != sha256(dst):

        raise RuntimeError(
            f"Copy hash mismatch:\n"
            f"{src}\n{dst}"
        )


# =====================================================================
# FIND FACE MODEL FROM CURRENT FROZEN CONFIG
# =====================================================================

require(
    SYSTEM_CONFIG
)

cfg = json.loads(
    SYSTEM_CONFIG.read_text(
        encoding="utf-8"
    )
)

face_rel = (
    cfg[
        "models"
    ][
        "face"
    ][
        "path"
    ]
)

FACE_MODEL = (
    CURRENT
    /
    face_rel
)


# =====================================================================
# SOURCE SCAN
# =====================================================================

KEYWORDS = [
    "body8",
    "torso",
    "normalize",
    "normalise",
    "localizer",
    "full_frame",
    "full-frame",
    "predict_proba",
    "core_threshold",
    "core_min",
    "temporal",
    "120",
    "5, 6, 11, 12",
    "13, 14, 15, 16",
]


def source_candidates():

    rows = []

    for path in V31_ROOT.rglob(
        "*.py"
    ):

        try:

            text = path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

        except Exception:

            continue

        lower = text.lower()

        hits = {
            k:
                lower.count(
                    k.lower()
                )
            for k in KEYWORDS
        }

        score = sum(
            hits.values()
        )

        if score == 0:
            continue

        functions = []

        try:

            tree = ast.parse(
                text,
                filename=str(path)
            )

            for node in ast.walk(
                tree
            ):

                if isinstance(
                    node,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.ClassDef,
                    )
                ):

                    start = int(
                        getattr(
                            node,
                            "lineno",
                            0
                        )
                    )

                    end = int(
                        getattr(
                            node,
                            "end_lineno",
                            start
                        )
                    )

                    segment = "\n".join(
                        text.splitlines()[
                            max(
                                0,
                                start - 1
                            ):
                            end
                        ]
                    ).lower()

                    if any(
                        term.lower()
                        in
                        segment
                        for term in KEYWORDS
                    ):

                        functions.append(
                            {
                                "name":
                                    node.name,

                                "kind":
                                    type(
                                        node
                                    ).__name__,

                                "start":
                                    start,

                                "end":
                                    end,
                            }
                        )

        except SyntaxError:

            pass

        rows.append({
            "path":
                str(path),

            "sha256":
                sha256(path),

            "score":
                score,

            "hits":
                hits,

            "functions":
                functions,
        })

    rows.sort(
        key=lambda x:
            (
                x[
                    "score"
                ],
                len(
                    x[
                        "functions"
                    ]
                ),
            ),
        reverse=True
    )

    return rows


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 120)

    print(
        "STEP257A-1 - EXACT POSTURE V3.1 "
        "+ FACE V2 INTEGRATION CONTRACT AUDIT"
    )

    print("=" * 120)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    CONFIG_OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------------------
    # Required artifacts
    # -----------------------------------------------------------------

    for p in [
        V31_MODEL,
        V31_FREEZE_LOCK,
        BABY_MODEL,
        POSE_MODEL,
        POSE_HELPER,
        FACE_MODEL,
        HEAD_ROI,
        VISION_ENGINE_OLD,
        FINAL_MANIFEST,
    ]:

        require(p)

    v31_sha = sha256(
        V31_MODEL
    )

    baby_sha = sha256(
        BABY_MODEL
    )

    pose_sha = sha256(
        POSE_MODEL
    )

    face_sha = sha256(
        FACE_MODEL
    )

    if (
        v31_sha
        !=
        EXPECTED_V31_SHA
    ):

        raise RuntimeError(
            "\nV3.1 MODEL HASH MISMATCH\n"
            f"Expected: {EXPECTED_V31_SHA}\n"
            f"Actual  : {v31_sha}"
        )

    if (
        baby_sha
        !=
        EXPECTED_BABY_SHA
    ):

        raise RuntimeError(
            "Baby V4 hash mismatch."
        )

    if (
        pose_sha
        !=
        EXPECTED_POSE_SHA
    ):

        raise RuntimeError(
            "RTMPose hash mismatch."
        )

    if (
        face_sha
        !=
        EXPECTED_FACE_SHA
    ):

        raise RuntimeError(
            "\nFace V2 hash mismatch.\n"
            f"Expected: {EXPECTED_FACE_SHA}\n"
            f"Actual  : {face_sha}"
        )

    # -----------------------------------------------------------------
    # V3.1 joblib contract
    # -----------------------------------------------------------------

    model = joblib.load(
        V31_MODEL
    )

    model_info = {
        "type":
            (
                type(
                    model
                ).__module__
                +
                "."
                +
                type(
                    model
                ).__name__
            ),

        "n_features_in":
            (
                int(
                    model.n_features_in_
                )
                if hasattr(
                    model,
                    "n_features_in_"
                )
                else None
            ),

        "classes":
            (
                [
                    str(x)
                    for x in
                    model.classes_
                ]
                if hasattr(
                    model,
                    "classes_"
                )
                else None
            ),

        "pipeline_steps":
            [],
    }

    if hasattr(
        model,
        "steps"
    ):

        for name, obj in model.steps:

            model_info[
                "pipeline_steps"
            ].append({
                "name":
                    name,

                "type":
                    (
                        type(
                            obj
                        ).__module__
                        +
                        "."
                        +
                        type(
                            obj
                        ).__name__
                    ),

                "n_features_in":
                    (
                        int(
                            obj.n_features_in_
                        )
                        if hasattr(
                            obj,
                            "n_features_in_"
                        )
                        else None
                    ),
            })

    # -----------------------------------------------------------------
    # Alert policy
    # -----------------------------------------------------------------

    final_manifest = json.loads(
        FINAL_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    alert_policy = (
        final_manifest.get(
            "alert_policy",
            {}
        )
    )

    if (
        alert_policy.get(
            "PRONE"
        )
        is not False
    ):

        raise RuntimeError(
            "Current PRONE alert is not OFF."
        )

    if (
        alert_policy.get(
            "FACE_COVERED"
        )
        is not False
    ):

        raise RuntimeError(
            "Current FACE_COVERED alert is not OFF."
        )

    # -----------------------------------------------------------------
    # Scan exact Candidate V3.1 source
    # -----------------------------------------------------------------

    candidates = source_candidates()

    source_json = (
        OUT
        / "V31_SOURCE_CANDIDATES.json"
    )

    source_json.write_text(
        json.dumps(
            candidates,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # -----------------------------------------------------------------
    # Prepare integration workspace using exact frozen copies
    # -----------------------------------------------------------------

    copy_exact(
        V31_MODEL,
        MODEL_OUT
        /
        "posture_v31.joblib"
    )

    copy_exact(
        BABY_MODEL,
        MODEL_OUT
        /
        "baby_detector_v4.onnx"
    )

    copy_exact(
        POSE_MODEL,
        MODEL_OUT
        /
        "rtmpose_m_body17_256x192.onnx"
    )

    copy_exact(
        POSE_HELPER,
        MODEL_OUT
        /
        "rtmpose_helper.py"
    )

    copy_exact(
        FACE_MODEL,
        MODEL_OUT
        /
        "face_v2.onnx"
    )

    copy_exact(
        HEAD_ROI,
        RUNTIME_OUT
        /
        "head_roi.py"
    )

    # -----------------------------------------------------------------
    # Hard OFF integration policy
    # -----------------------------------------------------------------

    policy = {
        "candidate":
            "REAL_INFANT_UNIFIED_V31_FACE_V2",

        "scope":
            "INTEGRATION_FUNCTIONAL_ONLY",

        "posture": {
            "candidate":
                "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1",

            "model_sha256":
                EXPECTED_V31_SHA,

            "classifier_threshold":
                0.5,

            "decision_rate_hz":
                4.0,

            "window_frames":
                5,

            "feature_dim_per_frame":
                24,

            "window_feature_dim":
                120,

            "body8_indices": [
                5,
                6,
                11,
                12,
                13,
                14,
                15,
                16,
            ],

            "core_indices": [
                5,
                6,
                11,
                12,
            ],

            "core_min_threshold":
                0.15,

            "localizer":
                "C",

            "alert_enabled":
                False,
        },

        "face": {
            "candidate":
                "FACE_V2",

            "model_sha256":
                EXPECTED_FACE_SHA,

            "threshold":
                float(
                    cfg[
                        "face"
                    ][
                        "threshold"
                    ]
                ),

            "head_roi":
                "DYNAMIC_RTMPOSE_HEAD_ROI",

            "confirm_count":
                3,

            "clear_count":
                3,

            "alert_enabled":
                False,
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
        },

        "telegram_from_this_runtime":
            False,

        "models_changed":
            False,

        "training_performed":
            False,

        "fresh_test_used":
            False,

        "independent_validation_claim":
            False,
    }

    policy_path = (
        CONFIG_OUT
        /
        "integration_policy.json"
    )

    policy_path.write_text(
        json.dumps(
            policy,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # -----------------------------------------------------------------
    # Gate
    # -----------------------------------------------------------------

    gates = {
        "v31_model_hash":
            (
                v31_sha
                ==
                EXPECTED_V31_SHA
            ),

        "baby_v4_hash":
            (
                baby_sha
                ==
                EXPECTED_BABY_SHA
            ),

        "rtmpose_hash":
            (
                pose_sha
                ==
                EXPECTED_POSE_SHA
            ),

        "face_v2_hash":
            (
                face_sha
                ==
                EXPECTED_FACE_SHA
            ),

        "posture_input_is_120":
            (
                model_info[
                    "n_features_in"
                ]
                ==
                120
            ),

        "source_candidates_found":
            (
                len(
                    candidates
                )
                >
                0
            ),

        "prone_alert_off":
            (
                alert_policy.get(
                    "PRONE"
                )
                is False
            ),

        "face_alert_off":
            (
                alert_policy.get(
                    "FACE_COVERED"
                )
                is False
            ),
    }

    ready = all(
        gates.values()
    )

    result = {
        "step":
            "STEP257A_1",

        "status":
            (
                "EXACT_V31_CONTRACT_READY_FOR_INTEGRATION"
                if ready
                else
                "AUDIT_BLOCKED"
            ),

        "artifacts": {
            "v31_model": {
                "path":
                    str(
                        V31_MODEL
                    ),

                "sha256":
                    v31_sha,
            },

            "v31_freeze_lock": {
                "path":
                    str(
                        V31_FREEZE_LOCK
                    ),

                "sha256":
                    sha256(
                        V31_FREEZE_LOCK
                    ),
            },

            "baby_v4_sha256":
                baby_sha,

            "rtmpose_sha256":
                pose_sha,

            "face_v2_sha256":
                face_sha,

            "head_roi_sha256":
                sha256(
                    HEAD_ROI
                ),
        },

        "joblib_contract":
            model_info,

        "source_candidate_count":
            len(
                candidates
            ),

        "top_source_candidates":
            candidates[
                :12
            ],

        "current_alert_policy":
            alert_policy,

        "integration_policy":
            str(
                policy_path
            ),

        "gates":
            gates,

        "inference_performed":
            False,

        "training_performed":
            False,

        "fresh_test_used":
            False,

        "alert_sent":
            False,

        "next_action":
            (
                "STEP257A_2_BUILD_EXACT_UNIFIED_RUNTIME"
                if ready
                else
                "FIX_AUDIT_BLOCKER"
            ),
    }

    result_path = (
        OUT
        /
        "STEP257A1_CONTRACT_AUDIT.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 120)

    print(
        "STEP257A-1 RESULT"
    )

    print("=" * 120)

    print(
        "STATUS:",
        result[
            "status"
        ]
    )

    print()

    print(
        "V3.1 SHA256 :",
        v31_sha
    )

    print(
        "V3.1 TYPE   :",
        model_info[
            "type"
        ]
    )

    print(
        "INPUT DIM   :",
        model_info[
            "n_features_in"
        ]
    )

    print(
        "CLASSES     :",
        model_info[
            "classes"
        ]
    )

    print(
        "PIPELINE    :",
        model_info[
            "pipeline_steps"
        ]
    )

    print()

    print(
        "FACE V2 SHA :",
        face_sha
    )

    print(
        "FACE THRESH :",
        policy[
            "face"
        ][
            "threshold"
        ]
    )

    print()

    print(
        "PRONE alert       : OFF"
    )

    print(
        "FACE_COVERED alert: OFF"
    )

    print(
        "Telegram sent     : FALSE"
    )

    print()

    print(
        "TOP SOURCE CANDIDATES:"
    )

    for i, item in enumerate(
        candidates[
            :12
        ],
        start=1
    ):

        print(
            f"{i:02d}. "
            f"score={item['score']:3d} "
            f"{item['path']}"
        )

        for fn in item[
            "functions"
        ][
            :12
        ]:

            print(
                "      "
                f"{fn['kind']} "
                f"{fn['name']} "
                f"L{fn['start']}-L{fn['end']}"
            )

    print()

    print(
        "GATES:",
        gates
    )

    print()

    print(
        "RESULT:",
        result_path
    )

    print(
        "RESULT SHA256:",
        sha256(
            result_path
        )
    )

    print(
        "SOURCE INDEX:",
        source_json
    )

    print(
        "NEXT ACTION:",
        result[
            "next_action"
        ]
    )


if __name__ == "__main__":
    main()
