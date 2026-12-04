#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/home/pi4/posture_candidate_v2")

SOURCE_MODEL = (
    ROOT
    / "models"
    / "posture_direct_temporal_logreg_v2.joblib"
)

FROZEN_MODEL = (
    ROOT
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v2.joblib"
)

STEP245A_SUMMARY = (
    ROOT
    / "data"
    / "pose_sequences"
    / "summary.json"
)

STEP245B_SUMMARY = (
    ROOT
    / "results"
    / "step245b_direct_temporal_logreg"
    / "summary.json"
)

STEP245E_SUMMARY = (
    ROOT
    / "results"
    / "step245e_compare_body8_all17"
    / "summary.json"
)

MANIFEST = (
    ROOT
    / "data"
    / "development_v3"
    / "manifest.csv"
)

DATA_NPZ = (
    ROOT
    / "data"
    / "pose_sequences"
    / "development_v3_pose_sequences.npz"
)

EXTRACTOR = (
    ROOT
    / "runtime"
    / "step245a_build_pose_sequences.py"
)

TRAINER = (
    ROOT
    / "runtime"
    / "step245b_direct_temporal_logreg.py"
)

COMPARATOR = (
    ROOT
    / "runtime"
    / "step245e_compare_body8_all17.py"
)

OUT = (
    ROOT
    / "evidence"
    / "candidate_v2_freeze"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def load_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def require(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)


def main():

    print("=" * 100)
    print("STEP245F - FREEZE POSTURE CANDIDATE V2")
    print("=" * 100)

    required = [
        SOURCE_MODEL,
        STEP245A_SUMMARY,
        STEP245B_SUMMARY,
        STEP245E_SUMMARY,
        MANIFEST,
        DATA_NPZ,
        EXTRACTOR,
        TRAINER,
        COMPARATOR,
    ]

    for path in required:
        require(path)

    b = load_json(
        STEP245B_SUMMARY
    )

    e = load_json(
        STEP245E_SUMMARY
    )

    # ------------------------------------------------------------------
    # Verify development gate
    # ------------------------------------------------------------------

    if b.get("gate") != "PASS":
        raise RuntimeError(
            "STEP245B development gate is not PASS."
        )

    if b.get("fresh_test2_used") is not False:
        raise RuntimeError(
            "Fresh TEST2 isolation failure in STEP245B."
        )

    if e.get("fresh_test2_used") is not False:
        raise RuntimeError(
            "Fresh TEST2 isolation failure in STEP245E."
        )

    metrics = b[
        "sequence_metrics"
    ]

    worst = b[
        "session_metrics"
    ][
        "worst_session"
    ]

    # ------------------------------------------------------------------
    # Verify BODY8 remained preferred after fair comparison
    # ------------------------------------------------------------------

    body8 = e["body8"]
    all17 = e["all17"]

    if (
        body8["balanced_accuracy"]
        <
        all17["balanced_accuracy"]
    ):
        raise RuntimeError(
            "BODY8 is not superior in STEP245E."
        )

    # ------------------------------------------------------------------
    # Freeze model
    # ------------------------------------------------------------------

    if FROZEN_MODEL.exists():

        source_hash = sha256(
            SOURCE_MODEL
        )

        frozen_hash = sha256(
            FROZEN_MODEL
        )

        if source_hash != frozen_hash:
            raise RuntimeError(
                "Frozen model already exists with a different hash. "
                "Refusing overwrite."
            )

        print(
            "Frozen model already exists and matches source."
        )

    else:

        shutil.copy2(
            SOURCE_MODEL,
            FROZEN_MODEL
        )

        print(
            "Frozen model created:",
            FROZEN_MODEL
        )

    # ------------------------------------------------------------------
    # Candidate config
    # ------------------------------------------------------------------

    candidate_config = {
        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V2",

        "status":
            "FROZEN_FOR_FRESH_TEST3",

        "task": {
            "labels": [
                "SAFE",
                "PRONE"
            ],

            "final_taxonomy":
                "BINARY_ONLY"
        },

        "pipeline": [
            "Baby Detector V4",
            "exact baby ROI",
            "RTMPose-M body17 256x192",
            "BODY8 keypoint selection",
            "trunk center normalization",
            "torso scale normalization",
            "body-axis canonical rotation",
            "5-frame temporal concatenation",
            "StandardScaler",
            "LogisticRegression",
            "threshold 0.5"
        ],

        "representation": {
            "joint_ids": [
                5, 6,
                11, 12,
                13, 14,
                15, 16
            ],

            "joint_names": [
                "left_shoulder",
                "right_shoulder",
                "left_hip",
                "right_hip",
                "left_knee",
                "right_knee",
                "left_ankle",
                "right_ankle"
            ],

            "values_per_joint": [
                "x_normalized",
                "y_normalized",
                "confidence"
            ],

            "per_frame_dimension":
                24,

            "sequence_length":
                5,

            "sample_hz":
                4.0,

            "sequence_dimension":
                120,

            "sequence_span_seconds":
                1.0
        },

        "quality_gate": {
            "baby_confidence_min":
                0.020,

            "pose_core_joint_ids": [
                5, 6, 11, 12
            ],

            "pose_core_min_score":
                0.15
        },

        "classifier": {
            "type":
                "LogisticRegression",

            "C":
                1.0,

            "solver":
                "liblinear",

            "class_weight":
                "balanced",

            "threshold":
                0.5,

            "random_state":
                20261004
        },

        "development": {
            "validation":
                "Leave-One-Session-Out",

            "sequences":
                b["samples"]["total"],

            "safe_sequences":
                b["samples"]["safe"],

            "prone_sequences":
                b["samples"]["prone"],

            "sessions":
                b["samples"]["sessions"],

            "balanced_accuracy":
                metrics[
                    "balanced_accuracy"
                ],

            "safe_recall":
                metrics[
                    "safe_recall"
                ],

            "prone_recall":
                metrics[
                    "prone_recall"
                ],

            "confusion_matrix":
                metrics[
                    "confusion_matrix"
                ],

            "worst_session":
                worst,

            "gate":
                "PASS"
        },

        "representation_comparison": {
            "BODY8": {
                "balanced_accuracy":
                    body8[
                        "balanced_accuracy"
                    ],

                "safe_recall":
                    body8[
                        "safe_recall"
                    ],

                "prone_recall":
                    body8[
                        "prone_recall"
                    ],

                "worst_session":
                    body8[
                        "worst_session"
                    ]
            },

            "ALL17": {
                "decision":
                    "REJECT",

                "balanced_accuracy":
                    all17[
                        "balanced_accuracy"
                    ],

                "safe_recall":
                    all17[
                        "safe_recall"
                    ],

                "prone_recall":
                    all17[
                        "prone_recall"
                    ],

                "worst_session":
                    all17[
                        "worst_session"
                    ]
            },

            "decision":
                "BODY8_SELECTED"
        },

        "official_4class_classifier": {
            "used_in_final_candidate":
                False,

            "reason":
                "Removed semantic bottleneck from final SAFE/PRONE decision path."
        },

        "fresh_test2": {
            "status":
                "CONSUMED_REJECT_NO_RERUN",

            "used_for_candidate_v2_training":
                False,

            "used_for_candidate_v2_validation":
                False,

            "used_for_threshold_selection":
                False,

            "rerun_allowed":
                False
        },

        "independent_validation": {
            "status":
                "NOT_YET_TESTED",

            "required_next":
                "FRESH_TEST3"
        }
    }

    config_path = (
        OUT
        / "candidate_config.json"
    )

    config_path.write_text(
        json.dumps(
            candidate_config,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Provenance
    # ------------------------------------------------------------------

    provenance = {
        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V2",

        "development_manifest":
            str(MANIFEST),

        "development_pose_data":
            str(DATA_NPZ),

        "extractor":
            str(EXTRACTOR),

        "trainer":
            str(TRAINER),

        "comparison":
            str(COMPARATOR),

        "step245a_summary":
            str(STEP245A_SUMMARY),

        "step245b_summary":
            str(STEP245B_SUMMARY),

        "step245e_summary":
            str(STEP245E_SUMMARY),

        "frozen_model":
            str(FROZEN_MODEL),

        "fresh_test2_used":
            False
    }

    provenance_path = (
        OUT
        / "provenance.json"
    )

    provenance_path.write_text(
        json.dumps(
            provenance,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Hash payload
    # ------------------------------------------------------------------

    hash_files = [
        FROZEN_MODEL,
        MANIFEST,
        DATA_NPZ,
        EXTRACTOR,
        TRAINER,
        COMPARATOR,
        STEP245A_SUMMARY,
        STEP245B_SUMMARY,
        STEP245E_SUMMARY,
        config_path,
        provenance_path,
    ]

    hashes = {
        str(path):
            sha256(path)
        for path in hash_files
    }

    hashes_path = (
        OUT
        / "SHA256SUMS.json"
    )

    hashes_path.write_text(
        json.dumps(
            hashes,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Final lock
    # ------------------------------------------------------------------

    lock = {
        "lock":
            "POSTURE_CANDIDATE_V2_FREEZE",

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V2",

        "status":
            "FROZEN_FOR_FRESH_TEST3",

        "model":
            str(FROZEN_MODEL),

        "model_sha256":
            sha256(FROZEN_MODEL),

        "candidate_config_sha256":
            sha256(config_path),

        "provenance_sha256":
            sha256(provenance_path),

        "fresh_test2_used":
            False,

        "mutation_policy":
            (
                "Any model/preprocessing/threshold/feature change "
                "requires a new candidate version and a new independent test."
            )
    }

    lock_path = (
        OUT
        / "CANDIDATE_V2_LOCK.json"
    )

    lock_path.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 100)
    print("STEP245F RESULT")
    print("=" * 100)

    print(
        "CANDIDATE:",
        lock["candidate"]
    )

    print(
        "STATUS:",
        lock["status"]
    )

    print(
        "MODEL:",
        FROZEN_MODEL
    )

    print(
        "MODEL SHA256:",
        lock["model_sha256"]
    )

    print()

    print(
        "Development BA:",
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print(
        "SAFE recall:",
        f"{metrics['safe_recall']:.4f}"
    )

    print(
        "PRONE recall:",
        f"{metrics['prone_recall']:.4f}"
    )

    print(
        "Worst session:",
        worst["name"],
        f"{worst['accuracy']:.4f}"
    )

    print()

    print(
        "ALL17:",
        "REJECT"
    )

    print(
        "BODY8:",
        "SELECTED"
    )

    print()

    print(
        "INDEPENDENT TEST:",
        "NOT YET RUN"
    )

    print(
        "NEXT REQUIRED:",
        "FRESH TEST3"
    )

    print(
        "FRESH TEST2 USED:",
        "FALSE"
    )

    print()
    print(
        "LOCK:",
        lock_path
    )


if __name__ == "__main__":
    main()
