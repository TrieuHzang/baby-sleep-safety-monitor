#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


V3 = Path("/home/pi4/posture_candidate_v3")

STEP250D_RESULT = (
    V3
    / "evidence"
    / "step250d_rescue_ablation"
    / "STEP250D_RESULT.json"
)

COMBINED_NPZ = (
    V3
    / "evidence"
    / "step250c_candidate_v3_1"
    / "combined_development_v3_v4_features.npz"
)

D4_NPZ = (
    V3
    / "evidence"
    / "step250c_candidate_v3_1"
    / "development_v4_candidate_v3_features.npz"
)

OUT = (
    V3
    / "evidence"
    / "step250e_freeze_candidate_v3_1"
)

FROZEN_DIR = (
    V3
    / "models"
    / "frozen"
)

MODEL_OUT = (
    FROZEN_DIR
    / "posture_direct_temporal_body8_candidate_v3_1.joblib"
)

LOCK_OUT = (
    OUT
    / "CANDIDATE_V3_1_FREEZE_LOCK.json"
)

TRAIN_MANIFEST = (
    OUT
    / "CANDIDATE_V3_1_TRAINING_MANIFEST.csv"
)


# ============================================================================
# EXACT SELECTED RECIPE: STEP250D R7
# ============================================================================

CANDIDATE = (
    "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1"
)

SELECTED_RECIPE = (
    "R7_CLEAN_D4_D4SHARE20_C01"
)

LOGREG_C = 0.1

THRESHOLD = 0.5

RANDOM_STATE = 20261004

SAMPLE_HZ = 4.0

SEQUENCE_LENGTH = 5

FEATURE_DIM = 120

D4_TOTAL_WEIGHT_SHARE = 0.20


AMBIGUOUS_D4_SEGMENTS = {
    "infact_train_075_safe",
    "infact_train_089_prone",
    "infact_train_113_safe",
    "infact_train_116_safe",
}


EXPECTED_R7 = {
    "balanced_accuracy": 0.9734,
    "safe_recall": 0.9538,
    "prone_recall": 0.9930,
}


# Existing frozen upstream components.
BABY_MODEL = Path(
    "/home/pi4/baby_monitor_runtime_v1/"
    "models/baby_detector_v4.onnx"
)

RTMPOSE_MODEL = Path(
    "/home/pi4/baby_monitor_runtime_v1/"
    "models/rtmpose_m_body17_256x192.onnx"
)

RTMPOSE_HELPER = Path(
    "/home/pi4/baby_monitor_runtime_v1/"
    "models/rtmpose_helper.py"
)


EXPECTED_BABY_SHA = (
    "8d0437ff61781a7c4db7a22794c3ae966"
    "27c39553bdc74ed4690011e02d187dd"
)

EXPECTED_RTMPOSE_SHA = (
    "5c0a4bf67953e6d2ac43ce15e77dc9d5"
    "d354ae18430a47d2c5963a7bc5683e3c"
)


def sha256(path: Path):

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


def require(path: Path):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


def load_json(path: Path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def domain_share_weights(
    groups,
    domains,
    d4_share
):

    groups = np.asarray(
        groups
    )

    domains = np.asarray(
        domains
    )

    weights = np.zeros(
        len(groups),
        dtype=np.float64
    )

    d3_groups = np.unique(
        groups[
            domains == "D3_LOCAL"
        ]
    )

    d4_groups = np.unique(
        groups[
            domains == "D4_INFACT_TRAIN"
        ]
    )

    if (
        len(d3_groups) == 0
        or
        len(d4_groups) == 0
    ):

        raise RuntimeError(
            "Both D3 and D4 groups are required."
        )

    d3_share = (
        1.0
        -
        d4_share
    )

    for group in d3_groups:

        mask = (
            groups
            ==
            group
        )

        group_total = (
            d3_share
            /
            len(d3_groups)
        )

        weights[
            mask
        ] = (
            group_total
            /
            np.sum(mask)
        )

    for group in d4_groups:

        mask = (
            groups
            ==
            group
        )

        group_total = (
            d4_share
            /
            len(d4_groups)
        )

        weights[
            mask
        ] = (
            group_total
            /
            np.sum(mask)
        )

    weights /= np.mean(
        weights
    )

    return weights


def make_model():

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "clf",
            LogisticRegression(
                C=LOGREG_C,
                class_weight="balanced",
                solver="liblinear",
                max_iter=4000,
                random_state=RANDOM_STATE,
            )
        ),
    ])


def write_manifest(
    rows
):

    with TRAIN_MANIFEST.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        fields = [
            "combined_index",
            "domain",
            "group",
            "label",
            "segment_id",
            "included",
            "reason",
            "sample_weight",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def main():

    print("=" * 112)

    print(
        "STEP250E - TRAIN AND FREEZE POSTURE CANDIDATE V3.1"
    )

    print("=" * 112)

    print(
        "Selected recipe:",
        SELECTED_RECIPE
    )

    print(
        "Fresh TEST2 used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print(
        "Threshold tuning: FALSE"
    )

    print()

    for path in [
        STEP250D_RESULT,
        COMBINED_NPZ,
        D4_NPZ,
        BABY_MODEL,
        RTMPOSE_MODEL,
        RTMPOSE_HELPER,
    ]:

        require(
            path
        )

    if MODEL_OUT.exists():

        raise RuntimeError(
            "\nFROZEN MODEL ALREADY EXISTS:\n"
            f"{MODEL_OUT}\n"
            "Refusing to overwrite frozen candidate."
        )

    # ========================================================================
    # Verify upstream frozen components
    # ========================================================================

    baby_sha = sha256(
        BABY_MODEL
    )

    pose_sha = sha256(
        RTMPOSE_MODEL
    )

    if baby_sha != EXPECTED_BABY_SHA:

        raise RuntimeError(
            "Baby V4 SHA mismatch."
        )

    if pose_sha != EXPECTED_RTMPOSE_SHA:

        raise RuntimeError(
            "RTMPose SHA mismatch."
        )

    # ========================================================================
    # Verify STEP250D selected recipe
    # ========================================================================

    ablation = load_json(
        STEP250D_RESULT
    )

    selected = None

    for result in ablation[
        "results"
    ]:

        if (
            result[
                "recipe"
            ]
            ==
            SELECTED_RECIPE
        ):

            selected = result
            break

    if selected is None:

        raise RuntimeError(
            "Selected R7 recipe not found."
        )

    if not bool(
        selected[
            "gate_pass"
        ]
    ):

        raise RuntimeError(
            "R7 did not pass STEP250D gate."
        )

    print(
        "STEP250D R7 preflight: PASS"
    )

    print(
        "R7 BA:",
        selected[
            "balanced_accuracy"
        ]
    )

    print(
        "R7 SAFE:",
        selected[
            "safe_recall"
        ]
    )

    print(
        "R7 PRONE:",
        selected[
            "prone_recall"
        ]
    )

    print(
        "R7 worst:",
        selected[
            "worst_group"
        ]
    )

    # ========================================================================
    # Load cached features
    # ========================================================================

    combined = np.load(
        COMBINED_NPZ,
        allow_pickle=True
    )

    d4 = np.load(
        D4_NPZ,
        allow_pickle=True
    )

    X_all = np.asarray(
        combined[
            "X"
        ],
        dtype=np.float64
    )

    y_all = np.asarray(
        combined[
            "y"
        ],
        dtype=np.int64
    )

    groups_all = np.asarray(
        combined[
            "groups"
        ]
    ).astype(str)

    domains_all = np.asarray(
        combined[
            "domain"
        ]
    ).astype(str)

    d4_segments = np.asarray(
        d4[
            "segment_ids"
        ]
    ).astype(str)

    d4_mask = (
        domains_all
        ==
        "D4_INFACT_TRAIN"
    )

    if (
        np.sum(
            d4_mask
        )
        !=
        len(
            d4_segments
        )
    ):

        raise RuntimeError(
            "D4 mapping mismatch."
        )

    segment_all = np.asarray(
        [
            ""
            for _ in range(
                len(y_all)
            )
        ],
        dtype=object
    )

    segment_all[
        d4_mask
    ] = d4_segments

    # ========================================================================
    # Exact R7 clean-D4 selection
    # ========================================================================

    include = np.ones(
        len(y_all),
        dtype=bool
    )

    exclusion_reason = [
        ""
        for _ in range(
            len(y_all)
        )
    ]

    excluded_ambiguous = 0

    for i in range(
        len(y_all)
    ):

        if (
            domains_all[i]
            ==
            "D4_INFACT_TRAIN"
            and
            segment_all[i]
            in
            AMBIGUOUS_D4_SEGMENTS
        ):

            include[i] = False

            exclusion_reason[i] = (
                "VISUALLY_AMBIGUOUS_D4_SEGMENT"
            )

            excluded_ambiguous += 1

    X = X_all[
        include
    ]

    y = y_all[
        include
    ]

    groups = groups_all[
        include
    ]

    domains = domains_all[
        include
    ]

    segments = segment_all[
        include
    ]

    print()
    print(
        "Original combined sequences:",
        len(
            y_all
        )
    )

    print(
        "Excluded ambiguous D4:",
        excluded_ambiguous
    )

    print(
        "Final training sequences:",
        len(
            y
        )
    )

    print(
        "SAFE:",
        int(
            np.sum(
                y == 0
            )
        )
    )

    print(
        "PRONE:",
        int(
            np.sum(
                y == 1
            )
        )
    )

    print(
        "D3 sequences:",
        int(
            np.sum(
                domains
                ==
                "D3_LOCAL"
            )
        )
    )

    print(
        "Clean D4 sequences:",
        int(
            np.sum(
                domains
                ==
                "D4_INFACT_TRAIN"
            )
        )
    )

    print(
        "Groups:",
        len(
            np.unique(
                groups
            )
        )
    )

    # ========================================================================
    # Exact R7 weighting
    # ========================================================================

    weights = domain_share_weights(
        groups,
        domains,
        D4_TOTAL_WEIGHT_SHARE
    )

    # Check actual total normalized weight share.
    total_weight = float(
        np.sum(
            weights
        )
    )

    d4_weight_share = float(
        np.sum(
            weights[
                domains
                ==
                "D4_INFACT_TRAIN"
            ]
        )
        /
        total_weight
    )

    d3_weight_share = float(
        np.sum(
            weights[
                domains
                ==
                "D3_LOCAL"
            ]
        )
        /
        total_weight
    )

    print()
    print(
        "D3 weight share:",
        f"{d3_weight_share:.6f}"
    )

    print(
        "D4 weight share:",
        f"{d4_weight_share:.6f}"
    )

    if abs(
        d4_weight_share
        -
        D4_TOTAL_WEIGHT_SHARE
    ) > 1e-9:

        raise RuntimeError(
            "D4 weight-share mismatch."
        )

    # ========================================================================
    # Training manifest
    # ========================================================================

    included_weight_map = {}

    included_indices = np.where(
        include
    )[0]

    for j, original_i in enumerate(
        included_indices
    ):

        included_weight_map[
            int(
                original_i
            )
        ] = float(
            weights[j]
        )

    manifest_rows = []

    for i in range(
        len(y_all)
    ):

        manifest_rows.append({
            "combined_index":
                i,

            "domain":
                domains_all[i],

            "group":
                groups_all[i],

            "label":
                int(
                    y_all[i]
                ),

            "segment_id":
                str(
                    segment_all[i]
                ),

            "included":
                bool(
                    include[i]
                ),

            "reason":
                (
                    "R7_SELECTED"
                    if include[i]
                    else
                    exclusion_reason[i]
                ),

            "sample_weight":
                (
                    included_weight_map[
                        i
                    ]
                    if include[i]
                    else ""
                ),
        })

    write_manifest(
        manifest_rows
    )

    # ========================================================================
    # Train final classifier
    # ========================================================================

    model = make_model()

    model.fit(
        X,
        y,
        clf__sample_weight=weights,
    )

    # Training-set prediction is only a consistency diagnostic,
    # NOT acceptance evidence.
    train_prob = model.predict_proba(
        X
    )[:, 1]

    train_pred = (
        train_prob
        >=
        THRESHOLD
    ).astype(
        np.int64
    )

    train_accuracy = float(
        np.mean(
            train_pred
            ==
            y
        )
    )

    # ========================================================================
    # Frozen artifact
    # ========================================================================

    artifact = {
        "candidate":
            CANDIDATE,

        "status":
            "FROZEN_FOR_FRESH_TEST4",

        "model":
            model,

        "threshold":
            THRESHOLD,

        "sample_hz":
            SAMPLE_HZ,

        "sequence_length":
            SEQUENCE_LENGTH,

        "feature_dim":
            FEATURE_DIM,

        "feature":
            "BODY8_NORMALIZED_TEMPORAL",

        "body8_joint_ids": [
            5, 6,
            11, 12,
            13, 14,
            15, 16,
        ],

        "core_joint_ids": [
            5, 6,
            11, 12,
        ],

        "core_min_threshold":
            0.15,

        "localizer": {
            "policy":
                "C",

            "baby_model":
                str(
                    BABY_MODEL
                ),

            "baby_model_sha256":
                baby_sha,

            "baby_proposal_threshold":
                0.001,

            "first_stage":
                "Baby V4 crop -> RTMPose",

            "fallback":
                "Full-frame RTMPose when crop pose invalid",
        },

        "classifier_recipe": {
            "source_step":
                "STEP250D",

            "selected_recipe":
                SELECTED_RECIPE,

            "C":
                LOGREG_C,

            "class_weight":
                "balanced",

            "solver":
                "liblinear",

            "max_iter":
                4000,

            "random_state":
                RANDOM_STATE,

            "decision_threshold":
                THRESHOLD,

            "D4_total_weight_share":
                D4_TOTAL_WEIGHT_SHARE,
        },

        "training_data": {
            "development_v3":
                "INCLUDED",

            "development_v4":
                "CLEAN_SUBSET_INCLUDED",

            "excluded_d4_segments":
                sorted(
                    AMBIGUOUS_D4_SEGMENTS
                ),

            "excluded_d4_sequences":
                excluded_ambiguous,

            "final_training_sequences":
                int(
                    len(y)
                ),

            "safe_sequences":
                int(
                    np.sum(
                        y == 0
                    )
                ),

            "prone_sequences":
                int(
                    np.sum(
                        y == 1
                    )
                ),
        },

        "forbidden_data": [
            "Fresh TEST2",
            "Fresh TEST3",
            "InfAct official TEST split",
            "InfAct REST split"
        ],

        "mutation_policy":
            (
                "Any model, feature, preprocessing, "
                "localizer threshold, pose quality gate, "
                "classifier threshold, or training recipe "
                "change requires a new candidate version "
                "and a new independent fresh test."
            ),
    }

    joblib.dump(
        artifact,
        MODEL_OUT
    )

    model_sha = sha256(
        MODEL_OUT
    )

    # ========================================================================
    # Freeze lock
    # ========================================================================

    lock = {
        "step":
            "STEP250E",

        "status":
            "FROZEN_FOR_FRESH_TEST4",

        "candidate":
            CANDIDATE,

        "selected_recipe":
            SELECTED_RECIPE,

        "development_evidence": {
            "step250d_result":
                str(
                    STEP250D_RESULT
                ),

            "step250d_result_sha256":
                sha256(
                    STEP250D_RESULT
                ),

            "R7_balanced_accuracy":
                selected[
                    "balanced_accuracy"
                ],

            "R7_safe_recall":
                selected[
                    "safe_recall"
                ],

            "R7_prone_recall":
                selected[
                    "prone_recall"
                ],

            "R7_worst_group":
                selected[
                    "worst_group"
                ],
        },

        "frozen_model":
            str(
                MODEL_OUT
            ),

        "frozen_model_sha256":
            model_sha,

        "baby_model_sha256":
            baby_sha,

        "rtmpose_model_sha256":
            pose_sha,

        "rtmpose_helper_sha256":
            sha256(
                RTMPOSE_HELPER
            ),

        "combined_feature_npz_sha256":
            sha256(
                COMBINED_NPZ
            ),

        "development_v4_feature_npz_sha256":
            sha256(
                D4_NPZ
            ),

        "training_manifest":
            str(
                TRAIN_MANIFEST
            ),

        "training_manifest_sha256":
            sha256(
                TRAIN_MANIFEST
            ),

        "training_sequence_count":
            int(
                len(y)
            ),

        "excluded_ambiguous_d4_sequences":
            excluded_ambiguous,

        "D3_weight_share":
            d3_weight_share,

        "D4_weight_share":
            d4_weight_share,

        "train_accuracy_diagnostic_only":
            train_accuracy,

        "fresh_test2_used":
            False,

        "fresh_test3_rerun":
            False,

        "infact_test_used":
            False,

        "infact_rest_used":
            False,

        "threshold_tuned":
            False,

        "next_action":
            "PRELOCK_FRESH_TEST4_BEFORE_ANY_INFERENCE",
    }

    LOCK_OUT.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 112)

    print(
        "STEP250E RESULT"
    )

    print("=" * 112)

    print(
        "STATUS:",
        lock[
            "status"
        ]
    )

    print(
        "CANDIDATE:",
        CANDIDATE
    )

    print(
        "RECIPE:",
        SELECTED_RECIPE
    )

    print()

    print(
        "Training sequences:",
        len(y)
    )

    print(
        "Excluded ambiguous D4 sequences:",
        excluded_ambiguous
    )

    print(
        "D3 weight share:",
        f"{d3_weight_share:.4f}"
    )

    print(
        "D4 weight share:",
        f"{d4_weight_share:.4f}"
    )

    print()

    print(
        "Frozen model:",
        MODEL_OUT
    )

    print(
        "MODEL SHA256:",
        model_sha
    )

    print(
        "LOCK:",
        LOCK_OUT
    )

    print()

    print(
        "Fresh TEST2 used: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "InfAct TEST used: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print()

    print(
        "NEXT ACTION:",
        lock[
            "next_action"
        ]
    )


if __name__ == "__main__":
    main()
