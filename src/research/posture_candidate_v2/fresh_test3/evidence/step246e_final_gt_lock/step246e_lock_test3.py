#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(
    "/home/pi4/posture_candidate_v2"
)

TEST3 = (
    ROOT
    / "fresh_test3"
)

OUT = (
    TEST3
    / "evidence"
    / "step246e_final_gt_lock"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# FROZEN CANDIDATE
# =============================================================================

MODEL = (
    ROOT
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v2.joblib"
)

CANDIDATE_LOCK = (
    ROOT
    / "evidence"
    / "candidate_v2_freeze"
    / "CANDIDATE_V2_LOCK.json"
)


# =============================================================================
# TEST3 PRE-INFERENCE EVIDENCE
# =============================================================================

SELECTION_AMENDMENT = (
    TEST3
    / "locks"
    / "TEST3_SELECTION_AMENDMENT_01.json"
)

TIMING_CORRECTION = (
    TEST3
    / "locks"
    / "TEST3_TIMING_CORRECTION_01.json"
)

ALIGNMENT_DRAFT = (
    TEST3
    / "locks"
    / "TEST3_SOURCE_ALIGNMENT_DRAFT.json"
)


VIDEOS = {

    40: {
        "path":
            TEST3
            / "raw"
            / "infact_040.mp4",

        "source_split":
            "InfAct official test",

        "offset_sec":
            10.0,

        "segments": [
            {
                "segment_id":
                    "infact040_safe",

                "class_id":
                    0,

                "posture":
                    "SUPINE",

                "binary_label":
                    "SAFE",

                "annotation_start_frame":
                    0,

                "annotation_end_frame":
                    137,
            },

            {
                "segment_id":
                    "infact040_prone",

                "class_id":
                    1,

                "posture":
                    "PRONE",

                "binary_label":
                    "PRONE",

                "annotation_start_frame":
                    249,

                "annotation_end_frame":
                    378,
            },
        ],
    },

    76: {
        "path":
            TEST3
            / "raw"
            / "infact_076.mp4",

        "source_split":
            "InfAct official test",

        "offset_sec":
            15.0,

        "segments": [
            {
                "segment_id":
                    "infact076_prone",

                "class_id":
                    1,

                "posture":
                    "PRONE",

                "binary_label":
                    "PRONE",

                "annotation_start_frame":
                    0,

                "annotation_end_frame":
                    77,
            },

            {
                "segment_id":
                    "infact076_safe",

                "class_id":
                    0,

                "posture":
                    "SUPINE",

                "binary_label":
                    "SAFE",

                "annotation_start_frame":
                    92,

                "annotation_end_frame":
                    201,
            },
        ],
    },

    78: {
        "path":
            TEST3
            / "raw"
            / "infact_078.mp4",

        "source_split":
            "InfAct official test",

        "offset_sec":
            10.0,

        "segments": [
            {
                "segment_id":
                    "infact078_safe",

                "class_id":
                    0,

                "posture":
                    "SUPINE",

                "binary_label":
                    "SAFE",

                "annotation_start_frame":
                    0,

                "annotation_end_frame":
                    123,
            },

            {
                "segment_id":
                    "infact078_prone",

                "class_id":
                    1,

                "posture":
                    "PRONE",

                "binary_label":
                    "PRONE",

                "annotation_start_frame":
                    186,

                "annotation_end_frame":
                    245,
            },
        ],
    },
}


ANNOTATION_FPS = 25.0

SAMPLE_HZ = 4.0

SEQUENCE_LENGTH = 5

SEQUENCE_SPAN_SEC = (
    SEQUENCE_LENGTH - 1
) / SAMPLE_HZ

EXPECTED_MODEL_SHA256 = (
    "e38f9d99bb743fab97ce3d2bd315230d6"
    "b922219f00d6b565ebeec68b58e36f8"
)


def sha256(path: Path):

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


def require(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            path
        )


def main():

    print("=" * 100)

    print(
        "STEP246E - FINAL FRESH TEST3 GROUND-TRUTH LOCK"
    )

    print("=" * 100)

    print(
        "Candidate inference before lock: FALSE"
    )

    print()

    required = [
        MODEL,
        CANDIDATE_LOCK,
        SELECTION_AMENDMENT,
        TIMING_CORRECTION,
        ALIGNMENT_DRAFT,
    ]

    for video in VIDEOS.values():

        required.append(
            video["path"]
        )

    for path in required:
        require(
            path
        )

    # -----------------------------------------------------------------
    # Verify frozen candidate
    # -----------------------------------------------------------------

    candidate_lock = json.loads(
        CANDIDATE_LOCK.read_text(
            encoding="utf-8"
        )
    )

    if (
        candidate_lock[
            "candidate"
        ]
        !=
        "POSTURE_DIRECT_TEMPORAL_BODY8_V2"
    ):

        raise RuntimeError(
            "Unexpected frozen candidate."
        )

    if (
        candidate_lock[
            "status"
        ]
        !=
        "FROZEN_FOR_FRESH_TEST3"
    ):

        raise RuntimeError(
            "Candidate is not frozen for TEST3."
        )

    if (
        candidate_lock[
            "fresh_test2_used"
        ]
        is not False
    ):

        raise RuntimeError(
            "Fresh TEST2 isolation failure."
        )

    model_hash = sha256(
        MODEL
    )

    if (
        model_hash
        !=
        EXPECTED_MODEL_SHA256
    ):

        raise RuntimeError(
            "Frozen Candidate V2 model SHA256 mismatch.\n"
            f"Expected: {EXPECTED_MODEL_SHA256}\n"
            f"Actual  : {model_hash}"
        )

    # -----------------------------------------------------------------
    # Build exact final segment manifest
    # -----------------------------------------------------------------

    rows = []

    for video_id, info in VIDEOS.items():

        raw_hash = sha256(
            info[
                "path"
            ]
        )

        for segment in info[
            "segments"
        ]:

            annotation_start_sec = (
                segment[
                    "annotation_start_frame"
                ]
                /
                ANNOTATION_FPS
            )

            annotation_end_sec = (
                segment[
                    "annotation_end_frame"
                ]
                /
                ANNOTATION_FPS
            )

            raw_start_sec = (
                info[
                    "offset_sec"
                ]
                +
                annotation_start_sec
            )

            raw_end_sec = (
                info[
                    "offset_sec"
                ]
                +
                annotation_end_sec
            )

            duration_sec = (
                raw_end_sec
                -
                raw_start_sec
            )

            rows.append({
                "segment_id":
                    segment[
                        "segment_id"
                    ],

                "video_index":
                    video_id,

                "source_split":
                    info[
                        "source_split"
                    ],

                "raw_video":
                    str(
                        info[
                            "path"
                        ]
                    ),

                "raw_sha256":
                    raw_hash,

                "class_id":
                    segment[
                        "class_id"
                    ],

                "posture":
                    segment[
                        "posture"
                    ],

                "binary_label":
                    segment[
                        "binary_label"
                    ],

                "annotation_start_frame":
                    segment[
                        "annotation_start_frame"
                    ],

                "annotation_end_frame":
                    segment[
                        "annotation_end_frame"
                    ],

                "annotation_fps":
                    ANNOTATION_FPS,

                "source_offset_sec":
                    info[
                        "offset_sec"
                    ],

                "raw_start_sec":
                    raw_start_sec,

                "raw_end_sec":
                    raw_end_sec,

                "duration_sec":
                    duration_sec,
            })

    manifest_csv = (
        OUT
        / "FINAL_TEST3_GT_MANIFEST.csv"
    )

    fields = list(
        rows[0].keys()
    )

    with manifest_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    # -----------------------------------------------------------------
    # Final GT definition
    # -----------------------------------------------------------------

    gt = {

        "step":
            "STEP246E",

        "test":
            "FRESH_TEST3",

        "status":
            "GROUND_TRUTH_LOCKED_READY_FOR_ONE_TIME_EVALUATION",

        "dataset":
            "InfAct",

        "source_subset":
            "official_test_split",

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V2",

        "candidate_model":
            str(
                MODEL
            ),

        "candidate_model_sha256":
            model_hash,

        "candidate_frozen_before_test3_selection":
            True,

        "candidate_v2_inference_performed_before_gt_lock":
            False,

        "fresh_test2_used":
            False,

        "class_mapping": {
            "0":
                "SUPINE",

            "1":
                "PRONE",

            "2":
                "SITTING",

            "3":
                "STANDING",

            "4":
                "ALL_FOURS",
        },

        "binary_mapping": {
            "SUPINE":
                "SAFE",

            "PRONE":
                "PRONE",
        },

        "annotation_alignment": {

            "annotation_fps":
                ANNOTATION_FPS,

            "raw_timestamp_formula":
                (
                    "raw_timestamp_sec = "
                    "source_offset_sec + "
                    "annotation_frame / 25.0"
                ),

            "offsets_sec": {
                "40":
                    10.0,

                "76":
                    15.0,

                "78":
                    10.0,
            },

            "alignment_selected_before_candidate_inference":
                True,

            "alignment_basis":
                (
                    "official InfAct annotations "
                    "+ manual raw-source visual alignment"
                ),
        },

        "evaluation_policy": {

            "sample_hz":
                SAMPLE_HZ,

            "sequence_length":
                SEQUENCE_LENGTH,

            "sequence_span_sec":
                SEQUENCE_SPAN_SEC,

            "temporal_window_rule":
                (
                    "A sequence is scored only when all five "
                    "sample timestamps lie within one locked "
                    "stable ground-truth segment."
                ),

            "transition_frames":
                "EXCLUDED",

            "threshold":
                0.5,

            "threshold_change_allowed":
                False,

            "candidate_change_allowed":
                False,

            "test3_membership_change_allowed":
                False,

            "rerun_policy":
                (
                    "The locked Candidate V2 may be evaluated "
                    "on Fresh TEST3 once. Any model, feature, "
                    "threshold, normalization, temporal-window, "
                    "or preprocessing change after seeing TEST3 "
                    "requires a new candidate and a new fresh test."
                ),
        },

        "segments":
            rows,
    }

    gt_json = (
        OUT
        / "FINAL_TEST3_GT.json"
    )

    gt_json.write_text(
        json.dumps(
            gt,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # -----------------------------------------------------------------
    # Hash all evidence used in lock
    # -----------------------------------------------------------------

    evidence_files = [
        MODEL,
        CANDIDATE_LOCK,
        SELECTION_AMENDMENT,
        TIMING_CORRECTION,
        ALIGNMENT_DRAFT,
        manifest_csv,
        gt_json,
    ]

    for video in VIDEOS.values():

        evidence_files.append(
            video[
                "path"
            ]
        )

    hashes = {
        str(path):
            sha256(
                path
            )
        for path in evidence_files
    }

    hashes_json = (
        OUT
        / "FINAL_TEST3_SHA256SUMS.json"
    )

    hashes_json.write_text(
        json.dumps(
            hashes,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # -----------------------------------------------------------------
    # Final immutable lock
    # -----------------------------------------------------------------

    lock = {

        "lock":
            "FINAL_TEST3_GT_LOCK",

        "status":
            "READY_FOR_ONE_TIME_EVALUATION",

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V2",

        "candidate_model_sha256":
            model_hash,

        "test3_videos": [
            40,
            76,
            78
        ],

        "test3_segments":
            [
                row[
                    "segment_id"
                ]
                for row in rows
            ],

        "annotation_fps":
            25.0,

        "source_offsets_sec": {
            "40":
                10.0,

            "76":
                15.0,

            "78":
                10.0,
        },

        "gt_manifest_sha256":
            sha256(
                manifest_csv
            ),

        "gt_json_sha256":
            sha256(
                gt_json
            ),

        "candidate_v2_inference_performed_before_lock":
            False,

        "fresh_test2_used":
            False,

        "next_action":
            (
                "ONE_TIME_FRESH_TEST3_EVALUATION"
            ),
    }

    lock_path = (
        OUT
        / "FINAL_TEST3_GT_LOCK.json"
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

    print(
        "STEP246E RESULT"
    )

    print("=" * 100)

    print(
        "STATUS:",
        lock[
            "status"
        ]
    )

    print(
        "CANDIDATE:",
        lock[
            "candidate"
        ]
    )

    print(
        "MODEL SHA256:",
        model_hash
    )

    print()

    for row in rows:

        print(
            f"{row['segment_id']:20s} "
            f"GT={row['binary_label']:5s} "
            f"raw={row['raw_start_sec']:.2f}"
            f"..{row['raw_end_sec']:.2f}s "
            f"duration={row['duration_sec']:.2f}s"
        )

    print()

    print(
        "Candidate inference before lock: FALSE"
    )

    print(
        "Fresh TEST2 used: FALSE"
    )

    print()

    print(
        "GT JSON :",
        gt_json
    )

    print(
        "GT CSV  :",
        manifest_csv
    )

    print(
        "LOCK    :",
        lock_path
    )

    print(
        "HASHES  :",
        hashes_json
    )

    print()

    print(
        "NEXT ACTION: ONE_TIME_FRESH_TEST3_EVALUATION"
    )


if __name__ == "__main__":
    main()
