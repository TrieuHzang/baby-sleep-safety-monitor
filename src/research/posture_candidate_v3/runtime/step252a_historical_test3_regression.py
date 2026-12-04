#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import math

import cv2
import joblib
import numpy as np


# =============================================================================
# PATHS
# =============================================================================

V3 = Path(
    "/home/pi4/posture_candidate_v3"
)

V2 = Path(
    "/home/pi4/posture_candidate_v2"
)

TEST3_ROOT = (
    V2
    / "fresh_test3"
)

STEP250B_RUNTIME = (
    V3
    / "runtime"
    / "step250b_evaluate_full_pipeline.py"
)

CANDIDATE_MODEL = (
    V3
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v3_1.joblib"
)

FREEZE_LOCK = (
    V3
    / "evidence"
    / "step250e_freeze_candidate_v3_1"
    / "CANDIDATE_V3_1_FREEZE_LOCK.json"
)

OUT = (
    V3
    / "evidence"
    / "step252a_historical_test3_regression"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


EXPECTED_MODEL_SHA = (
    "91d1f1907c7636405dad04f12b1e8356"
    "629441a21ffabb46c9629ddec4aae828"
)

SAMPLE_HZ = 4.0
STEP_SEC = 1.0 / SAMPLE_HZ

SEQUENCE_LENGTH = 5

EXPECTED_TOTAL_SAMPLES = 104
EXPECTED_TOTAL_WINDOWS = 80


# =============================================================================
# HISTORICAL TEST3 LOCKED RAW INTERVALS
#
# These are REUSED historical intervals.
# They are NOT a new independent test.
# =============================================================================

SEGMENTS = [
    {
        "segment_id":
            "infact040_safe",

        "video_id":
            40,

        "label":
            "SAFE",

        "start_sec":
            10.00,

        "end_sec":
            15.48,
    },

    {
        "segment_id":
            "infact040_prone",

        "video_id":
            40,

        "label":
            "PRONE",

        "start_sec":
            19.96,

        "end_sec":
            25.12,
    },

    {
        "segment_id":
            "infact076_prone",

        "video_id":
            76,

        "label":
            "PRONE",

        "start_sec":
            15.00,

        "end_sec":
            18.08,
    },

    {
        "segment_id":
            "infact076_safe",

        "video_id":
            76,

        "label":
            "SAFE",

        "start_sec":
            18.68,

        "end_sec":
            23.04,
    },

    {
        "segment_id":
            "infact078_safe",

        "video_id":
            78,

        "label":
            "SAFE",

        "start_sec":
            10.00,

        "end_sec":
            14.92,
    },

    {
        "segment_id":
            "infact078_prone",

        "video_id":
            78,

        "label":
            "PRONE",

        "start_sec":
            17.44,

        "end_sec":
            19.80,
    },
]


# =============================================================================
# ORIGINAL CANDIDATE V2 TEST3 RESULT
# =============================================================================

HISTORICAL_BASELINE = {
    "candidate":
        "POSTURE_DIRECT_TEMPORAL_BODY8_V2",

    "balanced_accuracy":
        0.5104,

    "safe_recall":
        0.2083,

    "prone_recall":
        0.8125,

    "sequence_coverage":
        0.4500,

    "worst_segment_effective_accuracy":
        0.0,

    "valid_only_confusion_matrix": [
        [10, 0],
        [0, 26],
    ],

    "unknown_safe":
        38,

    "unknown_prone":
        6,

    "final_decision":
        "REJECT",
}


def sha256(path: Path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def require(path: Path):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


def load_module(
    name,
    path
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
            f"Cannot load {path}"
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


def write_csv(
    path,
    rows
):

    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# =============================================================================
# ROBUST TEST3 RAW VIDEO RESOLUTION
# =============================================================================

def resolve_video(
    video_id
):

    extensions = {
        ".mp4",
        ".mkv",
        ".webm",
        ".mov",
        ".avi",
    }

    tokens = [
        f"{video_id:03d}",
        str(video_id),
    ]

    candidates = []

    for path in TEST3_ROOT.rglob(
        "*"
    ):

        if (
            not path.is_file()
            or
            path.suffix.lower()
            not in extensions
        ):

            continue

        lower = (
            path.name
            .lower()
        )

        matched = False

        for token in tokens:

            if token in lower:

                matched = True
                break

        if matched:

            candidates.append(
                path
            )

    if not candidates:

        raise FileNotFoundError(
            "\nCould not locate TEST3 raw video "
            f"for ID {video_id} under:\n"
            f"{TEST3_ROOT}"
        )

    def priority(path):

        text = str(
            path
        ).lower()

        score = 0

        if "/raw/" in text:
            score += 100

        if "/videos/" in text:
            score += 50

        if "contact" in text:
            score -= 100

        return (
            -score,
            len(
                str(path)
            ),
            str(path),
        )

    candidates.sort(
        key=priority
    )

    print()
    print(
        f"Video {video_id:03d} candidates:"
    )

    for candidate in candidates:

        print(
            " ",
            candidate
        )

    chosen = candidates[0]

    print(
        "Chosen:",
        chosen
    )

    return chosen


# =============================================================================
# FRAME SAMPLING
# =============================================================================

def sample_times(
    start,
    end
):

    values = []

    t = float(
        start
    )

    # Replicates historical 4 Hz sampling:
    # start, start+0.25, ...
    # last sample <= end.
    while (
        t
        <=
        end
        +
        1e-9
    ):

        values.append(
            t
        )

        t += STEP_SEC

    return values


def read_frame_at(
    cap,
    timestamp
):

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        float(timestamp)
        *
        1000.0
    )

    ok, frame = cap.read()

    if not ok:
        return None

    return frame


# =============================================================================
# METRICS
# =============================================================================

def class_recall_effective(
    rows,
    label
):

    selected = [
        row
        for row in rows
        if row[
            "true_label"
        ]
        ==
        label
    ]

    if not selected:
        return float("nan")

    correct = sum(
        bool(
            row[
                "correct"
            ]
        )
        for row in selected
    )

    return (
        correct
        /
        len(
            selected
        )
    )


def main():

    print("=" * 120)

    print(
        "STEP252A - HISTORICAL TEST3 REGRESSION WITH FROZEN CANDIDATE V3.1"
    )

    print("=" * 120)

    print(
        "Historical TEST3 data reused: TRUE"
    )

    print(
        "Fresh TEST3 acceptance rerun: FALSE"
    )

    print(
        "TEST3 original REJECT changed: FALSE"
    )

    print(
        "Independent validation claim: FALSE"
    )

    print(
        "Tuning from this result permitted: FALSE"
    )

    print(
        "InfAct REST used: FALSE"
    )

    print()

    for path in [
        STEP250B_RUNTIME,
        CANDIDATE_MODEL,
        FREEZE_LOCK,
        TEST3_ROOT,
    ]:

        require(
            path
        )

    # =========================================================================
    # Verify frozen Candidate V3.1
    # =========================================================================

    model_sha = sha256(
        CANDIDATE_MODEL
    )

    if (
        model_sha
        !=
        EXPECTED_MODEL_SHA
    ):

        raise RuntimeError(
            "\nCandidate V3.1 SHA mismatch.\n"
            f"Expected: {EXPECTED_MODEL_SHA}\n"
            f"Actual  : {model_sha}"
        )

    lock = json.loads(
        FREEZE_LOCK.read_text(
            encoding="utf-8"
        )
    )

    if (
        lock[
            "status"
        ]
        !=
        "FROZEN_FOR_FRESH_TEST4"
    ):

        raise RuntimeError(
            "Candidate V3.1 freeze lock invalid."
        )

    artifact = joblib.load(
        CANDIDATE_MODEL
    )

    model = artifact[
        "model"
    ]

    posture_threshold = float(
        artifact[
            "threshold"
        ]
    )

    if abs(
        posture_threshold
        -
        0.5
    ) > 1e-12:

        raise RuntimeError(
            "Unexpected frozen threshold."
        )

    print(
        "Frozen Candidate V3.1 SHA256:",
        model_sha
    )

    print(
        "Frozen candidate preflight: PASS"
    )

    # =========================================================================
    # Reuse exact localizer-C runtime
    # =========================================================================

    runtime = load_module(
        "step250b_runtime_step252a",
        STEP250B_RUNTIME
    )

    print()
    print(
        "Loading Baby V4..."
    )

    detector = runtime.YOLO(
        str(
            runtime.BABY_MODEL
        ),
        task="detect"
    )

    print(
        "Loading RTMPose..."
    )

    pose_module = runtime.load_module(
        "rtmpose_helper_step252a",
        runtime.POSE_HELPER
    )

    pose_session = (
        pose_module.build_session(
            str(
                runtime.POSE_MODEL
            ),
            "cpu"
        )
    )

    # =========================================================================
    # Resolve historical raw videos
    # =========================================================================

    raw_paths = {}

    for video_id in [
        40,
        76,
        78,
    ]:

        raw_paths[
            video_id
        ] = resolve_video(
            video_id
        )

    # =========================================================================
    # Run historical regression
    # =========================================================================

    frame_rows = []

    window_rows = []

    segment_rows = []

    total_samples = 0

    lowbox_count = 0
    fullframe_count = 0
    invalid_count = 0

    for segment in SEGMENTS:

        segment_id = segment[
            "segment_id"
        ]

        video_id = segment[
            "video_id"
        ]

        label = segment[
            "label"
        ]

        y_true = (
            1
            if label == "PRONE"
            else 0
        )

        times = sample_times(
            segment[
                "start_sec"
            ],
            segment[
                "end_sec"
            ]
        )

        print()
        print(
            "-" * 120
        )

        print(
            f"{segment_id} "
            f"GT={label} "
            f"{segment['start_sec']:.2f}"
            f".."
            f"{segment['end_sec']:.2f}s "
            f"samples={len(times)}"
        )

        cap = cv2.VideoCapture(
            str(
                raw_paths[
                    video_id
                ]
            )
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Cannot open "
                f"{raw_paths[video_id]}"
            )

        features = []

        sources = []

        segment_frame_rows = []

        for sample_index, timestamp in enumerate(
            times
        ):

            frame = read_frame_at(
                cap,
                timestamp
            )

            if frame is None:

                result = {
                    "feature":
                        None,

                    "source":
                        "NONE",

                    "baby_conf":
                        0.0,

                    "core_min":
                        0.0,

                    "reason":
                        "FRAME_READ_FAILED",
                }

            else:

                result = (
                    runtime.extract_feature_c(
                        detector,
                        pose_module,
                        pose_session,
                        frame
                    )
                )

            feature = result[
                "feature"
            ]

            source = result[
                "source"
            ]

            if source == "LOWBOX":
                lowbox_count += 1

            elif source == "FULLFRAME":
                fullframe_count += 1

            else:
                invalid_count += 1

            features.append(
                feature
            )

            sources.append(
                source
            )

            row = {
                "segment_id":
                    segment_id,

                "video_id":
                    video_id,

                "true_label":
                    label,

                "sample_index":
                    sample_index,

                "timestamp_sec":
                    timestamp,

                "valid":
                    feature is not None,

                "source":
                    source,

                "baby_conf":
                    float(
                        result[
                            "baby_conf"
                        ]
                    ),

                "core_min":
                    float(
                        result[
                            "core_min"
                        ]
                    ),

                "reason":
                    result[
                        "reason"
                    ],
            }

            frame_rows.append(
                row
            )

            segment_frame_rows.append(
                row
            )

            total_samples += 1

        cap.release()

        # ---------------------------------------------------------------------
        # Temporal windows
        # ---------------------------------------------------------------------

        total_windows = max(
            0,
            len(
                features
            )
            -
            SEQUENCE_LENGTH
            +
            1
        )

        valid_windows = 0

        correct_windows = 0

        unknown_windows = 0

        probabilities = []

        segment_window_rows = []

        for window_index in range(
            total_windows
        ):

            selected_features = features[
                window_index:
                window_index
                +
                SEQUENCE_LENGTH
            ]

            selected_sources = sources[
                window_index:
                window_index
                +
                SEQUENCE_LENGTH
            ]

            if not all(
                feature is not None
                for feature in selected_features
            ):

                prediction = (
                    "UNKNOWN"
                )

                p_prone = None

                correct = False

                unknown_windows += 1

            else:

                vector = np.concatenate(
                    selected_features
                ).astype(
                    np.float64
                )

                if vector.shape != (
                    120,
                ):

                    raise RuntimeError(
                        f"{segment_id}: "
                        f"unexpected vector shape "
                        f"{vector.shape}"
                    )

                p_prone = float(
                    model.predict_proba(
                        vector.reshape(
                            1,
                            -1
                        )
                    )[0, 1]
                )

                y_pred = (
                    1
                    if p_prone
                    >=
                    posture_threshold
                    else 0
                )

                prediction = (
                    "PRONE"
                    if y_pred == 1
                    else "SAFE"
                )

                correct = (
                    y_pred
                    ==
                    y_true
                )

                valid_windows += 1

                probabilities.append(
                    p_prone
                )

                if correct:
                    correct_windows += 1

            row = {
                "segment_id":
                    segment_id,

                "video_id":
                    video_id,

                "true_label":
                    label,

                "window_index":
                    window_index,

                "start_sample":
                    window_index,

                "end_sample":
                    window_index
                    +
                    SEQUENCE_LENGTH
                    -
                    1,

                "prediction":
                    prediction,

                "p_prone":
                    (
                        ""
                        if p_prone is None
                        else p_prone
                    ),

                "correct":
                    correct,

                "source0":
                    selected_sources[0],

                "source1":
                    selected_sources[1],

                "source2":
                    selected_sources[2],

                "source3":
                    selected_sources[3],

                "source4":
                    selected_sources[4],
            }

            window_rows.append(
                row
            )

            segment_window_rows.append(
                row
            )

        coverage = (
            valid_windows
            /
            total_windows
            if total_windows
            else 0.0
        )

        effective_accuracy = (
            correct_windows
            /
            total_windows
            if total_windows
            else 0.0
        )

        valid_only_accuracy = (
            correct_windows
            /
            valid_windows
            if valid_windows
            else 0.0
        )

        mean_p = (
            float(
                np.mean(
                    probabilities
                )
            )
            if probabilities
            else None
        )

        segment_result = {
            "segment_id":
                segment_id,

            "video_id":
                video_id,

            "true_label":
                label,

            "samples":
                len(
                    times
                ),

            "valid_frames":
                sum(
                    bool(
                        x[
                            "valid"
                        ]
                    )
                    for x in segment_frame_rows
                ),

            "total_windows":
                total_windows,

            "valid_windows":
                valid_windows,

            "unknown_windows":
                unknown_windows,

            "sequence_coverage":
                coverage,

            "correct_windows":
                correct_windows,

            "effective_accuracy":
                effective_accuracy,

            "valid_only_accuracy":
                valid_only_accuracy,

            "mean_p_prone":
                mean_p,
        }

        segment_rows.append(
            segment_result
        )

        print(
            f"  coverage={coverage:.4f} "
            f"effective_acc="
            f"{effective_accuracy:.4f} "
            f"valid_only_acc="
            f"{valid_only_accuracy:.4f} "
            f"unknown="
            f"{unknown_windows}/{total_windows} "
            f"mean_p="
            f"{mean_p if mean_p is not None else 'NA'}"
        )

    # =========================================================================
    # Sanity check historical sampling counts
    # =========================================================================

    if (
        total_samples
        !=
        EXPECTED_TOTAL_SAMPLES
    ):

        raise RuntimeError(
            "\nHistorical sample-count mismatch.\n"
            f"Expected: {EXPECTED_TOTAL_SAMPLES}\n"
            f"Actual  : {total_samples}"
        )

    if (
        len(
            window_rows
        )
        !=
        EXPECTED_TOTAL_WINDOWS
    ):

        raise RuntimeError(
            "\nHistorical window-count mismatch.\n"
            f"Expected: {EXPECTED_TOTAL_WINDOWS}\n"
            f"Actual  : {len(window_rows)}"
        )

    # =========================================================================
    # Overall metrics
    # =========================================================================

    safe_recall = (
        class_recall_effective(
            window_rows,
            "SAFE"
        )
    )

    prone_recall = (
        class_recall_effective(
            window_rows,
            "PRONE"
        )
    )

    balanced_accuracy = (
        safe_recall
        +
        prone_recall
    ) / 2.0

    total_valid_windows = sum(
        row[
            "prediction"
        ]
        !=
        "UNKNOWN"
        for row in window_rows
    )

    sequence_coverage = (
        total_valid_windows
        /
        len(
            window_rows
        )
    )

    unknown_safe = sum(
        (
            row[
                "true_label"
            ]
            ==
            "SAFE"
            and
            row[
                "prediction"
            ]
            ==
            "UNKNOWN"
        )
        for row in window_rows
    )

    unknown_prone = sum(
        (
            row[
                "true_label"
            ]
            ==
            "PRONE"
            and
            row[
                "prediction"
            ]
            ==
            "UNKNOWN"
        )
        for row in window_rows
    )

    tn = fp = fn = tp = 0

    for row in window_rows:

        true = row[
            "true_label"
        ]

        pred = row[
            "prediction"
        ]

        if pred == "UNKNOWN":
            continue

        if (
            true == "SAFE"
            and
            pred == "SAFE"
        ):

            tn += 1

        elif (
            true == "SAFE"
            and
            pred == "PRONE"
        ):

            fp += 1

        elif (
            true == "PRONE"
            and
            pred == "SAFE"
        ):

            fn += 1

        elif (
            true == "PRONE"
            and
            pred == "PRONE"
        ):

            tp += 1

    worst_segment = min(
        segment_rows,
        key=lambda row:
            row[
                "effective_accuracy"
            ]
    )

    # =========================================================================
    # Compare against original Candidate V2 historical result
    # =========================================================================

    deltas = {
        "balanced_accuracy":
            balanced_accuracy
            -
            HISTORICAL_BASELINE[
                "balanced_accuracy"
            ],

        "safe_recall":
            safe_recall
            -
            HISTORICAL_BASELINE[
                "safe_recall"
            ],

        "prone_recall":
            prone_recall
            -
            HISTORICAL_BASELINE[
                "prone_recall"
            ],

        "sequence_coverage":
            sequence_coverage
            -
            HISTORICAL_BASELINE[
                "sequence_coverage"
            ],

        "worst_segment_effective_accuracy":
            worst_segment[
                "effective_accuracy"
            ]
            -
            HISTORICAL_BASELINE[
                "worst_segment_effective_accuracy"
            ],
    }

    # Diagnostic only.
    # This is NOT an independent acceptance gate.
    regression_improved = (
        sequence_coverage
        >
        HISTORICAL_BASELINE[
            "sequence_coverage"
        ]
        and
        balanced_accuracy
        >
        HISTORICAL_BASELINE[
            "balanced_accuracy"
        ]
        and
        safe_recall
        >
        HISTORICAL_BASELINE[
            "safe_recall"
        ]
    )

    diagnostic_status = (
        "HISTORICAL_REGRESSION_IMPROVED"
        if regression_improved
        else
        "HISTORICAL_REGRESSION_NOT_IMPROVED"
    )

    # =========================================================================
    # Save
    # =========================================================================

    frame_csv = (
        OUT
        /
        "STEP252A_FRAME_RESULTS.csv"
    )

    window_csv = (
        OUT
        /
        "STEP252A_WINDOW_RESULTS.csv"
    )

    segment_csv = (
        OUT
        /
        "STEP252A_SEGMENT_RESULTS.csv"
    )

    result_json = (
        OUT
        /
        "STEP252A_RESULT.json"
    )

    write_csv(
        frame_csv,
        frame_rows
    )

    write_csv(
        window_csv,
        window_rows
    )

    write_csv(
        segment_csv,
        segment_rows
    )

    result = {
        "step":
            "STEP252A",

        "status":
            diagnostic_status,

        "purpose":
            (
                "Historical TEST3 regression diagnostic "
                "for frozen Candidate V3.1"
            ),

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1",

        "candidate_sha256":
            model_sha,

        "test_data":
            "Previously consumed Fresh TEST3",

        "segments":
            segment_rows,

        "metrics": {
            "total_samples":
                total_samples,

            "total_windows":
                len(
                    window_rows
                ),

            "sequence_coverage":
                sequence_coverage,

            "balanced_accuracy":
                balanced_accuracy,

            "safe_recall":
                safe_recall,

            "prone_recall":
                prone_recall,

            "valid_only_confusion_matrix":
                [
                    [
                        tn,
                        fp
                    ],
                    [
                        fn,
                        tp
                    ]
                ],

            "unknown_safe":
                unknown_safe,

            "unknown_prone":
                unknown_prone,

            "worst_segment":
                worst_segment,

            "localizer_frame_sources": {
                "LOWBOX":
                    lowbox_count,

                "FULLFRAME":
                    fullframe_count,

                "INVALID":
                    invalid_count,
            },
        },

        "historical_candidate_v2_baseline":
            HISTORICAL_BASELINE,

        "delta_vs_candidate_v2":
            deltas,

        "methodology": {
            "historical_test3_data_reused":
                True,

            "fresh_test3_acceptance_rerun":
                False,

            "original_test3_reject_changed":
                False,

            "independent_validation_claim":
                False,

            "tuning_from_result_permitted":
                False,

            "infact_rest_used":
                False,

            "fresh_test4_claim":
                False,
        },

        "note":
            (
                "This result may demonstrate correction of "
                "previously observed failure modes, especially "
                "localization/coverage failure, but cannot be "
                "used as independent validation because TEST3 "
                "was previously consumed."
            ),
    }

    result_json.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # =========================================================================
    # Terminal
    # =========================================================================

    print()
    print("=" * 120)

    print(
        "STEP252A HISTORICAL REGRESSION RESULT"
    )

    print("=" * 120)

    print(
        f"Samples            : "
        f"{total_samples}"
    )

    print(
        f"Windows            : "
        f"{len(window_rows)}"
    )

    print()

    print(
        f"Sequence coverage  : "
        f"{sequence_coverage:.4f} "
        f"(old {HISTORICAL_BASELINE['sequence_coverage']:.4f}, "
        f"delta {deltas['sequence_coverage']:+.4f})"
    )

    print(
        f"Balanced Accuracy  : "
        f"{balanced_accuracy:.4f} "
        f"(old {HISTORICAL_BASELINE['balanced_accuracy']:.4f}, "
        f"delta {deltas['balanced_accuracy']:+.4f})"
    )

    print(
        f"SAFE recall        : "
        f"{safe_recall:.4f} "
        f"(old {HISTORICAL_BASELINE['safe_recall']:.4f}, "
        f"delta {deltas['safe_recall']:+.4f})"
    )

    print(
        f"PRONE recall       : "
        f"{prone_recall:.4f} "
        f"(old {HISTORICAL_BASELINE['prone_recall']:.4f}, "
        f"delta {deltas['prone_recall']:+.4f})"
    )

    print()

    print(
        "Valid-only confusion matrix:",
        [
            [
                tn,
                fp
            ],
            [
                fn,
                tp
            ]
        ]
    )

    print(
        "UNKNOWN SAFE:",
        unknown_safe
    )

    print(
        "UNKNOWN PRONE:",
        unknown_prone
    )

    print()

    print(
        "Localizer frames:"
    )

    print(
        "  LOWBOX    :",
        lowbox_count
    )

    print(
        "  FULLFRAME :",
        fullframe_count
    )

    print(
        "  INVALID   :",
        invalid_count
    )

    print()

    print(
        "Worst segment:",
        worst_segment[
            "segment_id"
        ],
        f"effective_acc="
        f"{worst_segment['effective_accuracy']:.4f}"
    )

    print()

    print(
        "DIAGNOSTIC STATUS:",
        diagnostic_status
    )

    print()

    print(
        "Historical TEST3 data reused: TRUE"
    )

    print(
        "Original TEST3 decision remains: REJECT"
    )

    print(
        "Independent validation claim: FALSE"
    )

    print(
        "Fresh TEST4 claim: FALSE"
    )

    print(
        "Tuning from this result permitted: FALSE"
    )

    print()

    print(
        "RESULT:",
        result_json
    )

    print(
        "FRAME CSV:",
        frame_csv
    )

    print(
        "WINDOW CSV:",
        window_csv
    )

    print(
        "SEGMENT CSV:",
        segment_csv
    )


if __name__ == "__main__":
    main()
