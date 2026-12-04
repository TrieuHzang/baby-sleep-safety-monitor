#!/usr/bin/env python3

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path("/home/pi4/posture_candidate_v2")
TEST3 = ROOT / "fresh_test3"

SAMPLES = (
    TEST3
    / "evidence"
    / "step247_one_time_evaluation"
    / "test3_samples.csv"
)

OUT = (
    TEST3
    / "evidence"
    / "step248b_baby_threshold_audit"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

# Detector itself was already executed with conf=0.001.
# So score=0 means no returned detection at >=0.001.
THRESHOLDS = [
    0.020,
    0.015,
    0.010,
    0.005,
    0.001,
]


def read_rows():
    with SAMPLES.open(
        encoding="utf-8",
        newline=""
    ) as f:
        return list(
            csv.DictReader(f)
        )


def main():

    rows = read_rows()

    no_baby = [
        r for r in rows
        if r["reason"] == "NO_BABY"
    ]

    by_segment = defaultdict(list)

    for r in no_baby:
        by_segment[
            r["segment_id"]
        ].append(r)

    print("=" * 105)
    print(
        "STEP248B - BABY DETECTOR THRESHOLD SALVAGE AUDIT"
    )
    print("=" * 105)

    print(
        "NO NEW INFERENCE PERFORMED"
    )

    print(
        "Source: frozen STEP247 sample CSV only"
    )

    print()

    print(
        "Total samples:",
        len(rows)
    )

    print(
        "NO_BABY samples:",
        len(no_baby)
    )

    scores = [
        float(
            r["baby_confidence"]
        )
        for r in no_baby
    ]

    zero_count = sum(
        score < 0.001
        for score in scores
    )

    print(
        "NO detection returned at conf>=0.001:",
        zero_count
    )

    print(
        "Fraction with no usable YOLO proposal:",
        f"{zero_count / max(1,len(scores)):.4f}"
    )

    print()
    print("=" * 105)
    print(
        "GLOBAL HYPOTHETICAL THRESHOLD RECOVERY"
    )
    print("=" * 105)

    global_result = {}

    for threshold in THRESHOLDS:

        recoverable = sum(
            score >= threshold
            for score in scores
        )

        still_missing = (
            len(scores)
            -
            recoverable
        )

        rate = (
            recoverable
            /
            len(scores)
            if scores
            else 0.0
        )

        global_result[
            str(threshold)
        ] = {
            "recoverable_proposals":
                recoverable,

            "still_missing":
                still_missing,

            "proposal_recovery_rate":
                rate,
        }

        print(
            f"threshold={threshold:0.3f} "
            f"recoverable={recoverable:2d}/{len(scores):2d} "
            f"rate={rate:.4f} "
            f"still_missing={still_missing:2d}"
        )

    print()
    print("=" * 105)
    print(
        "PER-SEGMENT NO_BABY CONFIDENCE DISTRIBUTION"
    )
    print("=" * 105)

    segment_result = {}

    for segment in sorted(
        by_segment
    ):

        rr = by_segment[
            segment
        ]

        ss = [
            float(
                r[
                    "baby_confidence"
                ]
            )
            for r in rr
        ]

        print()
        print(
            f"{segment:22s} "
            f"NO_BABY={len(ss):2d} "
            f"min={min(ss):.5f} "
            f"mean={sum(ss)/len(ss):.5f} "
            f"max={max(ss):.5f}"
        )

        threshold_result = {}

        for threshold in THRESHOLDS:

            n = sum(
                x >= threshold
                for x in ss
            )

            threshold_result[
                str(threshold)
            ] = n

            print(
                f"    >= {threshold:0.3f}: "
                f"{n:2d}/{len(ss):2d}"
            )

        segment_result[
            segment
        ] = {
            "no_baby":
                len(ss),

            "min":
                min(ss),

            "mean":
                sum(ss) / len(ss),

            "max":
                max(ss),

            "recoverable_by_threshold":
                threshold_result,
        }

    # ---------------------------------------------------------------
    # Confidence bands
    # ---------------------------------------------------------------

    bands = {
        "NO_PROPOSAL_<0.001":
            0,

        "0.001_to_<0.005":
            0,

        "0.005_to_<0.010":
            0,

        "0.010_to_<0.015":
            0,

        "0.015_to_<0.020":
            0,
    }

    for score in scores:

        if score < 0.001:
            bands[
                "NO_PROPOSAL_<0.001"
            ] += 1

        elif score < 0.005:
            bands[
                "0.001_to_<0.005"
            ] += 1

        elif score < 0.010:
            bands[
                "0.005_to_<0.010"
            ] += 1

        elif score < 0.015:
            bands[
                "0.010_to_<0.015"
            ] += 1

        else:
            bands[
                "0.015_to_<0.020"
            ] += 1

    print()
    print("=" * 105)
    print(
        "CONFIDENCE BANDS"
    )
    print("=" * 105)

    for name, count in bands.items():
        print(
            f"{name:24s}: {count:2d}"
        )

    # ---------------------------------------------------------------
    # Engineering decision hint
    # ---------------------------------------------------------------

    proposals_at_001 = sum(
        score >= 0.001
        for score in scores
    )

    threshold_only_upper_bound = (
        proposals_at_001
        /
        len(scores)
        if scores
        else 0.0
    )

    if threshold_only_upper_bound >= 0.80:

        recommendation = (
            "LOWER_THRESHOLD_WORTH_DEVELOPMENT_TESTING"
        )

    else:

        recommendation = (
            "THRESHOLD_ONLY_INSUFFICIENT_"
            "FALLBACK_LOCALIZER_REQUIRED"
        )

    print()
    print("=" * 105)
    print(
        "STEP248B ENGINEERING CONCLUSION"
    )
    print("=" * 105)

    print(
        "Maximum proposal recovery possible "
        "from threshold-only change:",
        f"{threshold_only_upper_bound:.4f}"
    )

    print(
        "RECOMMENDATION:",
        recommendation
    )

    print(
        "NO TEST3 RERUN PERFORMED"
    )

    summary = {
        "step":
            "STEP248B",

        "new_inference_performed":
            False,

        "fresh_test3_rerun":
            False,

        "candidate_v2_modified":
            False,

        "no_baby_samples":
            len(no_baby),

        "confidence_bands":
            bands,

        "global_threshold_recovery":
            global_result,

        "per_segment":
            segment_result,

        "threshold_only_upper_bound":
            threshold_only_upper_bound,

        "recommendation":
            recommendation,
    }

    output = OUT / "summary.json"

    output.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "SUMMARY:",
        output
    )


if __name__ == "__main__":
    main()
