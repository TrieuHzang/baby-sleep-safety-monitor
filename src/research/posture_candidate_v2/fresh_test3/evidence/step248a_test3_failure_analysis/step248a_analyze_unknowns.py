#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import csv
import json


ROOT = Path(
    "/home/pi4/posture_candidate_v2"
)

TEST3 = (
    ROOT
    / "fresh_test3"
)

STEP247 = (
    TEST3
    / "evidence"
    / "step247_one_time_evaluation"
)

SAMPLES = (
    STEP247
    / "test3_samples.csv"
)

WINDOWS = (
    STEP247
    / "test3_windows.csv"
)

RESULT = (
    STEP247
    / "STEP247_FRESH_TEST3_RESULT.json"
)

OUT = (
    TEST3
    / "evidence"
    / "step248a_test3_failure_analysis"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


def read_csv(path):

    with path.open(
        encoding="utf-8",
        newline=""
    ) as f:

        return list(
            csv.DictReader(f)
        )


def as_bool(value):

    return (
        str(value)
        .strip()
        .lower()
        in (
            "true",
            "1",
            "yes"
        )
    )


def main():

    print("=" * 110)
    print(
        "STEP248A - FRESH TEST3 FAILURE POST-MORTEM"
    )
    print("=" * 110)

    print(
        "NO INFERENCE WILL BE RUN."
    )

    print(
        "Analysis source: STEP247 CSV artifacts only."
    )

    samples = read_csv(
        SAMPLES
    )

    windows = read_csv(
        WINDOWS
    )

    result = json.loads(
        RESULT.read_text(
            encoding="utf-8"
        )
    )

    by_segment = defaultdict(
        list
    )

    for row in samples:

        by_segment[
            row[
                "segment_id"
            ]
        ].append(
            row
        )

    summary = {}

    print()
    print("=" * 110)
    print(
        "SAMPLE-LEVEL QUALITY GATE ANALYSIS"
    )
    print("=" * 110)

    for segment in sorted(
        by_segment
    ):

        rows = by_segment[
            segment
        ]

        reasons = Counter()

        valid_count = 0

        invalid_count = 0

        valid_core = []

        valid_baby = []

        invalid_core = []

        invalid_baby = []

        for row in rows:

            valid = as_bool(
                row[
                    "valid"
                ]
            )

            reason = (
                row[
                    "reason"
                ]
                or "UNKNOWN_REASON"
            )

            reasons[
                reason
            ] += 1

            baby_conf = row.get(
                "baby_confidence",
                ""
            )

            core_min = row.get(
                "core_min",
                ""
            )

            if valid:

                valid_count += 1

                if baby_conf not in (
                    "",
                    None
                ):
                    valid_baby.append(
                        float(
                            baby_conf
                        )
                    )

                if core_min not in (
                    "",
                    None
                ):
                    valid_core.append(
                        float(
                            core_min
                        )
                    )

            else:

                invalid_count += 1

                if baby_conf not in (
                    "",
                    None
                ):
                    invalid_baby.append(
                        float(
                            baby_conf
                        )
                    )

                if core_min not in (
                    "",
                    None
                ):
                    invalid_core.append(
                        float(
                            core_min
                        )
                    )

        total = len(
            rows
        )

        valid_rate = (
            valid_count
            /
            total
            if total
            else 0.0
        )

        print()
        print(
            f"{segment:22s} "
            f"samples={total:3d} "
            f"valid={valid_count:3d} "
            f"invalid={invalid_count:3d} "
            f"valid_rate={valid_rate:.4f}"
        )

        print(
            "  reasons:",
            dict(
                reasons
            )
        )

        if valid_baby:

            print(
                "  valid baby conf "
                f"min/mean/max = "
                f"{min(valid_baby):.4f}/"
                f"{sum(valid_baby)/len(valid_baby):.4f}/"
                f"{max(valid_baby):.4f}"
            )

        if valid_core:

            print(
                "  valid core_min "
                f"min/mean/max = "
                f"{min(valid_core):.4f}/"
                f"{sum(valid_core)/len(valid_core):.4f}/"
                f"{max(valid_core):.4f}"
            )

        if invalid_baby:

            print(
                "  invalid baby conf "
                f"min/mean/max = "
                f"{min(invalid_baby):.4f}/"
                f"{sum(invalid_baby)/len(invalid_baby):.4f}/"
                f"{max(invalid_baby):.4f}"
            )

        if invalid_core:

            print(
                "  invalid core_min "
                f"min/mean/max = "
                f"{min(invalid_core):.4f}/"
                f"{sum(invalid_core)/len(invalid_core):.4f}/"
                f"{max(invalid_core):.4f}"
            )

        summary[
            segment
        ] = {
            "samples":
                total,

            "valid_samples":
                valid_count,

            "invalid_samples":
                invalid_count,

            "valid_rate":
                valid_rate,

            "reason_counts":
                dict(
                    reasons
                ),
        }

    print()
    print("=" * 110)
    print(
        "GLOBAL INVALID-SAMPLE REASONS"
    )
    print("=" * 110)

    global_reasons = Counter()

    for row in samples:

        if not as_bool(
            row[
                "valid"
            ]
        ):

            global_reasons[
                row[
                    "reason"
                ]
                or
                "UNKNOWN_REASON"
            ] += 1

    total_invalid = sum(
        global_reasons.values()
    )

    for reason, count in (
        global_reasons
        .most_common()
    ):

        fraction = (
            count
            /
            total_invalid
            if total_invalid
            else 0.0
        )

        print(
            f"{reason:30s} "
            f"{count:4d} "
            f"({fraction:.3f})"
        )

    print()
    print("=" * 110)
    print(
        "UNKNOWN WINDOWS BY SEGMENT"
    )
    print("=" * 110)

    unknown_by_segment = Counter()

    total_by_segment = Counter()

    for row in windows:

        segment = row[
            "segment_id"
        ]

        total_by_segment[
            segment
        ] += 1

        if (
            row[
                "prediction"
            ]
            ==
            "UNKNOWN"
        ):

            unknown_by_segment[
                segment
            ] += 1

    for segment in sorted(
        total_by_segment
    ):

        unknown = (
            unknown_by_segment[
                segment
            ]
        )

        total = (
            total_by_segment[
                segment
            ]
        )

        print(
            f"{segment:22s} "
            f"unknown={unknown:3d}/{total:3d} "
            f"rate={unknown/total:.4f}"
        )

    analysis = {
        "step":
            "STEP248A",

        "purpose":
            (
                "Post-mortem analysis of frozen STEP247 "
                "Fresh TEST3 artifacts only"
            ),

        "new_inference_performed":
            False,

        "fresh_test3_rerun":
            False,

        "candidate_v2_modified":
            False,

        "step247_decision":
            result[
                "decision"
            ],

        "step247_metrics":
            result[
                "metrics"
            ],

        "sample_level":
            summary,

        "global_invalid_reasons":
            dict(
                global_reasons
            ),
    }

    output = (
        OUT
        / "summary.json"
    )

    output.write_text(
        json.dumps(
            analysis,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 110)
    print(
        "STEP248A CONCLUSION INPUT"
    )
    print("=" * 110)

    print(
        "STEP247 FINAL DECISION:",
        result[
            "decision"
        ]
    )

    print(
        "New inference performed: FALSE"
    )

    print(
        "Fresh TEST3 rerun: FALSE"
    )

    print(
        "Candidate V2 modified: FALSE"
    )

    print()
    print(
        "SUMMARY:",
        output
    )


if __name__ == "__main__":
    main()
