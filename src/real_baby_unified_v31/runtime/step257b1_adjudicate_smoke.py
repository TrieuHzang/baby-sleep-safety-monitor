#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json


ROOT = Path(
    "/home/pi4/real_baby_unified_v31"
)

RESULT = (
    ROOT
    / "evidence"
    / "step257b"
    / "STEP257B_RESULT.json"
)

OLD_LOCK = (
    ROOT
    / "locks"
    / "STEP257B_CONTROLLED_UNIFIED_SMOKE_LOCK.json"
)

NEW_LOCK = (
    ROOT
    / "locks"
    / "STEP257B1_FUNCTIONAL_ADJUDICATION_LOCK.json"
)

EXPECTED_RESULT_SHA = (
    "2de8b06b4e59013d36b3c8c622411265"
    "025d2eae9fc048fbb234dc3dec0670c3"
)

EXPECTED_OLD_LOCK_SHA = (
    "cb5994890339c3f1bc0ee81ca80712bd"
    "4efd755edd60297a929accc62b7c988f"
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


def main():

    print("=" * 120)
    print(
        "STEP257B-1 - ADJUDICATE "
        "UNIFIED FUNCTIONAL SMOKE"
    )
    print("=" * 120)

    if NEW_LOCK.exists():

        raise RuntimeError(
            "STEP257B-1 lock already exists."
        )

    for p in [
        RESULT,
        OLD_LOCK,
    ]:

        if not p.exists():

            raise FileNotFoundError(
                p
            )

    result_sha = sha256(
        RESULT
    )

    old_lock_sha = sha256(
        OLD_LOCK
    )

    if result_sha != EXPECTED_RESULT_SHA:

        raise RuntimeError(
            "STEP257B result SHA mismatch."
        )

    if old_lock_sha != EXPECTED_OLD_LOCK_SHA:

        raise RuntimeError(
            "STEP257B old lock SHA mismatch."
        )

    result = json.loads(
        RESULT.read_text(
            encoding="utf-8"
        )
    )

    checks = result[
        "checks"
    ]

    recomputed_pass = all(
        bool(v)
        for v in checks.values()
    )

    functional_checks = {
        "minimum_sampled_frames":
            bool(
                checks[
                    "minimum_sampled_frames"
                ]
            ),

        "runtime_no_exception":
            bool(
                checks[
                    "runtime_no_exception"
                ]
            ),

        "posture_branch_produced_decision":
            bool(
                checks[
                    "posture_branch_produced_decision"
                ]
            ),

        "face_branch_evaluated":
            bool(
                checks[
                    "face_branch_evaluated"
                ]
            ),

        "dynamic_head_roi_observed":
            bool(
                checks[
                    "dynamic_head_roi_observed"
                ]
            ),

        "no_alert_leak":
            bool(
                checks[
                    "no_alert_leak"
                ]
            ),

        "telegram_hard_off":
            bool(
                checks[
                    "telegram_hard_off"
                ]
            ),

        "source_is_development":
            bool(
                checks[
                    "source_is_development"
                ]
            ),

        "fresh_test_used_is_false":
            (
                checks[
                    "fresh_test_used"
                ]
                is False
            ),

        "accuracy_gate_used_is_false":
            (
                checks[
                    "accuracy_gate_used"
                ]
                is False
            ),
    }

    #
    # Important:
    # fresh_test_used=False and accuracy_gate_used=False
    # are PASS conditions, not failed boolean gates.
    #
    corrected_pass = all(
        functional_checks.values()
    )

    if not corrected_pass:

        raise RuntimeError(
            "Functional adjudication did not PASS."
        )

    mean_ms = float(
        result[
            "summary"
        ][
            "mean_processing_ms"
        ]
    )

    estimated_hz = (
        1000.0
        /
        mean_ms
        if mean_ms > 0
        else None
    )

    adjudication = {
        "step":
            "STEP257B_1",

        "status":
            "STEP257B_FUNCTIONAL_SMOKE_PASS_ADJUDICATED",

        "reason":
            (
                "Original STEP257B used all(checks.values()). "
                "Two methodology fields, fresh_test_used=False "
                "and accuracy_gate_used=False, were correctly FALSE "
                "by design but were mistakenly treated as failing gates."
            ),

        "original_decision":
            result[
                "status"
            ],

        "original_result_sha256":
            result_sha,

        "original_lock_sha256":
            old_lock_sha,

        "original_evidence_mutated":
            False,

        "inference_rerun":
            False,

        "model_mutated":
            False,

        "threshold_mutated":
            False,

        "functional_checks":
            functional_checks,

        "functional_pass":
            True,

        "summary": {
            "sampled_frames":
                result[
                    "summary"
                ][
                    "sampled_frames"
                ],

            "posture_decision_frames":
                result[
                    "summary"
                ][
                    "posture_decision_frames"
                ],

            "face_evaluated_frames":
                result[
                    "summary"
                ][
                    "face_evaluated_frames"
                ],

            "dynamic_head_roi_frames":
                result[
                    "summary"
                ][
                    "dynamic_head_roi_frames"
                ],

            "alert_leaks":
                result[
                    "summary"
                ][
                    "alert_leaks"
                ],

            "telegram_leaks":
                result[
                    "summary"
                ][
                    "telegram_leaks"
                ],

            "mean_processing_ms":
                mean_ms,

            "estimated_sequential_hz":
                estimated_hz,
        },

        "performance_note": {
            "four_hz_contract":
                True,

            "current_sequential_runtime_meets_4hz":
                (
                    mean_ms
                    <=
                    250.0
                ),

            "performance_is_not_step257b_functional_gate":
                True,

            "optimization_required_before_final_live_claim":
                (
                    mean_ms
                    >
                    250.0
                ),
        },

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

        "next_action":
            "STEP257C_MAIN_RUNTIME_INTEGRATION_WITH_CADENCE_CONTROL",
    }

    NEW_LOCK.write_text(
        json.dumps(
            adjudication,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "ORIGINAL STATUS:",
        result[
            "status"
        ]
    )

    print(
        "ROOT CAUSE:",
        (
            "fresh_test_used=False and "
            "accuracy_gate_used=False were "
            "mistakenly passed into all()."
        )
    )

    print()

    print(
        "FUNCTIONAL CHECKS:",
        functional_checks
    )

    print()

    print(
        "Sampled frames         :",
        adjudication[
            "summary"
        ][
            "sampled_frames"
        ]
    )

    print(
        "Posture decisions      :",
        adjudication[
            "summary"
        ][
            "posture_decision_frames"
        ]
    )

    print(
        "Face evaluated         :",
        adjudication[
            "summary"
        ][
            "face_evaluated_frames"
        ]
    )

    print(
        "Dynamic head ROI       :",
        adjudication[
            "summary"
        ][
            "dynamic_head_roi_frames"
        ]
    )

    print(
        "Alert leaks            :",
        adjudication[
            "summary"
        ][
            "alert_leaks"
        ]
    )

    print(
        "Telegram leaks         :",
        adjudication[
            "summary"
        ][
            "telegram_leaks"
        ]
    )

    print()

    print(
        "Mean processing ms     :",
        f"{mean_ms:.2f}"
    )

    print(
        "Estimated sequential Hz:",
        f"{estimated_hz:.2f}"
    )

    print(
        "Meets 4 Hz sequential  :",
        mean_ms <= 250.0
    )

    print()

    print("=" * 120)

    print(
        "STEP257B-1 RESULT"
    )

    print("=" * 120)

    print(
        "STATUS:",
        adjudication[
            "status"
        ]
    )

    print(
        "Original evidence mutated: FALSE"
    )

    print(
        "Inference rerun          : FALSE"
    )

    print(
        "Model mutated            : FALSE"
    )

    print(
        "Functional integration   : PASS"
    )

    print(
        "Performance optimization : REQUIRED"
    )

    print(
        "ALERTS                    : OFF"
    )

    print()

    print(
        "LOCK:",
        NEW_LOCK
    )

    print(
        "LOCK SHA256:",
        sha256(
            NEW_LOCK
        )
    )

    print(
        "NEXT ACTION:",
        adjudication[
            "next_action"
        ]
    )


if __name__ == "__main__":
    main()
