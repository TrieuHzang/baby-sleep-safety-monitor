#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json


V3 = Path("/home/pi4/posture_candidate_v3")

MODEL = (
    V3
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v3_1.joblib"
)

STEP252A = (
    V3
    / "evidence"
    / "step252a_historical_test3_regression"
)

RESULT = (
    STEP252A
    / "STEP252A_RESULT.json"
)

FRAME_CSV = (
    STEP252A
    / "STEP252A_FRAME_RESULTS.csv"
)

WINDOW_CSV = (
    STEP252A
    / "STEP252A_WINDOW_RESULTS.csv"
)

SEGMENT_CSV = (
    STEP252A
    / "STEP252A_SEGMENT_RESULTS.csv"
)

OUT = (
    V3
    / "evidence"
    / "step252b_historical_regression_lock"
)

LOCK = (
    OUT
    / "CANDIDATE_V3_1_HISTORICAL_REGRESSION_LOCK.json"
)

EXPECTED_MODEL_SHA = (
    "91d1f1907c7636405dad04f12b1e8356"
    "629441a21ffabb46c9629ddec4aae828"
)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            b = f.read(1024 * 1024)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def require(path):

    if not path.exists():
        raise FileNotFoundError(path)


def main():

    print("=" * 112)
    print(
        "STEP252B - LOCK HISTORICAL TEST3 REGRESSION EVIDENCE"
    )
    print("=" * 112)

    for p in [
        MODEL,
        RESULT,
        FRAME_CSV,
        WINDOW_CSV,
        SEGMENT_CSV,
    ]:
        require(p)

    model_sha = sha256(MODEL)

    if model_sha != EXPECTED_MODEL_SHA:

        raise RuntimeError(
            "Candidate V3.1 SHA mismatch"
        )

    result = json.loads(
        RESULT.read_text(
            encoding="utf-8"
        )
    )

    if (
        result["status"]
        !=
        "HISTORICAL_REGRESSION_IMPROVED"
    ):
        raise RuntimeError(
            "STEP252A did not report improvement."
        )

    m = result["metrics"]

    lock = {
        "step":
            "STEP252B",

        "status":
            "HISTORICAL_REGRESSION_EVIDENCE_LOCKED",

        "candidate":
            "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1",

        "candidate_model":
            str(MODEL),

        "candidate_model_sha256":
            model_sha,

        "historical_test3_regression": {
            "sequence_coverage":
                m["sequence_coverage"],

            "balanced_accuracy":
                m["balanced_accuracy"],

            "safe_recall":
                m["safe_recall"],

            "prone_recall":
                m["prone_recall"],

            "unknown_safe":
                m["unknown_safe"],

            "unknown_prone":
                m["unknown_prone"],

            "localizer_frame_sources":
                m["localizer_frame_sources"],

            "worst_segment":
                m["worst_segment"],
        },

        "original_candidate_v2_test3": {
            "sequence_coverage":
                0.4500,

            "balanced_accuracy":
                0.5104,

            "safe_recall":
                0.2083,

            "prone_recall":
                0.8125,

            "final_decision":
                "REJECT"
        },

        "evidence": {
            "result_json": {
                "path":
                    str(RESULT),

                "sha256":
                    sha256(RESULT),
            },

            "frame_csv": {
                "path":
                    str(FRAME_CSV),

                "sha256":
                    sha256(FRAME_CSV),
            },

            "window_csv": {
                "path":
                    str(WINDOW_CSV),

                "sha256":
                    sha256(WINDOW_CSV),
            },

            "segment_csv": {
                "path":
                    str(SEGMENT_CSV),

                "sha256":
                    sha256(SEGMENT_CSV),
            },
        },

        "interpretation": {
            "localization_failure_substantially_reduced":
                True,

            "historical_regression_improved":
                True,

            "candidate_v2_original_reject_overridden":
                False,

            "independent_generalization_validated":
                False,

            "eligible_for_controlled_system_integration":
                True
        },

        "methodology": {
            "test3_is_previously_consumed":
                True,

            "result_is_not_fresh_test":
                True,

            "result_may_not_be_used_for_further_tuning":
                True,

            "candidate_v3_1_mutated_after_regression":
                False
        },

        "candidate_status":
            "FROZEN_READY_FOR_CONTROLLED_SYSTEM_INTEGRATION",

        "next_action":
            "CONTROLLED_PI_CAMERA_END_TO_END_VALIDATION"
    }

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    LOCK.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    lock_sha = sha256(
        LOCK
    )

    (
        OUT
        / "CANDIDATE_V3_1_HISTORICAL_REGRESSION_LOCK_SHA256.txt"
    ).write_text(
        f"{lock_sha}  {LOCK}\n",
        encoding="utf-8"
    )

    print()
    print("Candidate model SHA256:")
    print(model_sha)

    print()
    print("Historical regression:")
    print(
        f"  Coverage     : "
        f"{m['sequence_coverage']:.4f}"
    )
    print(
        f"  BA           : "
        f"{m['balanced_accuracy']:.4f}"
    )
    print(
        f"  SAFE recall  : "
        f"{m['safe_recall']:.4f}"
    )
    print(
        f"  PRONE recall : "
        f"{m['prone_recall']:.4f}"
    )
    print(
        f"  UNKNOWN SAFE : "
        f"{m['unknown_safe']}"
    )
    print(
        f"  UNKNOWN PRONE: "
        f"{m['unknown_prone']}"
    )

    print()
    print("=" * 112)
    print("STEP252B RESULT")
    print("=" * 112)

    print(
        "STATUS:",
        lock["status"]
    )

    print(
        "CANDIDATE STATUS:",
        lock["candidate_status"]
    )

    print(
        "Independent generalization validated: FALSE"
    )

    print(
        "Candidate V2 TEST3 original decision remains: REJECT"
    )

    print(
        "Further tuning from TEST3 permitted: FALSE"
    )

    print(
        "LOCK:",
        LOCK
    )

    print(
        "LOCK SHA256:",
        lock_sha
    )

    print(
        "NEXT ACTION:",
        lock["next_action"]
    )


if __name__ == "__main__":
    main()
