#!/usr/bin/env python3
"""STEP260R-14 - Strict UNKNOWN policy for REAL BABY V31.

Candidate only.
Frozen sources are never modified.
No camera, audio, database, Telegram or SMS operations.
"""

import copy
import hashlib
import math
import sys

from pathlib import Path

GATE_ROOT = Path("/home/pi4/step259j_candidate")
POLICY_ROOT = Path("/home/pi4/step259m_candidate")

sys.path.insert(0, str(GATE_ROOT))
sys.path.insert(0, str(POLICY_ROOT))

from step259j_gate_wrapper import THR

from step259m_unknown_policy import (
    apply_unknown as baseline_apply_unknown,
    make_sample,
)


EXPECTED = {
    Path(
        "/home/pi4/step259j_candidate/"
        "step259j_gate_wrapper.py"
    ): "9f3fbb13631cdc8d5eca3874f9e5a971f6293ab236fca0590686f06758571610",

    Path(
        "/home/pi4/step259m_candidate/"
        "step259m_unknown_policy.py"
    ): "7d97ccb31608cfa8151f6cb60024f12eaf8f5bef16a51282f6e3e5ad13f705a8",

    Path(
        "/home/pi4/real_baby_unified_v31/"
        "runtime/pi_live_runtime_v31_face_v2.py"
    ): "677dde32077187804d1915a9b86f6abd5b7d302b0701bde92a6949465d27798c",

    Path(
        "/home/pi4/real_baby_unified_v31/"
        "models/baby_detector_v4.onnx"
    ): "8d0437ff61781a7c4db7a22794c3ae96627c39553bdc74ed4690011e02d187dd",
}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def verify_sources():
    for path, expected in EXPECTED.items():
        assert path.is_file(), f"MISSING: {path}"

        actual = sha256(path)

        assert actual == expected, (
            "SOURCE_SHA_MISMATCH",
            str(path),
            actual,
        )


def apply_unknown_strict(result):
    """Fail closed unless current frame and temporal gate are valid."""

    source = copy.deepcopy(result)

    vision = source.get("vision") or {}
    gate = vision.get("gate") or {}

    original_gate = copy.deepcopy(gate)

    confidence = gate.get("gated_conf")

    confidence_valid = (
        isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and math.isfinite(confidence)
        and confidence >= THR
    )

    current_frame_valid = (
        gate.get("data_ok") is True
        and confidence_valid
    )

    # STEP259J may retain CONFIRMED_BABY for up to
    # four frames without a current valid detection.
    #
    # Force the existing STEP259M policy to reject
    # that stale confirmation for this frame.
    #
    # The original gate data is restored afterward
    # for diagnostic logging.

    if not current_frame_valid:
        gate["state"] = "NO_BABY"

        vision["gate"] = gate
        source["vision"] = vision

    output = baseline_apply_unknown(source)

    output["vision"]["gate"] = original_gate

    metadata = output["vision"]["unknown_policy"]

    metadata["current_frame_valid"] = current_frame_valid
    metadata["strict_policy"] = "STEP260R-14"

    if not current_frame_valid:
        if gate.get("data_ok") is not True:
            metadata["reason"] = "GATE_DATA_INVALID"
        else:
            metadata["reason"] = "CURRENT_FRAME_BABY_NOT_DETECTED"

    return output


def selftest():

    verify_sources()

    print("=" * 75)
    print("STEP260R-14 - STRICT UNKNOWN POLICY SELFTEST")
    print("=" * 75)

    print("SOURCE INTEGRITY: PASS")
    print("GATE THRESHOLD:", THR)

    cases = [
        (
            "NO_BABY",
            False, "NO_BABY", True, 0.0,
            "UNKNOWN",
        ),
        (
            "WAITING_CONFIRM",
            True, "UNCONFIRMED", True, 0.2,
            "UNKNOWN",
        ),
        (
            "STALE_CONFIRMED",
            True, "CONFIRMED_BABY", True, 0.0,
            "UNKNOWN",
        ),
        (
            "LOW_CONFIDENCE",
            True, "CONFIRMED_BABY", True, 0.0199,
            "UNKNOWN",
        ),
        (
            "MISSING_CONFIDENCE",
            True, "CONFIRMED_BABY", True, None,
            "UNKNOWN",
        ),
        (
            "INVALID_CONFIDENCE",
            True, "CONFIRMED_BABY", True, float("nan"),
            "UNKNOWN",
        ),
        (
            "INVALID_GATE_DATA",
            True, "CONFIRMED_BABY", False, 0.7,
            "UNKNOWN",
        ),
        (
            "FACE_NO_BABY",
            False, "CONFIRMED_BABY", True, 0.7,
            "UNKNOWN",
        ),
        (
            "VALID_CONFIRMED_BABY",
            True, "CONFIRMED_BABY", True, 0.2,
            "MULTI_RISK",
        ),
    ]

    passed = 0

    for (
        name,
        baby_present,
        gate_state,
        data_ok,
        confidence,
        expected,
    ) in cases:

        sample = make_sample(
            baby_present,
            gate_state,
            data_ok,
        )

        sample["vision"]["gate"]["gated_conf"] = confidence

        original = copy.deepcopy(sample)

        output = apply_unknown_strict(sample)

        correct_state = (
            output["unified_live_state"] == expected
        )

        alerts_off = (
            not any(output["alerts"].values())
            and not output["telegram_allowed"]
            and not any(
                output["vision"]["alerts"].values()
            )
        )

        original_unchanged = (
            sample == original
        )

        gate_preserved = (
            output["vision"]["gate"]["state"]
            == gate_state
        )

        if expected == "UNKNOWN":

            consistent = all([
                output["posture_original_state"] == "UNKNOWN",
                output["posture_live_state"] == "UNKNOWN",
                output["vision"]["posture"]["state"] == "UNKNOWN",
                output["vision"]["face"]["raw_label"] == "UNKNOWN",
                output["vision"]["unified_state"] == "UNKNOWN",
            ])

        else:
            consistent = (
                output["vision"]["unified_state"] == expected
            )

        ok = all([
            correct_state,
            alerts_off,
            original_unchanged,
            gate_preserved,
            consistent,
        ])

        passed += int(ok)

        print(
            f"{name:24s} | "
            f"OUT={output['unified_live_state']:12s} | "
            f"{'PASS' if ok else 'FAIL'}"
        )

    print("\nRESULT:", passed, "/", len(cases))

    assert passed == len(cases), "STRICT_UNKNOWN_SELFTEST_FAILED"

    verify_sources()

    print("=" * 75)
    print("STRICT UNKNOWN SELFTEST: PASS")
    print("FROZEN SOURCES: VERIFIED")
    print("TRAINING: OFF")
    print("CAMERA: OFF")
    print("MICROPHONE: OFF")
    print("TELEGRAM: OFF")
    print("SMS: OFF")
    print("SPEAKER: OFF")
    print("LIVE INTEGRATION: NOT YET")
    print("=" * 75)


if __name__ == "__main__":
    selftest()
