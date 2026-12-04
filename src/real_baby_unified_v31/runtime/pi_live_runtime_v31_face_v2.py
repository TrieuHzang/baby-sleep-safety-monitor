#!/usr/bin/env python3

from pathlib import Path
from collections import deque

import argparse
import hashlib
import importlib.util
import json
import sys
import time

import cv2
import numpy as np


ROOT = Path(
    "/home/pi4/real_baby_unified_v31"
)

ENGINE_PATH = (
    ROOT
    / "runtime"
    / "vision_engine_v31_face_v2.py"
)

A2_LOCK = (
    ROOT
    / "locks"
    / "STEP257A2_UNIFIED_RUNTIME_LOCK.json"
)

B1_LOCK = (
    ROOT
    / "locks"
    / "STEP257B1_FUNCTIONAL_ADJUDICATION_LOCK.json"
)

EXPECTED_A2_SHA = (
    "9294337f7e2213938996fbdf94257bab"
    "5efc4c316decdce9c4b59ce9a137162f"
)

EXPECTED_B1_SHA = (
    "3b06f4989e7211e90be8c8e33f5269c1"
    "a240dfe6196a420cc8a3c094111d2e85"
)

OUT = (
    ROOT
    / "evidence"
    / "step257c"
)

LOCK_PATH = (
    ROOT
    / "locks"
    / "STEP257C_MAIN_RUNTIME_LOCK.json"
)


# ---------------------------------------------------------------------
# Frozen V3.1 temporal contract
# ---------------------------------------------------------------------

TARGET_POSTURE_HZ = 4.0

TARGET_PERIOD = (
    1.0
    /
    TARGET_POSTURE_HZ
)

SEQUENCE_LENGTH = 5

# Allow limited timing jitter around 250 ms.
#
# This is NOT model tuning.
# It only determines whether live execution still satisfies
# the frozen temporal sampling contract closely enough to be
# called 4-Hz execution.
CADENCE_MIN_INTERVAL = 0.15
CADENCE_MAX_INTERVAL = 0.35

CADENCE_WINDOW = 10

MIN_INTERVALS_FOR_GATE = 4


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


def load_module(
    name,
    path,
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
            f"Cannot import {path}"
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


class CadenceGuard:

    def __init__(self):

        self.timestamps = deque(
            maxlen=
                CADENCE_WINDOW + 1
        )


    def reset(self):

        self.timestamps.clear()


    def update(
        self,
        timestamp,
    ):

        self.timestamps.append(
            float(
                timestamp
            )
        )

        intervals = []

        values = list(
            self.timestamps
        )

        for a, b in zip(
            values[:-1],
            values[1:]
        ):

            intervals.append(
                b - a
            )

        if not intervals:

            return {
                "ready":
                    False,

                "satisfied":
                    None,

                "effective_hz":
                    None,

                "mean_interval":
                    None,

                "interval_count":
                    0,
            }

        mean_interval = float(
            np.mean(
                intervals
            )
        )

        effective_hz = (
            1.0
            /
            mean_interval
            if mean_interval > 0
            else None
        )

        ready = (
            len(
                intervals
            )
            >=
            MIN_INTERVALS_FOR_GATE
        )

        satisfied = None

        if ready:

            satisfied = all(
                CADENCE_MIN_INTERVAL
                <=
                interval
                <=
                CADENCE_MAX_INTERVAL
                for interval in intervals
            )

        return {
            "ready":
                ready,

            "satisfied":
                satisfied,

            "effective_hz":
                effective_hz,

            "mean_interval":
                mean_interval,

            "interval_count":
                len(
                    intervals
                ),

            "min_interval":
                float(
                    min(
                        intervals
                    )
                ),

            "max_interval":
                float(
                    max(
                        intervals
                    )
                ),
        }


class LiveRuntime:

    def __init__(self):

        # -------------------------------------------------------------
        # Evidence integrity
        # -------------------------------------------------------------

        if sha256(
            A2_LOCK
        ) != EXPECTED_A2_SHA:

            raise RuntimeError(
                "STEP257A-2 lock mismatch."
            )

        if sha256(
            B1_LOCK
        ) != EXPECTED_B1_SHA:

            raise RuntimeError(
                "STEP257B-1 lock mismatch."
            )

        a2 = json.loads(
            A2_LOCK.read_text(
                encoding="utf-8"
            )
        )

        b1 = json.loads(
            B1_LOCK.read_text(
                encoding="utf-8"
            )
        )

        if (
            a2[
                "status"
            ]
            !=
            "REAL_INFANT_V31_FACE_V2_UNIFIED_RUNTIME_READY"
        ):

            raise RuntimeError(
                "STEP257A-2 status invalid."
            )

        if (
            b1[
                "status"
            ]
            !=
            "STEP257B_FUNCTIONAL_SMOKE_PASS_ADJUDICATED"
        ):

            raise RuntimeError(
                "STEP257B-1 status invalid."
            )

        # -------------------------------------------------------------
        # Unified engine
        # -------------------------------------------------------------

        module = load_module(
            "vision_v31_face_v2_main",
            ENGINE_PATH
        )

        self.engine = (
            module
            .UnifiedRealInfantVisionV31()
        )

        self.cadence = (
            CadenceGuard()
        )

        self.last_posture_update_time = None


    def process(
        self,
        frame,
    ):

        start = (
            time.monotonic()
        )

        result = (
            self.engine.infer(
                frame,
                now=start,
                force_posture=True,
            )
        )

        posture = result[
            "posture"
        ]

        cadence_result = {
            "ready":
                False,

            "satisfied":
                None,

            "effective_hz":
                None,

            "mean_interval":
                None,

            "interval_count":
                0,
        }

        if posture.get(
            "updated",
            False
        ):

            cadence_result = (
                self.cadence.update(
                    start
                )
            )

        original_state = (
            posture.get(
                "state"
            )
        )

        guarded_state = (
            original_state
        )

        # -------------------------------------------------------------
        # Critical rule:
        #
        # Once enough timestamps are available to judge cadence,
        # if actual timing is outside frozen 4-Hz contract,
        # posture cannot be promoted to a valid live temporal
        # decision.
        # -------------------------------------------------------------

        if (
            cadence_result[
                "ready"
            ]
            and
            cadence_result[
                "satisfied"
            ]
            is False
        ):

            guarded_state = (
                "CADENCE_UNSATISFIED"
            )

        face = result[
            "face"
        ]

        face_risk = bool(
            face.get(
                "confirmed",
                False
            )
        )

        posture_risk = (
            guarded_state
            ==
            "PRONE"
        )

        if guarded_state == (
            "CADENCE_UNSATISFIED"
        ):

            if face_risk:

                unified_guarded = (
                    "FACE_COVERED"
                )

            else:

                unified_guarded = (
                    "CADENCE_UNSATISFIED"
                )

        elif (
            posture_risk
            and
            face_risk
        ):

            unified_guarded = (
                "MULTI_RISK"
            )

        elif posture_risk:

            unified_guarded = (
                "PRONE"
            )

        elif face_risk:

            unified_guarded = (
                "FACE_COVERED"
            )

        elif guarded_state == (
            "WARMUP"
        ):

            unified_guarded = (
                "WARMUP"
            )

        elif guarded_state == (
            "UNKNOWN"
        ):

            unified_guarded = (
                "UNKNOWN"
            )

        else:

            unified_guarded = (
                "NORMAL"
            )

        processing_ms = (
            time.monotonic()
            -
            start
        ) * 1000.0

        return {
            "vision":
                result,

            "posture_original_state":
                original_state,

            "posture_live_state":
                guarded_state,

            "cadence":
                cadence_result,

            "unified_live_state":
                unified_guarded,

            "processing_ms":
                processing_ms,

            # HARD OFF
            "alerts": {
                "PRONE":
                    False,

                "FACE_COVERED":
                    False,

                "MULTI_RISK":
                    False,
            },

            "telegram_allowed":
                False,
        }


def build_lock():

    runtime_sha = sha256(
        Path(
            __file__
        )
    )

    lock = {
        "step":
            "STEP257C",

        "status":
            "MAIN_RUNTIME_V31_FACE_V2_WITH_CADENCE_GUARD_READY",

        "scope":
            "REAL_INFANT_RESEARCH_LOG_ONLY",

        "posture": {
            "candidate":
                "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1",

            "frozen_sample_hz":
                TARGET_POSTURE_HZ,

            "frozen_sequence_length":
                SEQUENCE_LENGTH,

            "live_cadence_guard":
                True,

            "cadence_interval_min_sec":
                CADENCE_MIN_INTERVAL,

            "cadence_interval_max_sec":
                CADENCE_MAX_INTERVAL,

            "behavior_when_not_satisfied":
                "POSTURE_STATE_CADENCE_UNSATISFIED",
        },

        "face": {
            "candidate":
                "FACE_V2",

            "dynamic_head_roi":
                True,

            "runs_when_posture_cadence_unsatisfied":
                True,
        },

        "alerts": {
            "PRONE":
                False,

            "FACE_COVERED":
                False,

            "MULTI_RISK":
                False,

            "telegram_allowed":
                False,
        },

        "methodology": {
            "model_mutated":
                False,

            "threshold_mutated":
                False,

            "posture_temporal_contract_mutated":
                False,

            "training_performed":
                False,

            "fresh_test_used":
                False,

            "performance_workaround_claimed_as_4hz":
                False,
        },

        "dependencies": {
            "step257a2_lock_sha256":
                sha256(
                    A2_LOCK
                ),

            "step257b1_lock_sha256":
                sha256(
                    B1_LOCK
                ),
        },

        "runtime": {
            "path":
                str(
                    Path(
                        __file__
                    )
                ),

            "sha256":
                runtime_sha,
        },

        "next_action":
            "STEP257D_LIVE_CADENCE_VALIDATION",
    }

    LOCK_PATH.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return lock


def self_test():

    print("=" * 120)

    print(
        "STEP257C - MAIN RUNTIME INTEGRATION "
        "WITH CADENCE CONTROL"
    )

    print("=" * 120)

    runtime = LiveRuntime()

    lock = build_lock()

    print()
    print(
        "Posture candidate : "
        "POSTURE_DIRECT_TEMPORAL_BODY8_V3_1"
    )

    print(
        "Required cadence  : 4.0 Hz"
    )

    print(
        "Required period   : 0.250 s"
    )

    print(
        "Guard interval    : "
        f"{CADENCE_MIN_INTERVAL:.3f}"
        " - "
        f"{CADENCE_MAX_INTERVAL:.3f} s"
    )

    print(
        "Face V2           : ENABLED FOR LOGIC"
    )

    print(
        "Dynamic Head ROI  : TRUE"
    )

    print()

    print(
        "PRONE alert       : OFF"
    )

    print(
        "FACE alert        : OFF"
    )

    print(
        "MULTI alert       : OFF"
    )

    print(
        "Telegram          : OFF"
    )

    print()

    print(
        "Model mutated     : FALSE"
    )

    print(
        "Threshold mutated : FALSE"
    )

    print(
        "Fresh test used   : FALSE"
    )

    print()

    print("=" * 120)

    print(
        "STEP257C RESULT"
    )

    print("=" * 120)

    print(
        "STATUS:",
        lock[
            "status"
        ]
    )

    print(
        "LOCK:",
        LOCK_PATH
    )

    print(
        "LOCK SHA256:",
        sha256(
            LOCK_PATH
        )
    )

    print(
        "NEXT ACTION:",
        lock[
            "next_action"
        ]
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.self_test:

        parser.error(
            "Use --self-test in STEP257C."
        )

    self_test()


if __name__ == "__main__":

    main()
