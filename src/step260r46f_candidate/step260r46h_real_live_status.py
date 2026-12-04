#!/usr/bin/env python3
"""R46H: Real Baby live status at 1 Hz, preserving R46G behavior."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import step260r46g_head_roi_guard as r46g


EXPECTED_DIR = Path("/home/pi4/step260r46f_candidate")


class StatusHeartbeat:
    def __init__(self):
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._frame_at = None
        self._origin = time.monotonic()
        self._thread = threading.Thread(
            target=self._run,
            name="R46H-STATUS-1HZ",
            daemon=True,
        )

    def start(self):
        self._thread.start()
        print(
            "R46H_STATUS_1HZ: ACTIVE | observation only",
            flush=True,
        )

    def observe(self, result):
        vision = result.get("vision") or {}
        gate = vision.get("gate") or {}
        policy = vision.get("unknown_policy") or {}

        snapshot = {
            "gate": str(gate.get("state") or "UNKNOWN"),
            "confidence": gate.get("gated_conf"),
            "eligible": policy.get("baby_confirmed") is True,
            "unified": str(
                result.get("unified_live_state") or "UNKNOWN"
            ),
        }

        with self._lock:
            self._latest = snapshot
            self._frame_at = time.monotonic()

    @staticmethod
    def _confidence(value):
        try:
            x = float(value)
            return f"{x:.3f}" if math.isfinite(x) else "-"
        except (ValueError, TypeError):
            return "-"

    def _line(self):
        with self._lock:
            snapshot = (
                dict(self._latest)
                if self._latest else None
            )
            frame_at = self._frame_at

        seconds = int(time.monotonic() - self._origin)
        clock = f"{seconds // 60:02d}:{seconds % 60:02d}"

        if snapshot is None:
            return (
                f"[{clock}] BABY=WAITING_FRAME | "
                "POSTURE=UNKNOWN | FACE=UNKNOWN | "
                "CRY=UNKNOWN | ALERT=NOT_EVALUATED"
            )

        age = time.monotonic() - frame_at
        confidence = self._confidence(snapshot["confidence"])
        gate = snapshot["gate"]

        if age > 5.0:
            return (
                f"[{clock}] BABY=UNKNOWN | "
                "POSTURE=UNKNOWN | FACE=UNKNOWN | "
                "CRY=UNKNOWN | ALERT=NOT_EVALUATED | "
                f"FRAME_STALE={age:.1f}s | LAST_GATE={gate}"
            )

        if not snapshot["eligible"]:
            baby = (
                gate
                if gate != "CONFIRMED_BABY"
                else "UNCONFIRMED"
            )

            raw_gate = (
                " | RAW_GATE=CONFIRMED_BABY"
                if gate == "CONFIRMED_BABY"
                else ""
            )

            return (
                f"[{clock}] BABY={baby} | "
                "POSTURE=UNKNOWN | FACE=UNKNOWN | "
                "CRY=UNKNOWN | ALERT=GATED | "
                f"CONF={confidence} | FRAME_AGE={age:.1f}s"
                f"{raw_gate}"
            )

        return (
            f"[{clock}] BABY=CONFIRMED_BABY | "
            f"UNIFIED={snapshot['unified']} | "
            "POSTURE=MONITORING | FACE=MONITORING | "
            "CRY=MONITORING | ALERT=ROUTER_ACTIVE | "
            f"CONF={confidence} | FRAME_AGE={age:.1f}s"
        )

    def _run(self):
        next_tick = time.monotonic() + 1.0

        while True:
            if self._stop.wait(
                max(0.0, next_tick - time.monotonic())
            ):
                return

            try:
                print(
                    "R46H | " + self._line(),
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"R46H_LOG_WARNING: {type(exc).__name__}",
                    flush=True,
                )

            next_tick += 1.0

            if next_tick < time.monotonic():
                next_tick = time.monotonic() + 1.0

    def stop(self):
        self._stop.set()

        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def main():
    if Path(__file__).resolve().parent != EXPECTED_DIR:
        raise RuntimeError(
            "R46H must be installed in " + str(EXPECTED_DIR)
        )

    heartbeat = StatusHeartbeat()
    original_guard = r46g._guard_real_vision

    def guard_and_observe(vision):
        guarded = original_guard(vision)
        previous_process = guarded.process

        def process_observed(frame):
            outcome = previous_process(frame)

            try:
                heartbeat.observe(outcome)
            except Exception as exc:
                print(
                    "R46H_OBSERVATION_WARNING: "
                    f"{type(exc).__name__}",
                    flush=True,
                )

            return outcome

        guarded.process = process_observed
        return guarded

    r46g._guard_real_vision = guard_and_observe
    heartbeat.start()

    try:
        r46g.main()
    finally:
        heartbeat.stop()
        r46g._guard_real_vision = original_guard


if __name__ == "__main__":
    main()
