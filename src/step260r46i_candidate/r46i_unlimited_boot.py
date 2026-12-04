#!/usr/bin/env python3
"""R46I Real Baby: unlimited event-routing adapter.

Only changes the per-session event cap for the Real Baby runtime.
Frozen R23/R27/R46F sources and the Doll branch remain unchanged.
"""

import math
import runpy
import sys
from pathlib import Path

ROOT = Path("/home/pi4")
R46I = ROOT / "step260r46i_candidate"
R46F = ROOT / "step260r46f_candidate"

sys.path.insert(0, str(R46F))


def main():
    import step260r46f_full_live as continuous

    original_factory = continuous.create_router

    def create_unlimited_router(
        store, folder, session, max_events, alerts
    ):
        router = original_factory(
            store, folder, session, max_events, alerts
        )

        if alerts != "real":
            raise RuntimeError(
                "UNLIMITED_EVENTS_REQUIRES_REAL_MODE"
            )

        previous_limit = getattr(router, "max_events", None)

        if not isinstance(previous_limit, int):
            raise RuntimeError(
                "UNEXPECTED_EVENT_ROUTER_CONFIGURATION"
            )

        # Disable the count-based session cap.
        # Existing ACK, cooldown and duplicate checks remain.
        router.max_events = math.inf

        print(
            "R46I | EVENT_CAP=UNLIMITED "
            f"| ORIGINAL_CAP={previous_limit}",
            flush=True,
        )

        return router

    continuous.create_router = create_unlimited_router

    try:
        runpy.run_path(
            str(R46I / "r46l_real_live_candidate.py"),
            run_name="__main__",
        )
    finally:
        continuous.create_router = original_factory


if __name__ == "__main__":
    main()
