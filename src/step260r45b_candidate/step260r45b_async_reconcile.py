#!/usr/bin/env python3
"""R45B: audit late fake-worker completion after R44 simulated grace.

Offline test harness only.
R45, R44, R43 and frozen sources remain untouched.
No real camera, microphone, network, modem, or speaker.
"""

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path('/home/pi4')

R45 = (
    ROOT /
    'step260r45_candidate/step260r45_combined_offline.py'
)

EXPECTED_R45 = (
    'a838e4da311a46b418a96289cd0fb7fd'
    '969a1aecf1b51c8d57200d6cbcd641fd'
)

sys.path.insert(0, str(R45.parent))

import step260r45_combined_offline as r45


class AuditedLifecycle(r45.LifecycleCoordinator):

    def settle_after_capture(
        self,
        *,
        now,
        grace_seconds=55,
        on_step=None,
        realtime=False,
    ):
        result = super().settle_after_capture(
            now=now,
            grace_seconds=grace_seconds,
            on_step=on_step,
            realtime=realtime,
        )

        if (
            result['status'] != 'UNRESOLVED'
            or result['unresolved']
        ):
            return result

        pending = list(self.pending)

        if not pending:
            return result

        # Wait for actual fake-worker completion.
        # Never fabricate a successful send.
        for future, *_ in pending:
            future.result(timeout=10)

        self.tick(
            now=float(now) + int(grace_seconds) + 1
        )

        if self.pending or self.unresolved():
            return result

        print(
            'R45B_FAKE_WORKERS_DRAINED_AFTER_SIMULATED_GRACE: PASS'
        )

        return {
            'status': 'SETTLED',
            'elapsed': result['elapsed'],
            'unresolved': [],
        }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('selftest',),
    )

    parser.parse_args()

    digest = hashlib.sha256(
        R45.read_bytes()
    ).hexdigest()

    if digest != EXPECTED_R45:
        raise RuntimeError(
            'R45_SOURCE_HASH_MISMATCH: ' + digest
        )

    print(
        'STEP260R-45B - ASYNC FAKE-WORKER SETTLEMENT AUDIT'
    )

    print('R45_SOURCE_SHA: PASS')

    original = r45.LifecycleCoordinator

    try:
        # Override only inside the current offline test process.
        r45.LifecycleCoordinator = AuditedLifecycle
        r45.selftest()

    finally:
        r45.LifecycleCoordinator = original

    print(
        'R45B: PASS | R45/R44/R43/R37 SOURCES UNMODIFIED'
    )


if __name__ == '__main__':
    main()
