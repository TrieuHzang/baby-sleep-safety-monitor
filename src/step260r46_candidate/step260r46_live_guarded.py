#!/usr/bin/env python3
"""STEP260R-46: isolated REAL-BABY live dry-run launcher overlay.

Uses R37 cry confirmation and post-capture dry-run escalation.
Does not modify R28, R37, R43, R44 or frozen sources.
Real Telegram, SMS and speaker remain hard disabled.
"""

import argparse
import ast
import hashlib
from pathlib import Path
import sys
import time

ROOT = Path('/home/pi4')

SOURCES = {
    'R28': (
        ROOT / 'step260r28_candidate/step260r28_final_real_live.py',
        'bc16a2f4ecba1f551048b4b8ad45b016b70150f46853b84276892ab9ca33e101',
    ),
    'R37': (
        ROOT / 'step260r37_candidate/step260r37_cry_nohold_candidate.py',
        'eef1f933bda0bd23ef4ed612eddcee745a6c9b912af3c8b84958cd5fbe1d8495',
    ),
    'R43': (
        ROOT / 'step260r43_candidate/step260r43_ack_guard.py',
        '19ede166f58518a1c07c43c9198aff2947d37d3b085eabc547dfbb984e554a27',
    ),
    'R44': (
        ROOT / 'step260r44_candidate/step260r44_lifecycle_candidate.py',
        '5cc3b81945c313ee3e713b840c67518dc3ba91ea4eb9c699c743d3c3da0afd46',
    ),
}

for path, _ in SOURCES.values():
    sys.path.insert(0, str(path.parent))


def preflight():
    for label, (path, expected) in SOURCES.items():
        if not path.is_file():
            raise RuntimeError('MISSING: ' + str(path))

        source = path.read_bytes()
        ast.parse(source, filename=str(path))

        if hashlib.sha256(source).hexdigest() != expected:
            raise RuntimeError('SOURCE_CHANGED: ' + label)

        print('HASH PASS:', label, path.name)

    print(
        'R37: FAST=.70 2/3 | NORMAL=.65 2/3 '
        '| CLEAR=.55 | HOLD=OFF'
    )
    print(
        'R43: ACK GUARD AVAILABLE | REAL SMS NOT ENABLED'
    )
    print(
        'R44: POST-CAPTURE POLICY AVAILABLE'
    )
    print(
        'EXTERNAL SENDS: HARD OFF | FROZEN WRITES: NONE'
    )


def install_overlay():
    from step260r37_cry_nohold_candidate import CryPolicyR37
    from step260r25_live_shadow_wiring import WiredDryRunRouter
    import step260r28_final_real_live as launcher

    class PostCaptureDryRunRouter(WiredDryRunRouter):
        """Continue dry-run timers after capture stops."""

        def close(self):
            now = time.monotonic()

            # Simulate 55 seconds of post-capture policy ticks.
            # No physical network, serial or speaker operations.
            for offset in range(56):
                self.tick(now=now + offset)

            rows = self.db.execute('''
                SELECT risk, acked, cancelled, sms2_at
                FROM step260r22_routes
            ''').fetchall()

            unresolved = [
                row[0]
                for row in rows
                if not row[1]
                and not row[2]
                and row[3] is None
            ]

            print(
                'GRACE    | simulated=55s unresolved='
                + ','.join(unresolved or ['NONE']),
                flush=True,
            )

    original_pipeline = launcher.UnifiedParity
    original_router = launcher.create_router

    def create_pipeline(*args, **kwargs):
        pipeline = original_pipeline(*args, **kwargs)

        pipeline.audio = CryPolicyR37(
            pipeline.evidence.store,
            player=pipeline.speaker,
        )

        return pipeline

    def create_router(
        store,
        run_dir,
        *,
        alerts_mode,
        session,
        max_events,
    ):
        if alerts_mode != 'dry-run':
            raise RuntimeError('R46_REAL_TRANSPORT_HARD_OFF')

        return PostCaptureDryRunRouter(
            store,
            session=session,
            max_events=max_events,
        )

    launcher.UnifiedParity = create_pipeline
    launcher.create_router = create_router

    return launcher, original_pipeline, original_router


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('preflight', 'live-dry-run'),
    )
    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--alsa-device', default='plughw:3,0')
    parser.add_argument('--max-events', type=int, default=3)

    args = parser.parse_args()

    if not 20 <= args.seconds <= 300:
        parser.error('seconds must be in 20..300')

    if not 1 <= args.max_events <= 10:
        parser.error('max-events must be in 1..10')

    if not args.alsa_device.startswith('plughw:'):
        parser.error('explicit plughw: device required')

    preflight()

    if args.mode == 'preflight':
        print(
            'STEP260R-46 PREFLIGHT PASS | CAMERA OFF | MIC OFF'
        )
        return

    launcher, original_pipeline, original_router = install_overlay()

    try:
        print(
            'STEP260R-46 | REAL BABY | R37+POST_CAPTURE_DRYRUN'
        )

        sys.argv = [
            str(SOURCES['R28'][0]),
            'live',
            '--seconds', str(args.seconds),
            '--alsa-device', args.alsa_device,
            '--max-events', str(args.max_events),
            '--alerts', 'dry-run',
            '--speaker', 'dry-run',
        ]

        launcher.main()

    finally:
        launcher.UnifiedParity = original_pipeline
        launcher.create_router = original_router


if __name__ == '__main__':
    main()
