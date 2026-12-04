#!/usr/bin/env python3
"""STEP260R-16: isolated REAL BABY event/snapshot shadow bridge.

No microphone/camera activation, Telegram, SMS, ACK, or speaker calls.
Only locally generated test files are written; frozen sources untouched.
"""

import hashlib
import math
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path('/home/pi4')
sys.path.insert(0, str(ROOT / 'yamnet_cry_pipeline_v2'))
from event_store import EventStore

EXPECTED_STORE_SHA = 'a0b6e1e3dd40be708ab7cf2165362277e35f6f8876a08b89b40f0e0e2de8588a'
CONF_THRESHOLD = 0.020


def preflight():
    path = ROOT / 'yamnet_cry_pipeline_v2/event_store.py'
    got = hashlib.sha256(path.read_bytes()).hexdigest()

    if got != EXPECTED_STORE_SHA:
        raise RuntimeError('EVENT_STORE_SOURCE_MISMATCH')

    for module_path in [
        ROOT / 'step260r15_candidate/step260r15_vision_adapter.py',
        ROOT / 'step260r14_candidate/step260r14_unknown_policy.py',
        ROOT / 'real_baby_unified_v31/runtime/pi_live_runtime_v31_face_v2.py',
    ]:
        if not module_path.is_file():
            raise RuntimeError(
                'REAL_BABY_SOURCE_MISSING: ' + str(module_path)
            )

    print('EVENT_STORE_SHA: PASS')
    print('REAL_BABY_SOURCES: PRESENT')


class EvidenceBridge:
    """Records only first evidence of confirmed risks, never sends alerts."""

    def __init__(self, directory, *, cooldown_seconds=45.0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)

        self.snapshots = self.directory / 'snapshots'
        self.snapshots.mkdir()

        self.store = EventStore(
            self.directory / 'events.sqlite3'
        )

        self.cooldown_seconds = float(cooldown_seconds)
        self.active = set()
        self.last_recorded = {}
        self.snapshot_number = 0

    @staticmethod
    def _eligible(result):
        vision = result.get('vision') or {}
        policy = vision.get('unknown_policy') or {}
        adapter = vision.get('step260r15') or {}
        gate = vision.get('gate') or {}
        conf = gate.get('gated_conf')

        return (
            policy.get('baby_confirmed') is True
            and policy.get('current_frame_valid') is True
            and adapter.get('current_frame_eligible') is True
            and gate.get('state') == 'CONFIRMED_BABY'
            and gate.get('data_ok') is True
            and isinstance(conf, (float, int))
            and not isinstance(conf, bool)
            and math.isfinite(conf)
            and conf >= CONF_THRESHOLD
        )

    @staticmethod
    def _risks(result):
        if not EvidenceBridge._eligible(result):
            return set()

        vision = result['vision']
        live = result.get('unified_live_state')
        face = vision.get('face') or {}
        posture = vision.get('posture') or {}
        cadence = result.get('cadence') or {}

        risks = set()

        if (
            live in ('FACE_COVERED', 'MULTI_RISK')
            and face.get('confirmed') is True
            and face.get('baby_present') is True
        ):
            risks.add('FACE_COVERED')

        if (
            live in ('PRONE', 'MULTI_RISK')
            and result.get('posture_live_state') == 'PRONE'
            and posture.get('state') == 'PRONE'
            and cadence.get('ready') is True
            and cadence.get('satisfied') is True
        ):
            risks.add('PRONE')

        return risks

    def process(self, result, frame, *, now):
        now = float(now)

        if not math.isfinite(now):
            raise ValueError('Nonfinite event time')

        risks = self._risks(result)
        newly_active = sorted(risks - self.active)
        recorded = []

        for kind in newly_active:
            if (
                now - self.last_recorded.get(kind, -math.inf)
                < self.cooldown_seconds
            ):
                continue

            self.snapshot_number += 1

            path = self.snapshots / (
                f'{kind}_{self.snapshot_number:06d}.jpg'
            )

            import cv2

            if not cv2.imwrite(str(path), frame):
                raise RuntimeError('SNAPSHOT_WRITE_FAILED')

            vision = result['vision']

            probability = (
                (vision.get('face') or {}).get('p_covered')
                if kind == 'FACE_COVERED'
                else (vision.get('posture') or {}).get('p_prone')
            )

            if probability is not None:
                probability = float(probability)

                if not math.isfinite(probability):
                    probability = None

            event_id = self.store.add_detection_event(
                event_type=kind,
                source='REAL_BABY_V31_STEP260R16_SHADOW',
                probability=probability,
                threshold=None,
                temporal_rule=(
                    'STRICT_GATE_AND_CADENCE'
                    if kind == 'PRONE'
                    else 'STRICT_GATE_AND_FACE_V2'
                ),
                confirmed=True,
                metadata={
                    'snapshot': str(path),
                    'gate_confidence': float(
                        vision['gate']['gated_conf']
                    ),
                    'unified_live_state': result.get(
                        'unified_live_state'
                    ),
                    'shadow_only': True,
                    'telegram_sent': False,
                    'sms_sent': False,
                },
            )

            self.last_recorded[kind] = now

            recorded.append({
                'event_id': event_id,
                'type': kind,
                'snapshot': str(path),
            })

        self.active = risks

        return {
            'eligible': self._eligible(result),
            'risks': sorted(risks),
            'recorded': recorded,
        }

    def close(self):
        self.store.close()


def make_sample(
    live,
    *,
    gate_conf=.25,
    confirmed=True,
    face=True,
    posture=True,
    cadence=True
):
    return {
        'unified_live_state': live,
        'posture_live_state': (
            'PRONE' if posture else 'UNKNOWN'
        ),
        'cadence': {
            'ready': cadence,
            'satisfied': cadence,
        },
        'vision': {
            'gate': {
                'state': 'CONFIRMED_BABY',
                'data_ok': True,
                'gated_conf': gate_conf,
            },
            'unknown_policy': {
                'baby_confirmed': confirmed,
                'current_frame_valid': True,
            },
            'step260r15': {
                'current_frame_eligible': confirmed,
            },
            'face': {
                'confirmed': face,
                'baby_present': face,
                'p_covered': .81,
            },
            'posture': {
                'state': (
                    'PRONE' if posture else 'UNKNOWN'
                ),
                'p_prone': .91,
            },
        },
    }


def selftest():
    import numpy as np

    image = np.zeros(
        (64, 64, 3),
        dtype=np.uint8
    )

    with tempfile.TemporaryDirectory(
        prefix='step260r16_'
    ) as parent:

        bridge = EvidenceBridge(
            Path(parent) / 'evidence'
        )

        checks = [
            (
                'ADULT_UNKNOWN', 0,
                make_sample('UNKNOWN', confirmed=False), 0
            ),
            (
                'FACE_START', 1,
                make_sample('FACE_COVERED', posture=False), 1
            ),
            (
                'FACE_REPEAT', 2,
                make_sample('FACE_COVERED', posture=False), 0
            ),
            (
                'FACE_LOST', 3,
                make_sample('UNKNOWN', confirmed=False), 0
            ),
            (
                'FACE_COOLDOWN', 10,
                make_sample('FACE_COVERED', posture=False), 0
            ),
            (
                'FACE_CLEAR', 20,
                make_sample('UNKNOWN', confirmed=False), 0
            ),
            (
                'FACE_AFTER_COOLDOWN', 50,
                make_sample('FACE_COVERED', posture=False), 1
            ),
            (
                'PRONE_CADENCE_BLOCKED', 60,
                make_sample(
                    'PRONE',
                    face=False,
                    cadence=False
                ), 0
            ),
            (
                'PRONE_CADENCE_VALID', 100,
                make_sample('PRONE', face=False), 1
            ),
            (
                'PRONE_REPEAT', 101,
                make_sample('PRONE', face=False), 0
            ),
            (
                'RISK_CLEAR', 102,
                make_sample('UNKNOWN', confirmed=False), 0
            ),
            (
                'MULTI_RISK', 200,
                make_sample('MULTI_RISK'), 2
            ),
            (
                'STALE_GATE_REJECTED', 201,
                make_sample(
                    'MULTI_RISK',
                    gate_conf=0
                ), 0
            ),
        ]

        count = 0

        print('=' * 75)
        print(
            'STEP260R-16 - SQLITE + SNAPSHOT SHADOW SELFTEST'
        )
        print('=' * 75)

        try:
            for label, now, result, expected in checks:

                output = bridge.process(
                    result,
                    image,
                    now=now
                )

                n = len(output['recorded'])

                assert n == expected, (
                    f'{label}: expected {expected}, got {n}'
                )

                for event in output['recorded']:
                    assert Path(
                        event['snapshot']
                    ).is_file(), label

                count += n

                print(
                    label,
                    '| NEW_EVENTS=', n,
                    '| PASS'
                )

            assert count == 5, (
                f'Expected 5 test events, got {count}'
            )

            sql = bridge.store.connection

            stored = sql.execute(
                'SELECT COUNT(*) FROM detection_events'
            ).fetchone()[0]

            alerts = sql.execute(
                'SELECT COUNT(*) FROM alert_history'
            ).fetchone()[0]

            assert stored == count and alerts == 0

            print('SQLITE_EVENTS:', stored)
            print('ALERT_HISTORY:', alerts)
            print(
                'SNAPSHOT_FILES:',
                len(list(bridge.snapshots.glob('*.jpg')))
            )
            print(
                'RESULT:',
                len(checks), '/', len(checks),
                'PASS'
            )

        finally:
            bridge.close()


if __name__ == '__main__':

    if len(sys.argv) != 1:
        raise SystemExit(
            'STEP260R-16 shadow selftest takes no arguments'
        )

    preflight()
    selftest()

    print(
        'CAMERA: OFF | MICROPHONE: OFF | '
        'TELEGRAM: OFF | SMS: OFF | SPEAKER: OFF'
    )
    print(
        'FROZEN SOURCES: NOT MODIFIED | '
        'LIVE INTEGRATION: NOT YET'
    )
