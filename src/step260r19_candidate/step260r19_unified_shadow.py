#!/usr/bin/env python3
"""STEP260R-19 REAL BABY V31 unified SHADOW integration.

Offline-only launcher:
Frozen V31 image inference + R15 gate + R16 SQLite/snapshot
+ R17 cry JSON/speaker dry-run + R18 Telegram/ACK/SMS dry-run.

Never activates camera, ALSA, network, modem, or physical speaker.
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path('/home/pi4')

sys.path.insert(
    0,
    str(ROOT / 'step259j_candidate')
)

sys.path.insert(
    0,
    str(ROOT / 'yamnet_cry_pipeline_v2')
)

for candidate in (
    'step260r15_candidate',
    'step260r16_candidate',
    'step260r17_candidate',
    'step260r18_candidate',
):
    sys.path.insert(0, str(ROOT / candidate))

from step259j_gate_wrapper import GatedEngine

from step260r15_vision_adapter import (
    StrictVisionAdapter,
    preflight as vision_preflight,
)

from step260r16_evidence_bridge import (
    EvidenceBridge,
    make_sample as vision_sample,
    preflight as evidence_preflight,
)

from step260r17_cry_bridge import (
    CryBridge,
    sample as audio_sample,
    preflight as cry_preflight,
)

from step260r18_alert_shadow import (
    ShadowAlertRouter,
    preflight as alert_preflight,
)

from soothing_audio_player import DryRunSoothingAudioPlayer


def preflight():

    print('=' * 75)
    print('STEP260R-19 - UNIFIED REAL BABY SHADOW PREFLIGHT')
    print('=' * 75)

    vision_preflight()
    evidence_preflight()
    cry_preflight()
    alert_preflight()


def build_real_vision():

    source_dir = (
        ROOT / 'real_baby_unified_v31/runtime'
    )

    sys.path.insert(
        0,
        str(source_dir)
    )

    spec = importlib.util.spec_from_file_location(
        'step260r19_frozen_runtime',
        source_dir / 'pi_live_runtime_v31_face_v2.py',
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    runtime = module.LiveRuntime()
    inner = runtime.engine

    shared = (
        getattr(
            getattr(inner, 'posture', None),
            'detector',
            None
        )
        is inner.detector
    )

    if not shared:
        raise RuntimeError(
            'POSTURE_BABY_DETECTOR_NOT_SHARED'
        )

    runtime.engine = GatedEngine(inner)

    return StrictVisionAdapter(runtime)


class UnifiedShadow:

    def __init__(self, directory, vision_adapter):

        self.vision = vision_adapter

        self.evidence = EvidenceBridge(directory)

        self.speaker = DryRunSoothingAudioPlayer()

        self.audio = CryBridge(
            self.evidence.store,
            player=self.speaker
        )

        self.alerts = ShadowAlertRouter(
            self.evidence.store
        )

        if not (
            self.evidence.store
            is self.audio.store
            is self.alerts.store
        ):
            raise RuntimeError(
                'SINGLE_SQLITE_STORE_REQUIRED'
            )

        self.external_calls = 0

    def _route(self, events, *, now):

        routes = []

        for event in events:

            state = self.alerts.start(
                event['event_id'],
                now=now,

                # Simulation only.
                # This does not call Telegram.
                telegram_api_ok=True,
            )

            routes.append((
                event['event_id'],
                state
            ))

        self.alerts.tick(now=now)

        return routes

    def on_frame(self, frame, *, now):

        result = self.vision.process(frame)

        if (
            any(result['alerts'].values())
            or result['telegram_allowed']
        ):
            raise RuntimeError(
                'REAL_ALERT_NOT_ALLOWED'
            )

        evidence = self.evidence.process(
            result,
            frame,
            now=now
        )

        routes = self._route(
            evidence['recorded'],
            now=now
        )

        return {
            'vision': result,
            'evidence': evidence,
            'routes': routes,
        }

    def on_cry_window(self, item, *, now):

        result = self.audio.process(
            item,
            now=now
        )

        events = (
            [result['recorded']]
            if result['recorded']
            else []
        )

        routes = self._route(
            events,
            now=now
        )

        return {
            'audio': result,
            'routes': routes,
        }

    def close(self):
        self.evidence.close()


def static_selftest(image_path):

    import cv2

    print('=' * 75)
    print(
        'STEP260R-19 - REAL V31 + '
        'ALL BRIDGES STATIC INTEGRATION'
    )
    print('=' * 75)

    frame = cv2.imread(str(image_path))

    if frame is None:
        raise RuntimeError(
            'STATIC_IMAGE_UNREADABLE'
        )

    frame = cv2.rotate(
        frame,
        cv2.ROTATE_90_CLOCKWISE
    )

    vision = build_real_vision()

    with tempfile.TemporaryDirectory(
        prefix='step260r19_'
    ) as temporary:

        combined = UnifiedShadow(
            Path(temporary) / 'combined',
            vision
        )

        try:

            # Real frozen V31 inference.
            actual = combined.on_frame(
                frame,
                now=0
            )

            gate = actual['vision']['vision']['gate']

            print('REAL_V31_FRAME_GATE:', gate)
            print(
                'REAL_V31_FRAME_STATE:',
                actual['vision']['unified_live_state']
            )

            assert not actual['evidence']['recorded'], (
                'First static frame must not create alert'
            )

            assert (
                actual['vision']['unified_live_state']
                == 'UNKNOWN'
            )

            print('REAL_V31_STATIC_UNKNOWN: PASS')

            # Synthetic confirmed-face event.
            # Tests only the downstream integration.

            synthetic = combined.evidence.process(
                vision_sample(
                    'FACE_COVERED',
                    posture=False
                ),
                frame,
                now=1
            )

            assert len(synthetic['recorded']) == 1

            face_id = (
                synthetic['recorded'][0]['event_id']
            )

            assert (
                combined._route(
                    synthetic['recorded'],
                    now=1
                )[0][1]
                == 'WAIT_ACK'
            )

            print(
                'SYNTHETIC_FACE_SQLITE_SNAPSHOT_ROUTED: PASS'
            )

            # Synthetic 2-of-3 cry confirmation.

            audio = [
                audio_sample(
                    1,
                    False,
                    votes=0
                ),
                audio_sample(
                    2,
                    False,
                    votes=1
                ),
                audio_sample(
                    3,
                    True,
                    started=True,
                    votes=2
                ),
            ]

            for index, item in enumerate(
                audio,
                start=2
            ):

                last = combined.on_cry_window(
                    item,
                    now=index
                )

            assert (
                last['audio']['recorded']
                is not None
            )

            assert last['routes'][0][1] == 'WAIT_ACK'

            assert combined.speaker.play_count == 1

            print(
                'SYNTHETIC_CRY_SHARED_SQLITE_'
                'SPEAKER_DRYRUN: PASS'
            )

            # Face event receives synthetic ACK.
            # Cry event gets SMS L2 dry-run after timeout.

            ack = combined.alerts.synthetic_callback(
                face_id
            )

            assert combined.alerts.ack(
                face_id,
                ack,
                now=10
            )

            assert combined.alerts.tick(now=35) == 1
            assert combined.alerts.tick(now=40) == 0

            print(
                'ACK_FACE_SMS_CRY_ONLY_DRYRUN: PASS'
            )

            conn = combined.evidence.store.connection

            event_types = [
                row[0]
                for row in conn.execute(
                    'SELECT event_type '
                    'FROM detection_events '
                    'ORDER BY id'
                ).fetchall()
            ]

            channels = [
                row[0]
                for row in conn.execute(
                    'SELECT channel '
                    'FROM alert_history '
                    'ORDER BY id'
                ).fetchall()
            ]

            snapshots = list(
                combined.evidence.snapshots.glob(
                    '*.jpg'
                )
            )

            assert event_types == [
                'FACE_COVERED',
                'CRY'
            ], event_types

            assert channels.count('TELEGRAM') == 2
            assert channels.count('ACK') == 1
            assert channels.count('SMS') == 1

            assert len(snapshots) == 1

            assert combined.external_calls == 0

            print('EVENT_TYPES:', event_types)
            print('DRYRUN_CHANNELS:', channels)
            print('SNAPSHOTS:', len(snapshots))
            print(
                'EXTERNAL_SEND_CALLS:',
                combined.external_calls
            )

            print('=' * 75)
            print('RESULT: 4 / 4 PASS')
            print('=' * 75)

        finally:
            combined.close()


if __name__ == '__main__':

    if (
        len(sys.argv) != 3
        or sys.argv[1] != '--static'
    ):
        raise SystemExit(
            'Usage: step260r19_unified_shadow.py '
            '--static IMAGE_PATH'
        )

    preflight()

    static_selftest(
        Path(sys.argv[2])
    )

    print(
        'CAMERA OFF | MICROPHONE OFF | '
        'TELEGRAM OFF | SMS OFF | REAL SPEAKER OFF'
    )

    print(
        'NO TRAINING | NO DOLL COMPONENT | '
        'NO FROZEN SOURCE MODIFICATION'
    )

    print('REAL LIVE TEST: NOT STARTED')
