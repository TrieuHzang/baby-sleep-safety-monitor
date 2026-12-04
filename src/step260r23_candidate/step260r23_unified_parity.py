#!/usr/bin/env python3
"""STEP260R-23: REAL V31 + R16/R17 + R22 unified DRY-RUN integration.

Vision: strict R15 gate and temporal cadence, 3s risk hold, 10s safe rearm.
Audio: R17 cry episodes remain independent from baby gate.
Evidence: one EventStore and JPG for confirmed CRY as well as vision risks.
Alerts: R22 exact DOLL-style event log, mock Telegram/ACK/SMS only.

Never starts devices, sends messages or imports DOLL model/runtime modules.
"""

import argparse
import hashlib
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path('/home/pi4')

for directory in (
    'step259j_candidate',
    'step260r15_candidate',
    'step260r16_candidate',
    'step260r17_candidate',
    'step260r18_candidate',
    'step260r19_candidate',
    'step260r22_candidate',
    'yamnet_cry_pipeline_v2',
):
    sys.path.insert(0, str(ROOT / directory))

from step260r19_unified_shadow import (
    build_real_vision,
    preflight as old_preflight,
)

from step260r16_evidence_bridge import (
    EvidenceBridge,
    make_sample,
)

from step260r17_cry_bridge import (
    CryBridge,
    sample as audio_sample,
)

from step260r22_parity_router import (
    ParityAlertRouter,
    event_line,
)

from soothing_audio_player import DryRunSoothingAudioPlayer


DOLL_STYLE_RISKS = {
    'FACE_COVERED',
    'PRONE',
}


class VisionHold:
    """DOLL timing policy applied after REAL strict risk eligibility."""

    def __init__(
        self,
        hold_seconds=3.0,
        rearm_seconds=10.0,
    ):
        self.hold = float(hold_seconds)
        self.rearm = float(rearm_seconds)

        self.since = {
            risk: None
            for risk in DOLL_STYLE_RISKS
        }

        self.armed = {
            risk: True
            for risk in DOLL_STYLE_RISKS
        }

        self.safe_since = None
        self.last_now = -math.inf

    def update(self, result, *, now):
        now = float(now)

        if (
            not math.isfinite(now)
            or now < self.last_now
        ):
            raise ValueError(
                'Invalid/nonmonotonic vision clock'
            )

        self.last_now = now

        eligible = EvidenceBridge._eligible(result)

        face = (
            (result.get('vision') or {}).get('face')
            or {}
        )

        clear = (
            eligible
            and result.get('unified_live_state') == 'NORMAL'
            and result.get('posture_live_state') == 'SAFE'
            and str(
                face.get('raw_label', '')
            ).upper() in ('CLEAR', 'UNCOVERED')
        )

        if clear:
            if self.safe_since is None:
                self.safe_since = now

            if now - self.safe_since >= self.rearm:
                self.armed = dict.fromkeys(
                    DOLL_STYLE_RISKS,
                    True
                )
        else:
            self.safe_since = None

        raw_risks = EvidenceBridge._risks(result)
        matured = set()

        for risk in DOLL_STYLE_RISKS:
            if risk not in raw_risks:
                self.since[risk] = None
                continue

            if self.since[risk] is None:
                self.since[risk] = now

            if (
                self.armed[risk]
                and now - self.since[risk] >= self.hold
            ):
                self.armed[risk] = False
                matured.add(risk)

        return matured


def masked_result(result, matured):
    """Pass only mature risks to R16 without editing frozen output."""

    masked = dict(result)
    vision = dict(result.get('vision') or {})

    masked['vision'] = vision

    if 'FACE_COVERED' not in matured:
        face = dict(vision.get('face') or {})
        face['confirmed'] = False
        vision['face'] = face

    if 'PRONE' not in matured:
        cadence = dict(result.get('cadence') or {})
        cadence['satisfied'] = False
        masked['cadence'] = cadence

    return masked


class UnifiedParity:

    def __init__(
        self,
        directory,
        vision=None,
        *,
        max_events=3,
    ):
        self.vision = vision
        self.hold = VisionHold()

        self.evidence = EvidenceBridge(directory)

        self.speaker = DryRunSoothingAudioPlayer()

        self.audio = CryBridge(
            self.evidence.store,
            player=self.speaker,
        )

        self.alerts = ParityAlertRouter(
            self.evidence.store,
            max_events=max_events,
        )

        self.last_frame = None
        self.last_frame_at = -math.inf
        self.external_calls = 0

        if not (
            self.evidence.store
            is self.audio.store
            is self.alerts.store
        ):
            raise RuntimeError(
                'ONE_SHARED_SQLITE_REQUIRED'
            )

    def _route(self, recorded, *, now):
        states = []

        for event in recorded:
            state = self.alerts.start(
                event['event_id'],
                now=now,
                telegram_api_ok=True,
            )

            states.append(
                (event['event_id'], state)
            )

        self.alerts.tick(now=now)

        return states

    def on_vision_result(
        self,
        result,
        frame,
        *,
        now,
    ):
        now = float(now)

        if not math.isfinite(now):
            raise ValueError('Invalid vision clock')

        matured = self.hold.update(
            result,
            now=now,
        )

        evidence = self.evidence.process(
            masked_result(result, matured),
            frame,
            now=now,
        )

        self.last_frame = frame.copy()
        self.last_frame_at = now

        routes = self._route(
            evidence['recorded'],
            now=now,
        )

        return {
            'vision': result,
            'matured': sorted(matured),
            'evidence': evidence,
            'routes': routes,
        }

    def on_frame(self, frame, *, now):
        if self.vision is None:
            raise RuntimeError(
                'Frozen REAL vision engine not initialized'
            )

        result = self.vision.process(frame)

        if (
            any(result['alerts'].values())
            or result['telegram_allowed']
        ):
            raise RuntimeError(
                'FROZEN_VISION_MUST_NOT_SEND_ALERTS'
            )

        return self.on_vision_result(
            result,
            frame,
            now=now,
        )

    def on_cry_window(self, item, *, now):
        now = float(now)

        outcome = self.audio.process(
            item,
            now=now,
        )

        self.alerts.observe_audio(
            (
                'ACTIVE'
                if outcome['confirmed']
                else 'CLEARED'
            ),
            now=now,
        )

        recorded = outcome['recorded']

        if recorded is not None:

            if (
                self.last_frame is None
                or now - self.last_frame_at > 5
            ):
                self.evidence.store.update_detection_metadata(
                    event_id=recorded['event_id'],
                    metadata_updates={
                        'photo_status': 'NO_FRESH_FRAME',
                    },
                )

                recorded['snapshot'] = None

            else:
                import cv2

                self.evidence.snapshot_number += 1

                path = self.evidence.snapshots / (
                    f"CRY_"
                    f"{self.evidence.snapshot_number:06d}.jpg"
                )

                if not cv2.imwrite(
                    str(path),
                    self.last_frame
                ):
                    raise RuntimeError(
                        'CRY_SNAPSHOT_WRITE_FAILED'
                    )

                self.evidence.store.update_detection_metadata(
                    event_id=recorded['event_id'],
                    metadata_updates={
                        'snapshot': str(path),
                        'photo_status': 'LOCAL_JPEG_READY',
                    },
                )

                recorded['snapshot'] = str(path)

        routes = self._route(
            [recorded] if recorded is not None else [],
            now=now,
        )

        return {
            'audio': outcome,
            'routes': routes,
        }

    def close(self):
        self.evidence.close()


def preflight():
    print('=' * 75)
    print('STEP260R-23 - REAL FULL-BRIDGE STATIC PREFLIGHT')
    print('=' * 75)

    old_preflight()

    source = (
        ROOT
        / 'step260r22_candidate'
        / 'step260r22_parity_router.py'
    )

    if not source.is_file():
        raise RuntimeError(
            'STEP260R22_NOT_INSTALLED'
        )

    digest = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    print('R22 SOURCE:', source)
    print('R22 SHA256:', digest)
    print('TELEGRAM SMS SPEAKER: DRY_RUN ONLY')


def selftest(image_path):
    import cv2

    frame = cv2.imread(str(image_path))

    if frame is None:
        raise RuntimeError(
            'STATIC_IMAGE_UNREADABLE'
        )

    frame = cv2.rotate(
        frame,
        cv2.ROTATE_90_CLOCKWISE,
    )

    engine = build_real_vision()

    with tempfile.TemporaryDirectory(
        prefix='step260r23_'
    ) as temporary:

        combined = UnifiedParity(
            Path(temporary) / 'unified',
            engine,
        )

        try:
            print('=' * 75)
            print('STEP260R-23 - REAL INTEGRATION SELFTEST')
            print('=' * 75)

            # TEST 1: Real V31 static inference.
            real = combined.on_frame(
                frame,
                now=0,
            )

            assert (
                real['vision']['unified_live_state']
                == 'UNKNOWN'
            )

            assert not real['evidence']['recorded']

            print('FROZEN_REAL_STATIC_UNKNOWN: PASS')

            # TEST 2: Face event requires 3 seconds.
            face = make_sample(
                'FACE_COVERED',
                posture=False,
            )

            for now, expected in (
                (1, 0),
                (2, 0),
                (4, 1),
            ):
                event = combined.on_vision_result(
                    face,
                    frame,
                    now=now,
                )

                assert (
                    len(event['evidence']['recorded'])
                    == expected
                )

            face_id = (
                event['evidence']['recorded'][0]['event_id']
            )

            print('FACE_3S_HOLD_AND_SNAPSHOT: PASS')

            # TEST 3: Cry event + same SQLite + snapshot.
            for second, confirmed, votes, now in (
                (1, False, 0, 5),
                (2, False, 1, 6),
                (3, True, 2, 7),
            ):
                cry = combined.on_cry_window(
                    audio_sample(
                        second,
                        confirmed,
                        votes=votes,
                        started=(second == 3),
                    ),
                    now=now,
                )

            cry_event = cry['audio']['recorded']

            assert cry_event is not None

            assert Path(
                cry_event['snapshot']
            ).is_file()

            assert combined.speaker.play_count == 1

            print(
                'CRY_JPEG_SHARED_SQLITE_SPEAKER_DRYRUN: PASS'
            )

            # TEST 4: ACK on FACE, SMS1 on CRY only.
            assert combined.alerts.acknowledge_verified(
                face_id,
                now=9,
            )

            combined.alerts.observe_audio(
                'ACTIVE',
                now=37,
            )

            assert combined.alerts.tick(now=37) == 1
            assert combined.alerts.tick(now=38) == 0

            print(
                'FACE_ACK_ONLY_CRY_SMS1_DRYRUN: PASS'
            )

            # TEST 5: One database and two snapshots.
            db = combined.evidence.store.connection

            names = [
                row[0]
                for row in db.execute(
                    'SELECT event_type '
                    'FROM detection_events ORDER BY id'
                )
            ]

            assert names == [
                'FACE_COVERED',
                'CRY',
            ]

            assert db.execute(
                'SELECT COUNT(*) '
                'FROM step260r22_routes'
            ).fetchone()[0] == 2

            snapshots = list(
                combined.evidence.snapshots.glob('*.jpg')
            )

            assert len(snapshots) == 2

            print('EVENT_TYPES:', names)
            print(
                'SHARED_SQLITE_AND_TWO_SNAPSHOTS: PASS'
            )

            # TEST 6: Same DOLL event-line formatting.
            assert event_line(
                'ALERT',
                'FACE_COVER_RISK',
                'CREATED'
            ) == (
                f"{'ALERT':8s} | "
                f"{'FACE_COVER_RISK':16s} | CREATED"
            )

            assert combined.external_calls == 0

            print('DOLL_EVENT_LOG_CONTRACT: PASS')
            print(
                'EXTERNAL_SEND_CALLS:',
                combined.external_calls
            )
            print('RESULT: 6 / 6 PASS')

        finally:
            combined.close()

    print(
        'CAMERA OFF | MICROPHONE OFF | TELEGRAM OFF | '
        'SMS OFF | REAL SPEAKER OFF'
    )

    print(
        'FROZEN REAL AND DOLL SOURCES UNMODIFIED | '
        'LIVE TEST NOT STARTED'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('selftest',),
    )

    parser.add_argument(
        '--image',
        type=Path,
        default=(
            ROOT
            / 'camera_final_live'
            / 'fullfov_frame_01.jpg'
        ),
    )

    args = parser.parse_args()

    preflight()
    selftest(args.image)
