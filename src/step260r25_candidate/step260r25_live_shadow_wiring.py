#!/usr/bin/env python3
"""STEP260R-25: REAL V31/R23 -> R24 transport -> DOLL-style logs.

OFFLINE STATIC/SYNTHETIC ONLY.
No camera, ALSA, network, serial, or physical speaker.

Every transport status is truthful DRY_RUN.
No frozen REAL or DOLL source is modified.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path('/home/pi4')

for part in (
    'step260r22_candidate',
    'step260r23_candidate',
    'step260r24_candidate',
    'step260r16_candidate',
    'step260r17_candidate',
    'step260r19_candidate',
):
    sys.path.insert(
        0,
        str(ROOT / part)
    )

from step260r22_parity_router import (
    ParityAlertRouter,
    EVENT_NAMES,
    event_line,
)

from step260r23_unified_parity import (
    UnifiedParity,
    preflight as r23_preflight,
    make_sample,
    audio_sample,
    build_real_vision,
)

from step260r24_real_transports import (
    RealTransports,
    preflight as r24_preflight,
)


class WiredDryRunRouter(ParityAlertRouter):
    """Join R22 policy and R24 transport with one canonical event log."""

    def __init__(
        self,
        store,
        *,
        session,
        max_events=3,
    ):
        super().__init__(
            store,
            max_events=max_events,
            echo=False,
        )

        self.transport = RealTransports(
            store.connection,
            allow_real=False,
            echo=False,
        )

        if self.transport.allow_real:
            raise RuntimeError(
                'STEP260R25_TRANSPORT_MUST_BE_OFF'
            )

        if (
            not isinstance(session, str)
            or not session.isalnum()
        ):
            raise ValueError(
                'Alphanumeric session required'
            )

        self.session = session

    def external_id(self, event_id):
        return (
            f'REAL-{self.session}-E{event_id:06d}'
        )

    def _log(
        self,
        event_id,
        risk,
        channel,
        status,
        now,
    ):
        self.db.execute('''
            INSERT INTO step260r22_actions
            (
                event_id,
                channel,
                status,
                time_s
            )
            VALUES (?, ?, ?, ?)
        ''', (
            event_id,
            channel,
            status,
            now,
        ))

        self.db.commit()

        stored_status = (
            status
            if status.startswith('DRY_RUN')
            else 'DRY_RUN_' + status
        )

        self.store.add_alert(
            event_id=event_id,
            channel=channel,
            status=stored_status,
            recipient='TEST_ONLY',
            message=(
                'STEP260R25: no external '
                'transport was called'
            ),
        )

        print(
            event_line(
                channel,
                risk,
                status
            ),
            flush=True
        )

    def start(
        self,
        event_id,
        *,
        now,
        telegram_api_ok=True,
    ):
        if telegram_api_ok is not True:
            raise ValueError(
                'R25 accepts DRY_RUN route only'
            )

        now = self._time(now)

        row = self.db.execute('''
            SELECT
                event_type,
                confirmed,
                metadata_json
            FROM detection_events
            WHERE id=?
        ''', (event_id,)).fetchone()

        if (
            row is None
            or row[0] not in EVENT_NAMES
            or row[1] != 1
        ):
            raise ValueError(
                'RISK_NOT_CONFIRMED_UPSTREAM'
            )

        metadata = json.loads(
            row[2] or '{}'
        )

        if metadata.get('shadow_only') is not True:
            raise ValueError(
                'R25_REQUIRE_SHADOW_EVIDENCE'
            )

        risk = EVENT_NAMES[row[0]]

        existing = self.db.execute(
            'SELECT 1 '
            'FROM step260r22_routes '
            'WHERE event_id=?',
            (event_id,)
        ).fetchone()

        if existing:
            return 'DUPLICATE_IGNORED'

        count = self.db.execute(
            'SELECT COUNT(*) '
            'FROM step260r22_routes'
        ).fetchone()[0]

        if count >= self.max_events:
            return 'MAX_EVENTS_REACHED'

        self.db.execute('''
            INSERT INTO step260r22_routes
            (
                event_id,
                risk,
                created,
                tg_status
            )
            VALUES (?, ?, ?, 'PENDING')
        ''', (
            event_id,
            risk,
            now,
        ))

        self.db.commit()

        self._log(
            event_id,
            risk,
            'ALERT',
            'CREATED',
            now,
        )

        photo = metadata.get('snapshot')

        if (
            not isinstance(photo, str)
            or not Path(photo).is_file()
            or metadata.get('photo_status')
                == 'NO_FRESH_FRAME'
        ):
            tg_status = (
                'REJECTED_NO_PHOTO'
            )

        else:
            tg_status = (
                self.transport.send_photo(
                    event_id=self.external_id(
                        event_id
                    ),
                    risk=risk,
                    image_path=photo,
                )
            )

        self.db.execute('''
            UPDATE step260r22_routes
            SET tg_status=?
            WHERE event_id=?
        ''', (
            tg_status,
            event_id,
        ))

        self.db.commit()

        self._log(
            event_id,
            risk,
            'TELEGRAM',
            tg_status,
            now,
        )

        self.tick(now=now)

        return (
            'WAIT_ACK_DRY_RUN'
            if tg_status == 'DRY_RUN'
            else 'TG_FAILED'
        )

    def acknowledge_simulated(
        self,
        event_id,
        *,
        now,
    ):
        """Synthetic ACK for selftest only."""

        now = self._time(now)

        row = self.db.execute('''
            SELECT
                risk,
                created,
                tg_status,
                acked,
                cancelled
            FROM step260r22_routes
            WHERE event_id=?
        ''', (event_id,)).fetchone()

        if (
            row is None
            or row[2] != 'DRY_RUN'
            or row[3]
            or row[4]
            or now > row[1] + 60
        ):
            return False

        self.db.execute('''
            UPDATE step260r22_routes
            SET acked=1
            WHERE event_id=?
        ''', (event_id,))

        self.db.commit()

        self._log(
            event_id,
            row[0],
            'ACK',
            'DRY_RUN_ACKNOWLEDGED',
            now,
        )

        return True

    def tick(self, *, now):
        now = self._time(now)

        audio_status = (
            self.audio_status
            if now - self.audio_at <= 3
            else 'UNKNOWN'
        )

        rows = self.db.execute('''
            SELECT
                event_id,
                risk,
                created,
                tg_status,
                acked,
                cancelled,
                sms1_at,
                sms2_at
            FROM step260r22_routes
            ORDER BY event_id
        ''').fetchall()

        queued = 0

        for (
            event_id,
            risk,
            created,
            tg_status,
            acked,
            cancelled,
            sms1_at,
            sms2_at,
        ) in rows:

            if (
                acked
                or cancelled
                or tg_status == 'PENDING'
            ):
                continue

            if risk == 'CRY_CONFIRMED':

                if audio_status == 'CLEARED':
                    self.db.execute('''
                        UPDATE step260r22_routes
                        SET cancelled=1
                        WHERE event_id=?
                    ''', (event_id,))

                    self.db.commit()

                    self._log(
                        event_id,
                        risk,
                        'ESCALATION',
                        'CANCELLED_CRY_CLEARED',
                        now,
                    )

                    continue

                if audio_status != 'ACTIVE':
                    continue

            if sms1_at is None:

                deadline = (
                    created + 30
                    if tg_status == 'DRY_RUN'
                    else created
                )

                if now < deadline:
                    continue

                level = 1
                column = 'sms1_at'

            elif (
                sms2_at is None
                and now >= sms1_at + 20
            ):
                level = 2
                column = 'sms2_at'

            else:
                continue

            self.db.execute(
                'UPDATE step260r22_routes '
                'SET ' + column + '=? '
                'WHERE event_id=?',
                (
                    now,
                    event_id,
                )
            )

            self.db.commit()

            channel = (
                'SMS' + str(level)
            )

            self._log(
                event_id,
                risk,
                channel,
                'QUEUED',
                now,
            )

            result = self.transport.send_sms(
                event_id=self.external_id(
                    event_id
                ),
                risk=risk,
                recipient=level,
            )

            self._log(
                event_id,
                risk,
                channel,
                result,
                now,
            )

            queued += 1

        return queued


def preflight():
    print('=' * 75)
    print(
        'STEP260R-25 - REAL V31 TO TRANSPORT '
        'DRY-RUN PREFLIGHT'
    )
    print('=' * 75)

    r23_preflight()
    r24_preflight()


def selftest(image_path):
    import cv2

    frame = cv2.imread(
        str(image_path)
    )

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
        prefix='step260r25_'
    ) as temporary:

        pipeline = UnifiedParity(
            Path(temporary) / 'unified',
            engine,
        )

        try:
            pipeline.alerts = WiredDryRunRouter(
                pipeline.evidence.store,
                session='R25TEST',
                max_events=3,
            )

            print('=' * 75)
            print(
                'STEP260R-25 - ALL BRIDGES '
                'DRY-RUN INTEGRATION'
            )
            print('=' * 75)

            # TEST 1: Strict V31 with static frame.
            first = pipeline.on_frame(
                frame,
                now=0,
            )

            assert (
                first['vision']['unified_live_state']
                == 'UNKNOWN'
            )

            assert not first['routes']

            print(
                'REAL_V31_UNKNOWN_NO_ALERT: PASS'
            )

            # TEST 2: FACE + snapshot + Telegram dry-run.
            synthetic_face = make_sample(
                'FACE_COVERED',
                posture=False,
            )

            for when in (1, 2, 4):
                face_out = (
                    pipeline.on_vision_result(
                        synthetic_face,
                        frame,
                        now=when,
                    )
                )

            face_id = (
                face_out['evidence']['recorded'][0]
                ['event_id']
            )

            assert (
                face_out['routes'][0][1]
                == 'WAIT_ACK_DRY_RUN'
            )

            print(
                'FACE_JPEG_TO_TG_DRYRUN_ONCE: PASS'
            )

            # TEST 3: CRY + snapshot + Telegram dry-run.
            for second, active, votes, when in (
                (1, False, 0, 5),
                (2, False, 1, 6),
                (3, True, 2, 7),
            ):
                cry_out = pipeline.on_cry_window(
                    audio_sample(
                        second,
                        active,
                        votes=votes,
                        started=(second == 3),
                    ),
                    now=when,
                )

            cry_id = (
                cry_out['audio']['recorded']
                ['event_id']
            )

            assert (
                cry_out['routes'][0][1]
                == 'WAIT_ACK_DRY_RUN'
            )

            assert pipeline.speaker.play_count == 1

            print(
                'CRY_JPEG_TO_TG_DRYRUN_ONCE: PASS'
            )

            # TEST 4: FACE ACK, CRY escalates twice.
            assert (
                pipeline.alerts.acknowledge_simulated(
                    face_id,
                    now=9,
                )
            )

            pipeline.alerts.observe_audio(
                'ACTIVE',
                now=37,
            )

            assert (
                pipeline.alerts.tick(now=37)
                == 1
            )

            pipeline.alerts.observe_audio(
                'ACTIVE',
                now=57,
            )

            assert (
                pipeline.alerts.tick(now=57)
                == 1
            )

            assert (
                pipeline.alerts.tick(now=58)
                == 0
            )

            print(
                'FACE_ACK_CRY_SMS1_SMS2_ONCE: PASS'
            )

            # TEST 5: One SQLite, no false API_ACCEPTED.
            db = (
                pipeline.evidence.store.connection
            )

            attempts = [
                tuple(row)
                for row in db.execute('''
                    SELECT
                        event_id,
                        channel,
                        status
                    FROM step260r24_transport_attempts
                    ORDER BY channel, event_id
                ''')
            ]

            assert len(attempts) == 4

            assert all(
                row[0].startswith(
                    'REAL-R25TEST-E'
                )
                for row in attempts
            )

            assert all(
                row[2] == 'DRY_RUN'
                for row in attempts
            )

            telegram_statuses = [
                row[0]
                for row in db.execute('''
                    SELECT status
                    FROM step260r22_actions
                    WHERE channel='TELEGRAM'
                ''')
            ]

            assert telegram_statuses == [
                'DRY_RUN',
                'DRY_RUN',
            ]

            snapshots = list(
                pipeline.evidence.snapshots.glob(
                    '*.jpg'
                )
            )

            assert len(snapshots) == 2

            print(
                'SINGLE_SQLITE_TWO_SNAPSHOTS_'
                'NO_FALSE_API_ACCEPT: PASS'
            )

            # TEST 6: Restart cannot repeat an SMS.
            revived = RealTransports(
                db,
                allow_real=False,
                echo=False,
            )

            assert revived.send_sms(
                event_id=(
                    pipeline.alerts.external_id(
                        cry_id
                    )
                ),
                risk='CRY_CONFIRMED',
                recipient=2,
            ) == 'DUPLICATE_NOT_RETRIED'

            assert pipeline.external_calls == 0

            print(
                'RESTART_DEDUP_NO_EXTERNAL_CALLS: PASS'
            )

            print(
                'DRY_RUN_ATTEMPTS:',
                attempts
            )

            print('RESULT: 6 / 6 PASS')

        finally:
            pipeline.close()

    print(
        'CAMERA OFF | MICROPHONE OFF | '
        'TELEGRAM OFF | SMS OFF | SPEAKER OFF'
    )

    print(
        'NO REAL SEND | NO TRAINING | '
        'NO FROZEN MODEL MODIFICATIONS'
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
