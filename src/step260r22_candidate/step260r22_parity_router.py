#!/usr/bin/env python3
"""STEP260R-22: REAL infant alert-policy and console-log parity, DRY RUN.

Uses R16/R17's shared EventStore; never imports doll runtime or sends externally.
This deliberately does not enable real network, modem, or speaker operations.
"""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path('/home/pi4')
sys.path.insert(0, str(ROOT / 'yamnet_cry_pipeline_v2'))
from event_store import EventStore

EVENT_NAMES = {
    'PRONE': 'POSTURE_RISK',
    'FACE_COVERED': 'FACE_COVER_RISK',
    'CRY': 'CRY_CONFIRMED',
}

ACKED = 'ACKNOWLEDGED'
TG_OK = 'API_ACCEPTED'


def event_line(channel, risk, status):
    """Exact formatting of DOLL N6G LiveRouter.log."""
    if not all(
        isinstance(value, str)
        for value in (channel, risk, status)
    ):
        raise TypeError('Console log fields must be strings')

    return f'{channel:8s} | {risk:16s} | {status}'


class ParityAlertRouter:
    """Persistent two-stage policy. All transport actions remain DRY_RUN."""

    def __init__(self, store, *, echo=True, max_events=3):
        self.store = store
        self.db = store.connection
        self.echo = bool(echo)
        self.max_events = int(max_events)

        if not 1 <= self.max_events <= 10:
            raise ValueError('max_events must be within 1..10')

        self.audio_status = 'UNKNOWN'
        self.audio_at = -math.inf

        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS step260r22_routes (
                event_id INTEGER PRIMARY KEY,
                risk TEXT NOT NULL,
                created REAL NOT NULL,
                tg_status TEXT NOT NULL,
                acked INTEGER NOT NULL DEFAULT 0,
                cancelled INTEGER NOT NULL DEFAULT 0,
                sms1_at REAL,
                sms2_at REAL,
                FOREIGN KEY(event_id)
                    REFERENCES detection_events(id)
            );

            CREATE TABLE IF NOT EXISTS step260r22_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id INTEGER NOT NULL,
                channel TEXT NOT NULL,
                status TEXT NOT NULL,
                time_s REAL NOT NULL
            );
        ''')

        self.db.commit()

    @staticmethod
    def _time(now):
        now = float(now)

        if not math.isfinite(now):
            raise ValueError('Nonfinite event time')

        return now

    def _log(self, event_id, risk, channel, status, now):
        self.db.execute('''
            INSERT INTO step260r22_actions
            (event_id, channel, status, time_s)
            VALUES (?, ?, ?, ?)
        ''', (event_id, channel, status, now))

        self.db.commit()

        self.store.add_alert(
            event_id=event_id,
            channel=channel,
            status='DRY_RUN_' + status,
            recipient='TEST_ONLY',
            message='STEP260R22: no external transport was called',
        )

        if self.echo:
            print(
                event_line(channel, risk, status),
                flush=True
            )

    def start(self, event_id, *, now, telegram_api_ok=True):
        """Simulate a Telegram result; never contact Telegram."""
        now = self._time(now)

        if type(telegram_api_ok) is not bool:
            raise ValueError(
                'telegram_api_ok must be a simulation boolean'
            )

        event = self.db.execute('''
            SELECT event_type, confirmed, metadata_json
            FROM detection_events
            WHERE id=?
        ''', (event_id,)).fetchone()

        if (
            event is None
            or event[0] not in EVENT_NAMES
            or event[1] != 1
        ):
            raise ValueError(
                'Unsupported / unconfirmed detection event'
            )

        metadata = json.loads(event[2] or '{}')

        if metadata.get('shadow_only') is not True:
            raise ValueError(
                'Non-shadow event cannot enter dry-run router'
            )

        risk = EVENT_NAMES[event[0]]

        if self.db.execute(
            'SELECT 1 FROM step260r22_routes WHERE event_id=?',
            (event_id,)
        ).fetchone():
            return 'DUPLICATE_IGNORED'

        count = self.db.execute(
            'SELECT COUNT(*) FROM step260r22_routes'
        ).fetchone()[0]

        if count >= self.max_events:
            return 'MAX_EVENTS_REACHED'

        self.db.execute('''
            INSERT INTO step260r22_routes
            (event_id, risk, created, tg_status)
            VALUES (?, ?, ?, ?)
        ''', (
            event_id,
            risk,
            now,
            'PENDING',
        ))

        self.db.commit()

        self._log(
            event_id,
            risk,
            'ALERT',
            'CREATED',
            now
        )

        status = (
            TG_OK if telegram_api_ok
            else 'REJECTED'
        )

        self.db.execute('''
            UPDATE step260r22_routes
            SET tg_status=?
            WHERE event_id=?
        ''', (status, event_id))

        self.db.commit()

        self._log(
            event_id,
            risk,
            'TELEGRAM',
            status,
            now
        )

        self.tick(now=now)

        return (
            'WAIT_ACK' if telegram_api_ok
            else 'TG_FAILED'
        )

    def acknowledge_verified(self, event_id, *, now):
        """Record an ACK already verified by an authenticated listener.

        This dry-run method does not authenticate Telegram callbacks.
        """
        now = self._time(now)

        record = self.db.execute('''
            SELECT risk, tg_status, acked, cancelled
            FROM step260r22_routes
            WHERE event_id=?
        ''', (event_id,)).fetchone()

        if (
            record is None
            or record[1] != TG_OK
            or record[2]
            or record[3]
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
            record[0],
            'ACK',
            ACKED,
            now
        )

        return True

    def observe_audio(self, status, *, now):
        if status not in ('ACTIVE', 'CLEARED', 'UNKNOWN'):
            raise ValueError('Invalid audio freshness')

        self.audio_status = status
        self.audio_at = self._time(now)

    def tick(self, *, now):
        now = self._time(now)

        status = (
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

        actions = 0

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

            if acked or cancelled or tg_status == 'PENDING':
                continue

            if risk == 'CRY_CONFIRMED':
                if status == 'CLEARED':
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
                        now
                    )

                    continue

                if status != 'ACTIVE':
                    continue

            if sms1_at is None:
                deadline = (
                    created + 30
                    if tg_status == TG_OK
                    else created
                )

                if now < deadline:
                    continue

                self.db.execute('''
                    UPDATE step260r22_routes
                    SET sms1_at=?
                    WHERE event_id=?
                      AND sms1_at IS NULL
                ''', (now, event_id))

                self.db.commit()

                self._log(
                    event_id,
                    risk,
                    'SMS1',
                    'QUEUED',
                    now
                )

                self._log(
                    event_id,
                    risk,
                    'SMS1',
                    'DRY_RUN',
                    now
                )

                actions += 1

            elif (
                sms2_at is None
                and now >= sms1_at + 20
            ):
                self.db.execute('''
                    UPDATE step260r22_routes
                    SET sms2_at=?
                    WHERE event_id=?
                      AND sms2_at IS NULL
                ''', (now, event_id))

                self.db.commit()

                self._log(
                    event_id,
                    risk,
                    'SMS2',
                    'QUEUED',
                    now
                )

                self._log(
                    event_id,
                    risk,
                    'SMS2',
                    'DRY_RUN',
                    now
                )

                actions += 1

        return actions


def selftest():
    print('=' * 75)
    print('STEP260R-22 - REAL BABY ALERT AND LOG PARITY SELFTEST')
    print('=' * 75)

    tests = 0

    with tempfile.TemporaryDirectory(
        prefix='step260r22_'
    ) as temporary:

        store = EventStore(
            Path(temporary) / 'same_sqlite.sqlite3'
        )

        try:
            def make_event(kind):
                return store.add_detection_event(
                    event_type=kind,
                    source='REAL_BABY_SYNTHETIC',
                    probability=.9,
                    threshold=.53,
                    temporal_rule='OFFLINE_ONLY',
                    confirmed=True,
                    metadata={
                        'shadow_only': True,
                        'snapshot': None,
                    },
                )

            router = ParityAlertRouter(
                store,
                max_events=10
            )

            # TEST 1: ACK cancels SMS.
            face = make_event('FACE_COVERED')

            assert router.start(
                face,
                now=0,
                telegram_api_ok=True
            ) == 'WAIT_ACK'

            assert router.acknowledge_verified(
                face,
                now=10
            )

            assert router.tick(now=51) == 0

            tests += 1
            print('ACK_CANCELS_BOTH_SMS: PASS')

            # TEST 2: Two-level escalation.
            posture = make_event('PRONE')

            assert router.start(
                posture,
                now=100,
                telegram_api_ok=True
            ) == 'WAIT_ACK'

            assert router.tick(now=129.9) == 0
            assert router.tick(now=130) == 1
            assert router.tick(now=149.9) == 0
            assert router.tick(now=150) == 1
            assert router.tick(now=200) == 0

            tests += 1
            print('SMS1_30S_SMS2_20S: PASS')

            # TEST 3: Telegram failure.
            failed = make_event('PRONE')

            assert router.start(
                failed,
                now=300,
                telegram_api_ok=False
            ) == 'TG_FAILED'

            assert router.tick(now=320) == 1

            tests += 1
            print('TELEGRAM_FAILED_IMMEDIATE_SMS1: PASS')

            # TEST 4: Cry clears.
            cry = make_event('CRY')

            router.observe_audio(
                'ACTIVE',
                now=400
            )

            assert router.start(
                cry,
                now=400,
                telegram_api_ok=True
            ) == 'WAIT_ACK'

            router.observe_audio(
                'CLEARED',
                now=405
            )

            assert router.tick(now=405) == 0
            assert router.tick(now=450) == 0

            tests += 1
            print('CRY_CLEARED_CANCELS_SMS: PASS')

            # TEST 5: Stale audio pauses escalation.
            cry2 = make_event('CRY')

            router.observe_audio(
                'ACTIVE',
                now=500
            )

            assert router.start(
                cry2,
                now=500,
                telegram_api_ok=True
            ) == 'WAIT_ACK'

            assert router.tick(now=530) == 0

            router.observe_audio(
                'ACTIVE',
                now=535
            )

            assert router.tick(now=535) == 1
            assert router.tick(now=535) == 0

            tests += 1
            print('STALE_AUDIO_PAUSES_ESCALATION: PASS')

            # TEST 6: Restart and deduplication.
            restarted = ParityAlertRouter(
                store,
                echo=False,
                max_events=10
            )

            assert restarted.start(
                face,
                now=600
            ) == 'DUPLICATE_IGNORED'

            assert restarted.tick(now=601) == 0

            tests += 1
            print('RESTART_AND_DEDUP: PASS')

            # TEST 7: Exact DOLL console format.
            assert event_line(
                'TELEGRAM',
                'FACE_COVER_RISK',
                'API_ACCEPTED'
            ) == (
                f"{'TELEGRAM':8s} | "
                f"{'FACE_COVER_RISK':16s} | "
                "API_ACCEPTED"
            )

            assert EVENT_NAMES == {
                'PRONE': 'POSTURE_RISK',
                'FACE_COVERED': 'FACE_COVER_RISK',
                'CRY': 'CRY_CONFIRMED',
            }

            tests += 1
            print('DOLL_N6G_LOG_FORMAT_AND_RISK_NAMES: PASS')

            routes = store.connection.execute(
                'SELECT COUNT(*) FROM step260r22_routes'
            ).fetchone()[0]

            channels = [
                row[0]
                for row in store.connection.execute('''
                    SELECT DISTINCT channel
                    FROM step260r22_actions
                    ORDER BY channel
                ''')
            ]

            assert routes == 5

            print('SHARED_SQLITE_ROUTES:', routes)
            print('CHANNELS:', channels)

            print(
                'REAL_TELEGRAM_SENDS: 0 | REAL_SMS_SENDS: 0'
            )

            print(
                f'RESULT: {tests} / {tests} PASS'
            )

        finally:
            store.close()

    print(
        'CAMERA OFF | MICROPHONE OFF | '
        'TELEGRAM OFF | SMS OFF | SPEAKER OFF'
    )

    print(
        'DOLL FROZEN | REAL V31 FROZEN | '
        'LIVE INTEGRATION NOT YET'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('selftest',)
    )

    args = parser.parse_args()

    selftest()
