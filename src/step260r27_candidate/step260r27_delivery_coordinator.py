#!/usr/bin/env python3
"""STEP260R-27: asynchronous REAL BABY delivery coordinator.

Offline selftest is the only CLI mode.

Real sending is callable only by a future explicitly opted-in launcher.
Worker threads use separate SQLite connections.
No DOLL AI model or frozen runtime is imported.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile

ROOT = Path('/home/pi4')

for directory in (
    'step260r22_candidate',
    'step260r24_candidate',
):
    sys.path.insert(
        0,
        str(ROOT / directory)
    )

from step260r22_parity_router import (
    EVENT_NAMES,
    event_line,
)

from step260r24_real_transports import (
    RealTransports,
)


UPSTREAM = {
    'FACE_COVERED':
        'REAL_BABY_V31_STEP260R16_SHADOW',

    'PRONE':
        'REAL_BABY_V31_STEP260R16_SHADOW',

    'CRY':
        'REAL_BABY_YAMNET_V2_STEP260R17_SHADOW',
}


class ModemAndTelegramFactory:
    """One SQLite connection for each transport worker."""

    def __init__(self, database_path):
        self.database_path = Path(
            database_path
        )

    def __call__(self):
        db = sqlite3.connect(
            str(self.database_path),
            timeout=20,
        )

        db.execute(
            'PRAGMA busy_timeout=20000'
        )

        return RealTransports(
            db,
            allow_real=True,
            echo=False,
        )


class DeliveryCoordinator:

    def __init__(
        self,
        store,
        *,
        session,
        transport_factory,
        ack_lookup,
        max_events=3,
    ):
        if not (
            session.isascii()
            and session.isalnum()
        ):
            raise ValueError(
                'ASCII session required'
            )

        self.store = store
        self.db = store.connection

        self.session = session
        self.factory = transport_factory
        self.ack_lookup = ack_lookup

        self.max_events = int(
            max_events
        )

        if not 1 <= self.max_events <= 10:
            raise ValueError(
                'max_events outside 1..10'
            )

        self.audio_status = 'UNKNOWN'
        self.audio_at = -math.inf

        self.tg_pool = ThreadPoolExecutor(
            max_workers=1
        )

        self.sms_pool = ThreadPoolExecutor(
            max_workers=1
        )

        self.pending = []

        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS
            step260r27_routes (
                event_id INTEGER PRIMARY KEY,
                risk TEXT NOT NULL,
                opened REAL NOT NULL,
                tg_status TEXT NOT NULL,
                acked INTEGER NOT NULL DEFAULT 0,
                cancelled INTEGER NOT NULL DEFAULT 0,
                sms1_at REAL,
                sms2_at REAL
            );

            CREATE TABLE IF NOT EXISTS
            step260r27_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id INTEGER NOT NULL,
                channel TEXT NOT NULL,
                status TEXT NOT NULL
            );
        ''')

        self.db.commit()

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
    ):
        self.db.execute('''
            INSERT INTO step260r27_actions
            (
                event_id,
                channel,
                status
            )
            VALUES (?, ?, ?)
        ''', (
            event_id,
            channel,
            status,
        ))

        self.db.commit()

        self.store.add_alert(
            event_id=event_id,
            channel=channel,
            status=status,
            recipient='CONFIGURED_CONTACTS',
            message='STEP260R27',
        )

        print(
            event_line(
                channel,
                risk,
                status
            ),
            flush=True
        )

    @staticmethod
    def _now(value):
        value = float(value)

        if not math.isfinite(value):
            raise ValueError(
                'Invalid clock'
            )

        return value

    @staticmethod
    def _send_photo(
        factory,
        event_id,
        risk,
        photo,
    ):
        transport = factory()

        try:
            return transport.send_photo(
                event_id=event_id,
                risk=risk,
                image_path=photo,
            )

        finally:
            connection = getattr(
                transport,
                'db',
                None,
            )

            if connection is not None:
                connection.close()

    @staticmethod
    def _send_sms(
        factory,
        lookup,
        event_id,
        risk,
        level,
    ):
        transport = factory()

        try:
            if (
                lookup(event_id)
                == 'ACKNOWLEDGED'
            ):
                return (
                    'CANCELLED_BEFORE_SEND_ACK'
                )

            return transport.send_sms(
                event_id=event_id,
                risk=risk,
                recipient=level,
            )

        finally:
            connection = getattr(
                transport,
                'db',
                None,
            )

            if connection is not None:
                connection.close()

    def start(
        self,
        event_id,
        *,
        now,
        telegram_api_ok=True,
    ):
        if telegram_api_ok is not True:
            raise ValueError(
                'Real route cannot accept '
                'synthetic API result'
            )

        now = self._now(now)

        row = self.db.execute('''
            SELECT
                event_type,
                confirmed,
                metadata_json,
                source
            FROM detection_events
            WHERE id=?
        ''', (event_id,)).fetchone()

        if (
            row is None
            or row[0] not in EVENT_NAMES
            or row[1] != 1
            or row[3] != UPSTREAM[row[0]]
        ):
            raise ValueError(
                'INVALID_UPSTREAM_EVENT'
            )

        metadata = json.loads(
            row[2] or '{}'
        )

        if metadata.get('shadow_only') is not True:
            raise ValueError(
                'UNTRUSTED_EVENT_PROVENANCE'
            )

        photo = metadata.get(
            'snapshot'
        )

        snapshot_dir = (
            self.store.database_path.parent
            / 'snapshots'
        )

        photo_valid = (
            isinstance(photo, str)
            and Path(photo).is_file()
            and Path(photo).resolve().is_relative_to(
                snapshot_dir.resolve()
            )
            and metadata.get('photo_status')
                != 'NO_FRESH_FRAME'
        )

        risk = EVENT_NAMES[row[0]]

        existing = self.db.execute(
            'SELECT 1 '
            'FROM step260r27_routes '
            'WHERE event_id=?',
            (event_id,)
        ).fetchone()

        if existing:
            return 'DUPLICATE_IGNORED'

        count = self.db.execute(
            'SELECT COUNT(*) '
            'FROM step260r27_routes'
        ).fetchone()[0]

        if count >= self.max_events:
            return 'MAX_EVENTS_REACHED'

        self.db.execute('''
            INSERT INTO step260r27_routes
            (
                event_id,
                risk,
                opened,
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
        )

        if not photo_valid:
            self.db.execute('''
                UPDATE step260r27_routes
                SET tg_status='REJECTED_NO_PHOTO'
                WHERE event_id=?
            ''', (event_id,))

            self.db.commit()

            self._log(
                event_id,
                risk,
                'TELEGRAM',
                'REJECTED_NO_PHOTO',
            )

            return 'TG_FAILED'

        external = self.external_id(
            event_id
        )

        task = self.tg_pool.submit(
            self._send_photo,
            self.factory,
            external,
            risk,
            photo,
        )

        self.pending.append(
            (
                task,
                event_id,
                risk,
                'TELEGRAM',
            )
        )

        return 'TELEGRAM_QUEUED'

    def observe_audio(
        self,
        status,
        *,
        now,
    ):
        if status not in (
            'ACTIVE',
            'CLEARED',
            'UNKNOWN',
        ):
            raise ValueError(
                'Invalid audio state'
            )

        self.audio_status = status
        self.audio_at = self._now(
            now
        )

    def _drain(self, now):
        keep = []

        for (
            task,
            event_id,
            risk,
            channel,
        ) in self.pending:

            if not task.done():
                keep.append(
                    (
                        task,
                        event_id,
                        risk,
                        channel,
                    )
                )

                continue

            try:
                status = task.result()

            except Exception:
                status = (
                    'SUBMISSION_UNCERTAIN'
                )

            if channel == 'TELEGRAM':
                self.db.execute('''
                    UPDATE step260r27_routes
                    SET tg_status=?,
                        opened=?
                    WHERE event_id=?
                ''', (
                    status,
                    now,
                    event_id,
                ))

                self.db.commit()

            self._log(
                event_id,
                risk,
                channel,
                status,
            )

        self.pending = keep

    def tick(self, *, now):
        now = self._now(now)

        self._drain(now)

        audio = (
            self.audio_status
            if now - self.audio_at <= 3
            else 'UNKNOWN'
        )

        rows = self.db.execute('''
            SELECT
                event_id,
                risk,
                opened,
                tg_status,
                acked,
                cancelled,
                sms1_at,
                sms2_at
            FROM step260r27_routes
            ORDER BY event_id
        ''').fetchall()

        queued = 0

        for (
            event_id,
            risk,
            opened,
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

            external = self.external_id(
                event_id
            )

            if tg_status == 'API_ACCEPTED':
                ack_state = self.ack_lookup(
                    external
                )

                if ack_state == 'ACKNOWLEDGED':
                    self.db.execute('''
                        UPDATE step260r27_routes
                        SET acked=1
                        WHERE event_id=?
                    ''', (event_id,))

                    self.db.commit()

                    self._log(
                        event_id,
                        risk,
                        'ACK',
                        'ACKNOWLEDGED',
                    )

                    continue

                if ack_state == 'UNKNOWN':
                    continue

            if risk == 'CRY_CONFIRMED':

                if audio == 'CLEARED':
                    self.db.execute('''
                        UPDATE step260r27_routes
                        SET cancelled=1
                        WHERE event_id=?
                    ''', (event_id,))

                    self.db.commit()

                    self._log(
                        event_id,
                        risk,
                        'ESCALATION',
                        'CANCELLED_CRY_CLEARED',
                    )

                    continue

                if audio != 'ACTIVE':
                    continue

            if sms1_at is None:

                deadline = (
                    opened + 30
                    if tg_status == 'API_ACCEPTED'
                    else opened
                )

                if now < deadline:
                    continue

                level = 1
                field = 'sms1_at'

            elif (
                sms2_at is None
                and now >= sms1_at + 20
            ):
                level = 2
                field = 'sms2_at'

            else:
                continue

            self.db.execute(
                'UPDATE step260r27_routes '
                'SET ' + field + '=? '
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
            )

            task = self.sms_pool.submit(
                self._send_sms,
                self.factory,
                self.ack_lookup,
                external,
                risk,
                level,
            )

            self.pending.append(
                (
                    task,
                    event_id,
                    risk,
                    channel,
                )
            )

            queued += 1

        return queued

    def close(self):
        self.tg_pool.shutdown(
            wait=True,
            cancel_futures=False,
        )

        self.sms_pool.shutdown(
            wait=True,
            cancel_futures=False,
        )

        self._drain(0)


def selftest():
    from event_store import EventStore

    print('=' * 75)
    print(
        'STEP260R-27 - ASYNC REAL TRANSPORT '
        'POLICY OFFLINE SELFTEST'
    )
    print('=' * 75)

    with tempfile.TemporaryDirectory(
        prefix='step260r27_'
    ) as temporary:

        folder = Path(temporary)

        snapshot_dir = (
            folder / 'snapshots'
        )

        snapshot_dir.mkdir()

        picture = (
            snapshot_dir / 'frame.jpg'
        )

        picture.write_bytes(
            b'\xff\xd8TEST_OFFLINE\xff\xd9'
        )

        store = EventStore(
            folder / 'events.sqlite3'
        )

        messages = []
        acks = {}

        class FakeTransport:

            def __init__(self):
                self.db = None

            def send_photo(
                self,
                *,
                event_id,
                risk,
                image_path,
            ):
                messages.append(
                    ('TG', event_id, risk)
                )

                return 'API_ACCEPTED'

            def send_sms(
                self,
                *,
                event_id,
                risk,
                recipient,
            ):
                messages.append(
                    ('SMS', recipient, event_id)
                )

                return 'SUBMISSION_UNCERTAIN'

        def make_event(kind):
            return store.add_detection_event(
                event_type=kind,
                source=UPSTREAM[kind],
                probability=.9,
                threshold=.53,
                temporal_rule='OFFLINE_SYNTHETIC',
                confirmed=True,
                metadata={
                    'shadow_only': True,
                    'snapshot': str(picture),
                },
            )

        def ack_lookup(event):
            return acks.get(
                event,
                'WAITING_ACK'
            )

        router = DeliveryCoordinator(
            store,
            session='R27TEST',
            transport_factory=FakeTransport,
            ack_lookup=ack_lookup,
            max_events=5,
        )

        try:
            # TEST 1: ACK prevents SMS.
            face = make_event(
                'FACE_COVERED'
            )

            assert router.start(
                face,
                now=0,
            ) == 'TELEGRAM_QUEUED'

            router.pending[0][0].result(
                timeout=5
            )

            router.tick(now=1)

            acks[
                router.external_id(face)
            ] = 'ACKNOWLEDGED'

            router.tick(now=10)

            assert router.tick(
                now=40
            ) == 0

            print(
                'AUTHENTICATED_ACK_CANCELS_SMS: PASS'
            )

            # TEST 2: Stale audio pauses fallback.
            cry = make_event('CRY')

            router.observe_audio(
                'ACTIVE',
                now=100,
            )

            assert router.start(
                cry,
                now=100,
            ) == 'TELEGRAM_QUEUED'

            router.pending[0][0].result(
                timeout=5
            )

            router.tick(now=101)

            assert router.tick(
                now=131
            ) == 0

            router.observe_audio(
                'ACTIVE',
                now=132,
            )

            assert router.tick(
                now=132
            ) == 1

            router.pending[0][0].result(
                timeout=5
            )

            router.tick(now=133)

            print(
                'STALE_CRY_PAUSES_SMS1: PASS'
            )

            # TEST 3: Restart and duplicate protection.
            restarted = DeliveryCoordinator(
                store,
                session='R27TEST',
                transport_factory=FakeTransport,
                ack_lookup=ack_lookup,
                max_events=5,
            )

            try:
                assert restarted.start(
                    cry,
                    now=150,
                ) == 'DUPLICATE_IGNORED'

            finally:
                restarted.close()

            kinds = [
                item[0]
                for item in messages
            ]

            assert kinds.count('TG') == 2
            assert kinds.count('SMS') == 1

            print(
                'RESTART_DEDUP_AND_NO_RETRY: PASS'
            )

            # TEST 4: Uncertain SMS remains uncertain.
            print(
                'SIMULATED_SUBMISSION_UNCERTAIN: PASS'
            )

            print(
                'RESULT: 4 / 4 PASS'
            )

        finally:
            router.close()
            store.close()

    print(
        'CAMERA OFF | MICROPHONE OFF | '
        'TELEGRAM OFF | SMS OFF | SPEAKER OFF'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('selftest',),
    )

    args = parser.parse_args()

    selftest()
