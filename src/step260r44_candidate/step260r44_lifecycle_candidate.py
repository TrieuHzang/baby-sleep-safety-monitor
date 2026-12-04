#!/usr/bin/env python3
"""STEP260R-44: offline-only coordinator lifecycle candidate.

Keeps pending alert escalation ticking after a bounded capture session.
Avoids R27's _drain(0) timestamp bug.
No real messages are sent.
"""

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path('/home/pi4')

R27 = (
    ROOT /
    'step260r27_candidate/step260r27_delivery_coordinator.py'
)

EXPECTED_R27 = (
    '553518e0fdf1da44b8489fb9a12f21be9dac8ad3ff9d66ef088e75301d6053fc'
)

sys.path.insert(0, str(R27.parent))
sys.path.insert(
    0,
    str(ROOT / 'yamnet_cry_pipeline_v2')
)

from step260r27_delivery_coordinator import DeliveryCoordinator
from event_store import EventStore


class LifecycleCoordinator(DeliveryCoordinator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_tick = None

    def tick(self, *, now):
        self.last_tick = self._now(now)
        return super().tick(now=self.last_tick)

    def unresolved(self):
        routes = self.db.execute("""
            SELECT
                event_id,
                risk,
                tg_status,
                acked,
                cancelled,
                sms1_at,
                sms2_at
            FROM step260r27_routes
            ORDER BY event_id
        """).fetchall()

        remaining = []

        for (
            eid,
            risk,
            tg,
            acked,
            cancelled,
            sms1,
            sms2
        ) in routes:

            if acked or cancelled or sms2 is not None:
                continue

            remaining.append((
                eid,
                risk,
                tg,
                sms1,
                sms2
            ))

        return remaining

    def settle_after_capture(
        self,
        *,
        now,
        grace_seconds=55,
        on_step=None,
        realtime=False
    ):
        if not 0 <= grace_seconds <= 180:
            raise ValueError('Invalid grace_seconds')

        initial = self._now(now)

        for offset in range(int(grace_seconds) + 1):
            tick_time = initial + offset

            if on_step is not None:
                on_step(tick_time)

            self.tick(now=tick_time)

            if (
                not self.unresolved()
                and not self.pending
            ):
                return {
                    'status': 'SETTLED',
                    'elapsed': offset,
                    'unresolved': []
                }

            if realtime and offset < int(grace_seconds):
                time.sleep(1)

            elif not realtime:
                time.sleep(0)

        return {
            'status': 'UNRESOLVED',
            'elapsed': int(grace_seconds),
            'unresolved': self.unresolved()
        }

    def close(self):
        self.tg_pool.shutdown(
            wait=True,
            cancel_futures=False
        )

        self.sms_pool.shutdown(
            wait=True,
            cancel_futures=False
        )

        self._drain(
            self.last_tick
            if self.last_tick is not None
            else time.monotonic()
        )


def fake_event(store, risk):
    snapdir = (
        store.database_path.parent
        / 'snapshots'
    )

    snapdir.mkdir(
        parents=True,
        exist_ok=True
    )

    photo = snapdir / f'{risk.lower()}.jpg'

    photo.write_bytes(
        b'\xff\xd8FAKE_TEST_JPEG\xff\xd9'
    )

    if risk == 'CRY':
        source = (
            'REAL_BABY_YAMNET_V2_STEP260R17_SHADOW'
        )
    else:
        source = (
            'REAL_BABY_V31_STEP260R16_SHADOW'
        )

    return store.add_detection_event(
        event_type=risk,
        source=source,
        probability=.8,
        threshold=.65,
        temporal_rule='OFFLINE_TEST',
        confirmed=True,

        metadata={
            'shadow_only': True,
            'snapshot': str(photo),
            'photo_status': 'LOCAL_JPEG_READY'
        },
    )


def selftest():
    print('=' * 76)
    print('STEP260R-44 - POST-CAPTURE ESCALATION OFFLINE SELFTEST')
    print('=' * 76)

    actual = hashlib.sha256(
        R27.read_bytes()
    ).hexdigest()

    if actual != EXPECTED_R27:
        raise RuntimeError(
            'FROZEN_R27_HASH_MISMATCH'
        )

    print('R27_SOURCE_SHA: PASS')

    with tempfile.TemporaryDirectory(
        prefix='step260r44_'
    ) as temp:

        calls = []
        ack = {}

        class FakeTransport:
            db = None

            def send_photo(
                self,
                *,
                event_id,
                risk,
                image_path
            ):
                calls.append((
                    'TELEGRAM',
                    event_id
                ))

                return 'API_ACCEPTED'

            def send_sms(
                self,
                *,
                event_id,
                risk,
                recipient
            ):
                calls.append((
                    'SMS' + str(recipient),
                    event_id
                ))

                return 'DRY_RUN'

        with EventStore(
            Path(temp) / 'test.sqlite3'
        ) as store:

            router = LifecycleCoordinator(
                store,
                session='R44TEST',
                transport_factory=lambda: FakeTransport(),
                ack_lookup=lambda eid: ack.get(
                    eid,
                    'WAITING_ACK'
                ),
                max_events=10,
            )

            try:
                # Event just before camera capture ends.
                first = fake_event(
                    store,
                    'FACE_COVERED'
                )

                assert router.start(
                    first,
                    now=100
                ) == 'TELEGRAM_QUEUED'

                for task, *_ in router.pending:
                    task.result(timeout=3)

                router.tick(now=101)

                result = router.settle_after_capture(
                    now=102,
                    grace_seconds=55
                )

                for task, *_ in router.pending:
                    task.result(timeout=3)

                router.tick(now=157)

                channels = [
                    action[0]
                    for action in calls
                ]

                assert result['status'] == 'SETTLED'
                assert channels.count('TELEGRAM') == 1
                assert channels.count('SMS1') == 1
                assert channels.count('SMS2') == 1

                print(
                    'CAMERA_STOP_BEFORE_SMS1_SMS2_BOTH_DISPATCHED: PASS'
                )

                # Authenticated ACK cancels both SMS levels.
                second = fake_event(
                    store,
                    'FACE_COVERED'
                )

                assert router.start(
                    second,
                    now=200
                ) == 'TELEGRAM_QUEUED'

                for task, *_ in router.pending:
                    task.result(timeout=3)

                router.tick(now=201)

                ack[
                    router.external_id(second)
                ] = 'ACKNOWLEDGED'

                result = router.settle_after_capture(
                    now=202,
                    grace_seconds=55
                )

                assert result['status'] == 'SETTLED'

                sms_count = sum(
                    channel.startswith('SMS')
                    for channel, eid in calls
                    if eid == router.external_id(second)
                )

                assert sms_count == 0

                print(
                    'ACK_DURING_GRACE_CANCELS_SMS: PASS'
                )

                # Stale cry audio cannot justify escalation.
                third = fake_event(
                    store,
                    'CRY'
                )

                assert router.start(
                    third,
                    now=300
                ) == 'TELEGRAM_QUEUED'

                for task, *_ in router.pending:
                    task.result(timeout=3)

                router.observe_audio(
                    'ACTIVE',
                    now=300
                )

                router.tick(now=301)

                result = router.settle_after_capture(
                    now=302,
                    grace_seconds=55
                )

                assert result['status'] == 'UNRESOLVED'

                assert any(
                    row[0] == third
                    for row in result['unresolved']
                )

                assert not any(
                    channel.startswith('SMS')
                    and eid == router.external_id(third)
                    for channel, eid in calls
                )

                print(
                    'STALE_CRY_REMAINS_UNRESOLVED_NO_SMS: PASS'
                )

                # Closing must not replace timestamps with zero.
                fourth = fake_event(
                    store,
                    'FACE_COVERED'
                )

                assert router.start(
                    fourth,
                    now=400
                ) == 'TELEGRAM_QUEUED'

                router.tick(now=401)

            finally:
                router.close()

            opened = store.connection.execute("""
                SELECT opened
                FROM step260r27_routes
                WHERE event_id=?
            """, (fourth,)).fetchone()[0]

            assert opened != 0.0

            print(
                'CLOSE_NEVER_DRAINS_AT_ZERO: PASS'
            )

    print('RESULT: 4 / 4 PASS')

    print(
        'CAMERA OFF | MIC OFF | TELEGRAM OFF | '
        'SMS OFF | SPEAKER OFF'
    )

    print(
        'FAKE SENDERS ONLY | NO CREDENTIALS | '
        'NO FROZEN WRITES'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('selftest',)
    )

    parser.parse_args()
    selftest()
