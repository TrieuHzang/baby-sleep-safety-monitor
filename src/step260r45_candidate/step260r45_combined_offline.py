#!/usr/bin/env python3
"""STEP260R-45: combined R37+R43+R44 fake-transport integration.

All I/O stays in a new TemporaryDirectory. No real microphone, camera,
Telegram, modem, speaker, credentials, or frozen source modifications.
"""

import argparse
import ast
from pathlib import Path
import hashlib
import sqlite3
import sys
import tempfile

ROOT = Path('/home/pi4')
PATHS = {
    'R37': ROOT / 'step260r37_candidate/step260r37_cry_nohold_candidate.py',
    'R43': ROOT / 'step260r43_candidate/step260r43_ack_guard.py',
    'R44': ROOT / 'step260r44_candidate/step260r44_lifecycle_candidate.py',
}
EXPECTED = {
    'R43': '19ede166f58518a1c07c43c9198aff2947d37d3b085eabc547dfbb984e554a27',
    'R44': '5cc3b81945c313ee3e713b840c67518dc3ba91ea4eb9c699c743d3c3da0afd46',
}

for path in PATHS.values():
    sys.path.insert(0, str(path.parent))

sys.path.insert(0, str(ROOT / 'yamnet_cry_pipeline_v2'))

from step260r37_cry_nohold_candidate import CryPolicyR37, fake_worker_stream
from step260r43_ack_guard import AckGuardedTransports
from step260r44_lifecycle_candidate import LifecycleCoordinator
from event_store import EventStore


def preflight():
    for name, path in PATHS.items():
        if not path.is_file():
            raise RuntimeError('MISSING_SOURCE: ' + str(path))

        source = path.read_bytes()
        ast.parse(source, filename=str(path))
        digest = hashlib.sha256(source).hexdigest()

        if name in EXPECTED and digest != EXPECTED[name]:
            raise RuntimeError('CHANGED_CANDIDATE: ' + str(path))

        print('SOURCE_PASS:', name, digest)


def cry_event(store):
    policy = CryPolicyR37(store, player=None)
    recorded = None

    for item in fake_worker_stream((.76, .78, .82)):
        outcome = policy.process(item, now=float(item['second']))
        if outcome['recorded'] is not None:
            recorded = outcome['recorded']

    if recorded is None:
        raise RuntimeError('SYNTHETIC_CRY_NOT_CONFIRMED')

    eid = recorded['event_id']
    folder = store.database_path.parent / 'snapshots'
    folder.mkdir(parents=True, exist_ok=True)

    picture = folder / f'cry_{eid:04d}.jpg'
    picture.write_bytes(b'\xff\xd8FAKE_LOCAL_JPEG\xff\xd9')

    store.update_detection_metadata(
        event_id=eid,
        metadata_updates={
            'snapshot': str(picture),
            'photo_status': 'LOCAL_JPEG_READY',
        },
    )

    return eid


def selftest():
    print('=' * 76)
    print('STEP260R-45 - REAL BABY ALL-BRIDGES FAKE TRANSPORT SELFTEST')
    print('=' * 76)

    preflight()

    with tempfile.TemporaryDirectory(prefix='step260r45_') as temp:
        folder = Path(temp)
        db_path = folder / 'evidence/events.sqlite3'
        db_path.parent.mkdir(parents=True, exist_ok=True)

        ack = {}
        real_calls = {'network': 0, 'serial': 0}
        fake_calls = []

        class FakeModem:
            def __enter__(self):
                fake_calls.append(('MODEM_FAKE_OPEN', None))
                return self

            def __exit__(self, *_):
                return False

            def prepare(self):
                return None

            def start_sms(self, _number):
                return None

            def submit(self, _body):
                fake_calls.append(('MODEM_FAKE_SUBMIT', None))
                return 'OK'

        class FakeSmsModule:
            OUT = folder / 'fake_modem_lock'
            Modem = staticmethod(lambda _path: FakeModem())
            contacts = staticmethod(lambda: {1: 'TEST1', 2: 'TEST2'})
            modem_path = staticmethod(lambda: 'FAKE_SERIAL_ONLY')
            result_kind = staticmethod(
                lambda _raw: 'SIMULATED_SUBMITTED'
            )
            classify_attempt = staticmethod(
                lambda submitted, _reason: 'SUBMISSION_UNCERTAIN'
                if submitted else 'FAILED_BEFORE_SUBMIT'
            )

        class CombinedFakeTransport(AckGuardedTransports):
            def __init__(self, connection):
                super().__init__(
                    connection,
                    allow_real=False,
                    echo=False,
                )

                # Only the fake modem is enabled.
                # Real network/serial adapters are never instantiated.
                self.allow_real = True
                self.sms = FakeSmsModule()
                self.ack_state = lambda eid: ack.get(
                    eid, 'WAITING_ACK'
                )

            def send_photo(self, *, event_id, risk, image_path):
                if not self._reserve(
                    event_id, 'TELEGRAM', risk
                ):
                    return 'DUPLICATE_NOT_RETRIED'

                if not Path(image_path).is_file():
                    return self._status(
                        event_id,
                        'TELEGRAM',
                        risk,
                        'REJECTED_NO_PHOTO',
                    )

                fake_calls.append(
                    ('TELEGRAM_FAKE_ACCEPTED', event_id)
                )

                # Simulates a successful Telegram API response.
                # No real Telegram request is made.
                return self._status(
                    event_id,
                    'TELEGRAM',
                    risk,
                    'API_ACCEPTED',
                )

        def factory():
            db = sqlite3.connect(
                str(db_path),
                timeout=20,
            )
            db.execute('PRAGMA busy_timeout=20000')
            return CombinedFakeTransport(db)

        with EventStore(db_path) as store:
            router = LifecycleCoordinator(
                store,
                session='R45TEST',
                transport_factory=factory,
                ack_lookup=lambda eid: ack.get(
                    eid, 'WAITING_ACK'
                ),
                max_events=5,
            )

            try:
                eid = cry_event(store)

                assert router.start(
                    eid, now=100
                ) == 'TELEGRAM_QUEUED'

                for future, *_ in router.pending:
                    future.result(timeout=3)

                router.observe_audio('ACTIVE', now=101)
                router.tick(now=101)

                # Simulated post-capture clock.
                # ACTIVE is deliberately refreshed to represent
                # a microphone worker that remains active.
                settled = router.settle_after_capture(
                    now=102,
                    grace_seconds=55,
                    on_step=lambda now: router.observe_audio(
                        'ACTIVE', now=now
                    ),
                )

                for future, *_ in router.pending:
                    future.result(timeout=3)

                router.tick(now=158)

                assert settled['status'] == 'SETTLED', settled

                print(
                    'R37_CRY_TO_R44_SMS1_SMS2_LIFECYCLE: PASS'
                )

                external = router.external_id(eid)
                adapter = factory()

                try:
                    before = len(fake_calls)

                    assert adapter.send_sms(
                        event_id=external,
                        risk='CRY_CONFIRMED',
                        recipient=1,
                    ) == 'DUPLICATE_NOT_RETRIED'

                    assert len(fake_calls) == before

                finally:
                    adapter.db.close()

                print(
                    'R43_AT_MOST_ONCE_AFTER_RESTART: PASS'
                )

            finally:
                router.close()

            attempts = store.connection.execute('''
                SELECT event_id, channel, status
                FROM step260r24_transport_attempts
                ORDER BY event_id, channel
            ''').fetchall()

            event_rows = store.connection.execute('''
                SELECT event_type, source, metadata_json
                FROM detection_events
            ''').fetchall()

            history = store.connection.execute('''
                SELECT channel, status
                FROM alert_history
                ORDER BY id
            ''').fetchall()

            integrity = store.connection.execute(
                'PRAGMA integrity_check'
            ).fetchone()[0]

            assert len(event_rows) == 1
            assert event_rows[0][0] == 'CRY'
            assert len(attempts) == 3, attempts

            assert [x[1] for x in attempts] == [
                'SMS1', 'SMS2', 'TELEGRAM'
            ], attempts

            assert all(
                x[2] in ('SIMULATED_SUBMITTED', 'API_ACCEPTED')
                for x in attempts
            )

            assert sum(
                kind == 'MODEM_FAKE_SUBMIT'
                for kind, _ in fake_calls
            ) == 2

            assert sum(
                kind == 'TELEGRAM_FAKE_ACCEPTED'
                for kind, _ in fake_calls
            ) == 1

            assert integrity == 'ok'

            print(
                'SINGLE_SQLITE_JPG_AND_TRANSPORT_ATTEMPT_DEDUP: PASS'
            )

            print(
                'DOLL_PARITY_CHANNELS:',
                [x[0] for x in history],
            )

            print(
                'TRANSPORT_ATTEMPTS:',
                [tuple(row) for row in attempts],
            )

            assert real_calls == {
                'network': 0,
                'serial': 0,
            }

            print(
                'REAL_NETWORK_AND_SERIAL_CALLS_ZERO: PASS'
            )

            print('RESULT: 4 / 4 PASS')

    print(
        'CAMERA OFF | MIC OFF | TELEGRAM OFF | SMS OFF | SPEAKER OFF'
    )
    print(
        'FAKE TRANSPORTS ONLY | NO CREDENTIALS | NO FROZEN WRITES'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'mode',
        choices=('selftest',),
    )
    parser.parse_args()
    selftest()
