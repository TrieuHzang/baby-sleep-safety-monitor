#!/usr/bin/env python3
"""STEP260R-43: ACK-aware SIM7600 candidate, offline selftest only.

Extends R24 without modifying frozen DOLL/REAL sources.
Never automatically retries a reserved recipient/channel.
No command-line mode can send a real Telegram or SMS.
"""

import argparse
import fcntl
import hashlib
from pathlib import Path
import sqlite3
import sys
import tempfile

ROOT = Path('/home/pi4')

R24 = ROOT / 'step260r24_candidate/step260r24_real_transports.py'
R27 = ROOT / 'step260r27_candidate/step260r27_delivery_coordinator.py'

EXPECTED = {
    R24:
        '50e457a7d4aef7259df737c9335d0c1e241302d8afd6aff66a7996bb4d31ef8e',

    R27:
        '553518e0fdf1da44b8489fb9a12f21be9dac8ad3ff9d66ef088e75301d6053fc',
}

sys.path.insert(0, str(R24.parent))

from step260r24_real_transports import RealTransports


class AckGuardedTransports(RealTransports):
    """Recheck verified ACK throughout modem setup."""

    def _ack_block(self, event_id, stage):
        try:
            state = self.ack_state(event_id)
        except Exception:
            return 'ACK_LOOKUP_ERROR_NO_SEND_' + stage

        if state == 'ACKNOWLEDGED':
            return 'ACK_CANCELLED_' + stage

        if state == 'UNKNOWN':
            return 'ACK_UNKNOWN_NO_SEND_' + stage

        return None

    def send_sms(self, *, event_id, risk, recipient):
        if recipient not in (1, 2):
            raise ValueError('SMS_RECIPIENT_MUST_BE_1_OR_2')

        channel = 'SMS' + str(recipient)

        if not self._reserve(
            event_id,
            channel,
            risk
        ):
            return 'DUPLICATE_NOT_RETRIED'

        if not self.allow_real:
            return self._status(
                event_id,
                channel,
                risk,
                'DRY_RUN'
            )

        submitted = False

        status = self._ack_block(
            event_id,
            'INITIAL'
        )

        if status is not None:
            return self._status(
                event_id,
                channel,
                risk,
                status
            )

        try:
            contacts = self.sms.contacts()
            path = self.sms.modem_path()

            self.sms.OUT.mkdir(
                parents=True,
                exist_ok=True,
                mode=0o700
            )

            lock_path = self.sms.OUT / '.send.lock'

            with lock_path.open('a+') as lock:
                fcntl.flock(
                    lock,
                    fcntl.LOCK_EX | fcntl.LOCK_NB
                )

                status = self._ack_block(
                    event_id,
                    'PORT_LOCKED'
                )

                if status is None:
                    with self.sms.Modem(path) as modem:
                        modem.prepare()

                        status = self._ack_block(
                            event_id,
                            'PREPARED'
                        )

                        if status is None:
                            modem.start_sms(
                                contacts[recipient]
                            )

                            status = self._ack_block(
                                event_id,
                                'PROMPT_READY'
                            )

                            if status is None:
                                submitted = True

                                raw = modem.submit(
                                    self.sms_body(risk)
                                )

                                status = self.sms.result_kind(
                                    raw
                                )

                                if status == 'UNKNOWN':
                                    status = 'SUBMISSION_UNCERTAIN'

        except BlockingIOError:
            status = 'PORT_BUSY_NOT_RETRIED'

        except Exception as exc:
            status = self.sms.classify_attempt(
                submitted,
                str(exc)
            )

        return self._status(
            event_id,
            channel,
            risk,
            status
        )


class GuardedFactory:
    """R27-compatible factory; not wired to live launcher yet."""

    def __init__(self, database_path):
        self.database_path = Path(database_path)

    def __call__(self):
        db = sqlite3.connect(
            str(self.database_path),
            timeout=20
        )

        db.execute('PRAGMA busy_timeout=20000')

        try:
            return AckGuardedTransports(
                db,
                allow_real=True,
                echo=False
            )
        except Exception:
            db.close()
            raise


def source_preflight():
    for path, expected in EXPECTED.items():
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest()
            != expected
        ):
            raise RuntimeError(
                'FROZEN_SOURCE_HASH_MISMATCH: ' + str(path)
            )

        print('SOURCE_SHA: PASS', path.name)


def selftest():
    print('=' * 76)
    print('STEP260R-43 - ACK / SIM7600 RACE GUARD OFFLINE SELFTEST')
    print('=' * 76)

    source_preflight()

    with tempfile.TemporaryDirectory(
        prefix='step260r43_'
    ) as temp:

        folder = Path(temp)

        db = sqlite3.connect(
            str(folder / 'actions.sqlite3')
        )

        try:
            adapter = AckGuardedTransports(
                db,
                allow_real=False,
                echo=False
            )

            state = {'value': 'WAITING_ACK'}

            calls = {
                'open': 0,
                'prepare': 0,
                'start': 0,
                'submit': 0
            }

            class FakeModem:
                def __enter__(self):
                    calls['open'] += 1
                    return self

                def __exit__(self, *_):
                    return False

                def prepare(self):
                    calls['prepare'] += 1

                    if scenario == 'ACK_DURING_PREPARE':
                        state['value'] = 'ACKNOWLEDGED'

                def start_sms(self, _):
                    calls['start'] += 1

                    if scenario == 'ACK_DURING_PROMPT':
                        state['value'] = 'ACKNOWLEDGED'

                def submit(self, _):
                    calls['submit'] += 1

                    if scenario == 'UNCERTAIN':
                        raise TimeoutError(
                            'MODEM_RESPONSE_TIMEOUT'
                        )

                    return 'OK'

            class FakeSMS:
                OUT = folder / 'fake_sms'

                Modem = staticmethod(
                    lambda _: FakeModem()
                )

                contacts = staticmethod(
                    lambda: {
                        1: 'TEST_1',
                        2: 'TEST_2'
                    }
                )

                modem_path = staticmethod(
                    lambda: 'FAKE_PORT'
                )

                result_kind = staticmethod(
                    lambda _: 'SUBMITTED'
                )

                classify_attempt = staticmethod(
                    lambda submitted, _:
                    'SUBMISSION_UNCERTAIN'
                    if submitted
                    else 'FAILED_BEFORE_SUBMIT'
                )

            # Fake modules only; never loads real modem credentials.
            adapter.allow_real = True
            adapter.sms = FakeSMS()

            adapter.ack_state = (
                lambda _: state['value']
            )

            cases = [
                ('ACK_BEFORE_OPEN', 'ACKNOWLEDGED', 0),
                ('ACK_DURING_PREPARE', 'WAITING_ACK', 0),
                ('ACK_DURING_PROMPT', 'WAITING_ACK', 0),
                ('ACK_UNKNOWN', 'UNKNOWN', 0),
                ('NO_ACK_SUBMIT_ONCE', 'WAITING_ACK', 1),
                ('UNCERTAIN', 'WAITING_ACK', 1),
            ]

            for index, (
                case,
                initial,
                expected_submits
            ) in enumerate(cases, 1):

                scenario = case
                state['value'] = initial

                before = calls['submit']

                eid = (
                    f'REAL-R43TEST-E{index:06d}'
                )

                result = adapter.send_sms(
                    event_id=eid,
                    risk='CRY_CONFIRMED',
                    recipient=1
                )

                assert (
                    calls['submit'] - before
                    == expected_submits
                ), (case, result)

                if case.startswith('ACK_'):
                    assert result.startswith(
                        'ACK_'
                    ), (case, result)

                if case == 'UNCERTAIN':
                    assert result == (
                        'SUBMISSION_UNCERTAIN'
                    )

                duplicate = adapter.send_sms(
                    event_id=eid,
                    risk='CRY_CONFIRMED',
                    recipient=1
                )

                assert duplicate == (
                    'DUPLICATE_NOT_RETRIED'
                )

                print(
                    f'{case}: PASS | RESULT={result}'
                )

            rows = db.execute("""
                SELECT COUNT(*)
                FROM step260r24_transport_attempts
            """).fetchone()[0]

            assert rows == len(cases)

            print('RESERVED_CHANNEL_ROWS:', rows)
            print('RESULT: 6 / 6 PASS')

        finally:
            db.close()

    print(
        'FAKE MODEM ONLY | CAMERA OFF | MIC OFF | '
        'TELEGRAM OFF | SMS OFF'
    )
    print(
        'NO CREDENTIALS | NO SERIAL | NO NETWORK | '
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
