#!/usr/bin/env python3
"""STEP260R-24: isolated REAL Telegram/photo/ACK + SIM7600 transport.

Established transport modules are reused read-only.
No DOLL model, vision, or audio runtime is imported.

The command-line interface permits selftest only.
No automatic retries when submission outcome is uncertain.
"""

import argparse
import ast
from datetime import datetime
import fcntl
import hashlib
import importlib.util
from pathlib import Path
import sqlite3
import sys
import tempfile
from zoneinfo import ZoneInfo

ROOT = Path('/home/pi4')

sys.path.insert(
    0,
    str(ROOT / 'step260r22_candidate')
)

from step260r22_parity_router import event_line


DOLL_TRANSPORT = (
    ROOT / 'doll_posture_v9_candidate/runtime'
)

TG_PATH = (
    DOLL_TRANSPORT
    / 'step258c33w_v10_telegram_ack.py'
)

SMS_PATH = (
    DOLL_TRANSPORT
    / 'step258c34g3_sms_real_probe.py'
)

LOCKED_SHA = {
    TG_PATH:
        'd946bb2756bc50daaecfbe7d0b60e9682103c1a9777f141a801024d1ebfa8a38',

    SMS_PATH:
        '603fc63abdeac9f36dba3296a0cb4192e43cadf416b0dfc2b83e120bc2f359fc',
}

EVENT_CODES = {
    'FACE_COVER_RISK': 'FACE_SUSPECTED',
    'POSTURE_RISK': 'POSTURE_SUSPECTED',
    'CRY_CONFIRMED': 'CRY_CONFIRMED',
}

EVENT_TEXT = {
    'FACE_COVER_RISK':
        'AI nghi van khuon mat bi che',

    'POSTURE_RISK':
        'AI nghi van tu the nam sap',

    'CRY_CONFIRMED':
        'AI phat hien tieng khoc',
}


def preflight():
    print('=' * 75)
    print(
        'STEP260R-24 - REAL TELEGRAM/ACK/SIM7600 '
        'INTERFACE PREFLIGHT'
    )
    print('=' * 75)

    for path, expected in LOCKED_SHA.items():
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()

        if actual != expected:
            raise RuntimeError(
                'FROZEN_TRANSPORT_HASH_MISMATCH: '
                + str(path)
            )

        ast.parse(
            data,
            filename=str(path)
        )

        print(
            'FROZEN TRANSPORT PASS:',
            path.name
        )

    for path in (
        ROOT
        / 'step260r22_candidate'
        / 'step260r22_parity_router.py',

        ROOT
        / 'step260r23_candidate'
        / 'step260r23_unified_parity.py',
    ):
        if not path.is_file():
            raise RuntimeError(
                'REAL_CANDIDATE_MISSING: '
                + str(path)
            )

        print(
            'REAL CANDIDATE PRESENT:',
            path.name
        )

    print(
        'CREDENTIALS: NOT READ | '
        'NETWORK: NOT OPENED | '
        'SERIAL: NOT OPENED'
    )


def load_transport(name, path):
    data = path.read_bytes()

    if (
        hashlib.sha256(data).hexdigest()
        != LOCKED_SHA[path]
    ):
        raise RuntimeError(
            'REFUSING_CHANGED_TRANSPORT'
        )

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            'TRANSPORT_IMPORT_FAILED'
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


class RealTransports:
    """Persist transport attempts before any external call.

    allow_real=False is mandatory for the current offline tests.
    A later launcher must explicitly enable real transmission.
    """

    def __init__(
        self,
        db,
        *,
        allow_real=False,
        echo=True,
    ):
        self.db = db
        self.allow_real = (
            allow_real is True
        )
        self.echo = bool(echo)

        self.tg = None
        self.sms = None

        self.token = None
        self.chat = None

        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS
            step260r24_transport_attempts (
                event_id TEXT NOT NULL,
                channel TEXT NOT NULL,
                risk TEXT NOT NULL,
                status TEXT NOT NULL,

                PRIMARY KEY (
                    event_id,
                    channel
                )
            );
        ''')

        self.db.commit()

        if self.allow_real:
            self.tg = load_transport(
                'step260r24_shared_tg',
                TG_PATH
            )

            self.sms = load_transport(
                'step260r24_shared_sms',
                SMS_PATH
            )

            self.token, self.chat = (
                self.tg.credentials(
                    self.tg.CONFIG
                )
            )

    def _reserve(
        self,
        event_id,
        channel,
        risk,
    ):
        valid_id = (
            isinstance(event_id, str)
            and event_id.startswith('REAL-')
            and 5 <= len(event_id) <= 100
            and all(
                c.isalnum()
                or c in '._-'
                for c in event_id
            )
        )

        if not valid_id:
            raise ValueError(
                'REAL_EVENT_ID_REQUIRED'
            )

        if risk not in EVENT_CODES:
            raise ValueError(
                'UNKNOWN_REAL_RISK'
            )

        if channel not in (
            'TELEGRAM',
            'SMS1',
            'SMS2',
        ):
            raise ValueError(
                'UNSUPPORTED_CHANNEL'
            )

        changed = self.db.execute('''
            INSERT OR IGNORE INTO
            step260r24_transport_attempts
            (
                event_id,
                channel,
                risk,
                status
            )
            VALUES (?, ?, ?, 'RESERVED')
        ''', (
            event_id,
            channel,
            risk,
        )).rowcount

        self.db.commit()

        return changed == 1

    def _status(
        self,
        event_id,
        channel,
        risk,
        status,
    ):
        self.db.execute('''
            UPDATE step260r24_transport_attempts
            SET status=?
            WHERE event_id=?
              AND channel=?
        ''', (
            status,
            event_id,
            channel,
        ))

        self.db.commit()

        if self.echo:
            print(
                event_line(
                    channel,
                    risk,
                    status
                ),
                flush=True
            )

        return status

    def send_photo(
        self,
        *,
        event_id,
        risk,
        image_path,
    ):
        if not self._reserve(
            event_id,
            'TELEGRAM',
            risk
        ):
            return 'DUPLICATE_NOT_RETRIED'

        if not self.allow_real:
            return self._status(
                event_id,
                'TELEGRAM',
                risk,
                'DRY_RUN'
            )

        path = Path(image_path)

        if (
            not path.is_file()
            or not 4 <= path.stat().st_size <= 10_000_000
        ):
            return self._status(
                event_id,
                'TELEGRAM',
                risk,
                'REJECTED_NO_PHOTO'
            )

        content = path.read_bytes()

        if not content.startswith(b'\xff\xd8'):
            return self._status(
                event_id,
                'TELEGRAM',
                risk,
                'REJECTED_NOT_JPEG'
            )

        try:
            status = (
                self.tg.send_photo_with_ack(
                    self.token,
                    self.chat,
                    EVENT_CODES[risk],
                    content,
                    event_id
                )
            )

        except Exception:
            status = 'SUBMISSION_UNCERTAIN'

        return self._status(
            event_id,
            'TELEGRAM',
            risk,
            status
        )

    def ack_state(self, event_id):
        if not self.allow_real:
            return 'DRY_RUN_NO_LISTENER'

        try:
            db = sqlite3.connect(
                'file:'
                + str(self.tg.DB)
                + '?mode=ro',
                uri=True,
                timeout=2,
            )

            try:
                row = db.execute(
                    'SELECT status '
                    'FROM events '
                    'WHERE event_id=?',
                    (event_id,)
                ).fetchone()

            finally:
                db.close()

        except (
            sqlite3.Error,
            OSError,
        ):
            return 'UNKNOWN'

        return row[0] if row else 'UNKNOWN'

    @staticmethod
    def sms_body(risk):
        now = datetime.now(
            ZoneInfo(
                'Asia/Ho_Chi_Minh'
            )
        )

        return (
            'CANH BAO GIAM SAT GIAC NGU\n'
            f'Ngay: {now:%d/%m/%Y}\n'
            f'Thoi gian gui: {now:%H:%M:%S}\n'
            f'Su kien: {EVENT_TEXT[risk]}\n'
            'Vui long kiem tra truc tiep '
            'khu vuc giam sat.'
        )

    def send_sms(
        self,
        *,
        event_id,
        risk,
        recipient,
    ):
        if recipient not in (1, 2):
            raise ValueError(
                'SMS_RECIPIENT_MUST_BE_1_OR_2'
            )

        channel = (
            'SMS' + str(recipient)
        )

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
        status = 'FAILED_BEFORE_SUBMIT'

        try:
            contacts = (
                self.sms.contacts()
            )

            path = (
                self.sms.modem_path()
            )

            # Same modem lock as DOLL to prevent
            # concurrent access to SIM7600.
            self.sms.OUT.mkdir(
                parents=True,
                exist_ok=True,
                mode=0o700
            )

            lock_path = (
                self.sms.OUT
                / '.send.lock'
            )

            with lock_path.open('a+') as lock:
                fcntl.flock(
                    lock,
                    fcntl.LOCK_EX | fcntl.LOCK_NB
                )

                with self.sms.Modem(path) as modem:
                    modem.prepare()

                    modem.start_sms(
                        contacts[recipient]
                    )

                    submitted = True

                    raw = modem.submit(
                        self.sms_body(risk)
                    )

                    status = (
                        self.sms.result_kind(raw)
                    )

                    if status == 'UNKNOWN':
                        status = (
                            'SUBMISSION_UNCERTAIN'
                        )

        except BlockingIOError:
            status = (
                'PORT_BUSY_NOT_RETRIED'
            )

        except Exception as exc:
            status = (
                self.sms.classify_attempt(
                    submitted,
                    str(exc)
                )
            )

        return self._status(
            event_id,
            channel,
            risk,
            status
        )


def selftest():
    print('=' * 75)
    print(
        'STEP260R-24 - REAL TRANSPORT OFFLINE SELFTEST'
    )
    print('=' * 75)

    with tempfile.TemporaryDirectory(
        prefix='step260r24_'
    ) as temporary:

        db = sqlite3.connect(
            str(
                Path(temporary)
                / 'attempts.sqlite3'
            )
        )

        try:
            adapter = RealTransports(
                db,
                allow_real=False
            )

            event_id = (
                'REAL-TEST-001'
            )

            # TEST 1: Telegram deduplication.
            assert adapter.send_photo(
                event_id=event_id,
                risk='FACE_COVER_RISK',
                image_path='UNUSED',
            ) == 'DRY_RUN'

            assert adapter.send_photo(
                event_id=event_id,
                risk='FACE_COVER_RISK',
                image_path='UNUSED',
            ) == 'DUPLICATE_NOT_RETRIED'

            print(
                'TELEGRAM_ONCE_PER_EVENT: PASS'
            )

            # TEST 2: No live listener.
            assert adapter.ack_state(
                event_id
            ) == 'DRY_RUN_NO_LISTENER'

            print(
                'ACK_NO_LISTENER_OR_NETWORK: PASS'
            )

            # TEST 3: SMS1 and SMS2 independent.
            assert adapter.send_sms(
                event_id=event_id,
                risk='FACE_COVER_RISK',
                recipient=1,
            ) == 'DRY_RUN'

            assert adapter.send_sms(
                event_id=event_id,
                risk='FACE_COVER_RISK',
                recipient=1,
            ) == 'DUPLICATE_NOT_RETRIED'

            assert adapter.send_sms(
                event_id=event_id,
                risk='FACE_COVER_RISK',
                recipient=2,
            ) == 'DRY_RUN'

            print(
                'SMS1_SMS2_DEDUP_SEPARATE: PASS'
            )

            # TEST 4: Restart cannot resubmit.
            restored = RealTransports(
                db,
                allow_real=False,
                echo=False,
            )

            assert restored.send_sms(
                event_id=event_id,
                risk='FACE_COVER_RISK',
                recipient=2,
            ) == 'DUPLICATE_NOT_RETRIED'

            print(
                'RESTART_NO_RESUBMISSION: PASS'
            )

            # TEST 5: Refuse DOLL event IDs.
            try:
                adapter.send_sms(
                    event_id='DOLL-1',
                    risk='CRY_CONFIRMED',
                    recipient=1,
                )

            except ValueError:
                print(
                    'REFUSE_DOLL_EVENT_ID: PASS'
                )

            else:
                raise AssertionError(
                    'DOLL event ID must be rejected'
                )

            count = db.execute('''
                SELECT COUNT(*)
                FROM step260r24_transport_attempts
            ''').fetchone()[0]

            assert count == 3

            print(
                'TRANSPORT_ATTEMPT_ROWS:',
                count
            )

            print(
                'RESULT: 5 / 5 PASS'
            )

        finally:
            db.close()

    print(
        'CAMERA OFF | MICROPHONE OFF | '
        'TELEGRAM OFF | SMS OFF | SPEAKER OFF'
    )

    print(
        'NO CREDENTIALS READ | NO NETWORK | '
        'NO MODEM | NO DOLL MODEL IMPORT'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('selftest',)
    )

    args = parser.parse_args()

    preflight()
    selftest()
