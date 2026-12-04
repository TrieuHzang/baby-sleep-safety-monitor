#!/usr/bin/env python3
"""STEP260R-18: REAL BABY Telegram/ACK/SMS route SHADOW ONLY.

The script has NO network, serial, microphone, camera, or speaker calls.
No DOLL modules are imported. All statuses explicitly say DRY_RUN.
"""

import hashlib
import hmac
import json
import math
import secrets
import sys
import tempfile
from pathlib import Path

ROOT = Path('/home/pi4')
sys.path.insert(0, str(ROOT / 'yamnet_cry_pipeline_v2'))

from event_store import EventStore

STORE_SHA = 'a0b6e1e3dd40be708ab7cf2165362277e35f6f8876a08b89b40f0e0e2de8588a'

SUPPORTED = {
    'CRY',
    'PRONE',
    'FACE_COVERED'
}


def preflight():

    path = ROOT / 'yamnet_cry_pipeline_v2/event_store.py'

    if hashlib.sha256(path.read_bytes()).hexdigest() != STORE_SHA:
        raise RuntimeError('EVENT_STORE_SOURCE_CHANGED')

    for component in (
        ROOT / 'step260r15_candidate/step260r15_vision_adapter.py',
        ROOT / 'step260r16_candidate/step260r16_evidence_bridge.py',
        ROOT / 'step260r17_candidate/step260r17_cry_bridge.py',
    ):
        if not component.is_file():
            raise RuntimeError(
                'REAL_COMPONENT_MISSING: ' + str(component)
            )

    print('REAL_BABY_R15_R16_R17: PRESENT')
    print('SQLITE_EVENT_STORE_SHA: PASS')


class ShadowAlertRouter:

    def __init__(
        self,
        store,
        *,
        test_chat_id=123456,
        ack_seconds=30.0
    ):

        self.store = store
        self.db = store.connection
        self.chat = int(test_chat_id)
        self.ack_seconds = float(ack_seconds)

        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS step260r18_routes (
                event_id INTEGER PRIMARY KEY,
                state TEXT NOT NULL,
                started REAL NOT NULL,
                deadline REAL,
                message_id INTEGER,
                ack_code TEXT NOT NULL,
                ack_at REAL,
                FOREIGN KEY(event_id) REFERENCES detection_events(id)
            );
        ''')

        self.db.commit()

    def _log(
        self,
        event_id,
        channel,
        status,
        recipient
    ):

        self.store.add_alert(
            event_id=event_id,
            channel=channel,
            status=status,
            recipient=recipient,
            message='SIMULATION ONLY: NO EXTERNAL SEND',
        )

    @staticmethod
    def _valid_time(now):

        value = float(now)

        if not math.isfinite(value):
            raise ValueError('Nonfinite alert clock')

        return value

    def _sms(self, event_id, *, level):

        state = (
            'SMS_L1_FALLBACK'
            if level == 1
            else 'SMS_L2_ESCALATION'
        )

        recipient = (
            'caregiver_1'
            if level == 1
            else 'caregiver_2'
        )

        row = self.db.execute(
            'SELECT state FROM step260r18_routes '
            'WHERE event_id=?',
            (event_id,)
        ).fetchone()

        expected = (
            'TG_FAILED'
            if level == 1
            else 'WAIT_ACK'
        )

        if row is None or row[0] != expected:
            return False

        self.db.execute(
            'UPDATE step260r18_routes '
            'SET state=? WHERE event_id=?',
            (state, event_id)
        )

        self.db.commit()

        self._log(
            event_id,
            'SMS',
            'DRY_RUN_' + state,
            recipient
        )

        return True

    def start(
        self,
        event_id,
        *,
        now,
        telegram_api_ok
    ):

        if type(telegram_api_ok) is not bool:
            raise ValueError(
                'telegram_api_ok must be synthetic boolean'
            )

        row = self.db.execute(
            'SELECT event_type, confirmed, metadata_json '
            'FROM detection_events WHERE id=?',
            (event_id,)
        ).fetchone()

        if (
            row is None
            or row[0] not in SUPPORTED
            or row[1] != 1
        ):
            raise ValueError(
                'Unsupported/unconfirmed risk event'
            )

        metadata = json.loads(row[2] or '{}')

        if metadata.get('shadow_only') is not True:
            raise ValueError(
                'Refusing non-shadow event'
            )

        if self.db.execute(
            'SELECT 1 FROM step260r18_routes '
            'WHERE event_id=?',
            (event_id,)
        ).fetchone():
            return 'DUPLICATE_IGNORED'

        now = self._valid_time(now)

        code = 'ack:' + secrets.token_hex(12)

        # Synthetic ID. Not a real Telegram message ID.
        message_id = 100000 + event_id

        state = (
            'WAIT_ACK'
            if telegram_api_ok
            else 'TG_FAILED'
        )

        deadline = (
            now + self.ack_seconds
            if telegram_api_ok
            else None
        )

        self.db.execute('''
            INSERT INTO step260r18_routes
            (
                event_id,
                state,
                started,
                deadline,
                message_id,
                ack_code
            )
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            event_id,
            state,
            now,
            deadline,
            message_id,
            code
        ))

        self.db.commit()

        self._log(
            event_id,
            'TELEGRAM',
            (
                'DRY_RUN_API_OK'
                if telegram_api_ok
                else 'DRY_RUN_API_FAILED'
            ),
            'caregiver_1'
        )

        if not telegram_api_ok:
            self._sms(event_id, level=1)

        return state

    def ack(
        self,
        event_id,
        callback,
        *,
        now
    ):

        row = self.db.execute('''
            SELECT
                state,
                deadline,
                message_id,
                ack_code
            FROM step260r18_routes
            WHERE event_id=?
        ''', (event_id,)).fetchone()

        now = self._valid_time(now)

        if not isinstance(callback, dict):
            return False

        if (
            row is None
            or row[0] != 'WAIT_ACK'
            or now >= row[1]
        ):
            return False

        msg = callback.get('message') or {}
        sender = callback.get('from') or {}
        chat = msg.get('chat') or {}

        valid = (
            sender.get('id') == self.chat
            and chat.get('type') == 'private'
            and chat.get('id') == self.chat
            and msg.get('message_id') == row[2]
            and isinstance(callback.get('data'), str)
            and hmac.compare_digest(
                callback['data'],
                row[3]
            )
        )

        if not valid:
            return False

        self.db.execute('''
            UPDATE step260r18_routes
            SET state='ACKED', ack_at=?
            WHERE event_id=?
        ''', (
            now,
            event_id
        ))

        self.db.commit()

        self._log(
            event_id,
            'ACK',
            'DRY_RUN_AUTHENTICATED',
            'caregiver_1'
        )

        return True

    def synthetic_callback(self, event_id):

        row = self.db.execute(
            'SELECT message_id, ack_code '
            'FROM step260r18_routes '
            'WHERE event_id=?',
            (event_id,)
        ).fetchone()

        return {
            'from': {
                'id': self.chat
            },
            'message': {
                'chat': {
                    'id': self.chat,
                    'type': 'private'
                },
                'message_id': row[0]
            },
            'data': row[1]
        }

    def tick(self, *, now):

        now = self._valid_time(now)

        due = self.db.execute('''
            SELECT event_id
            FROM step260r18_routes
            WHERE state='WAIT_ACK'
              AND deadline <= ?
            ORDER BY event_id
        ''', (now,)).fetchall()

        return sum(
            bool(self._sms(row[0], level=2))
            for row in due
        )


def selftest():

    print('=' * 75)
    print(
        'STEP260R-18 - '
        'TELEGRAM/ACK/SMS SHADOW POLICY TEST'
    )
    print('=' * 75)

    with tempfile.TemporaryDirectory(
        prefix='step260r18_'
    ) as temp:

        store = EventStore(
            Path(temp) / 'shadow_alerts.sqlite3'
        )

        try:

            def event(kind):

                return store.add_detection_event(
                    event_type=kind,
                    source='REAL_BABY_TEST',
                    probability=.9,
                    threshold=None,
                    temporal_rule='PRECONFIRMED_UPSTREAM',
                    confirmed=True,
                    metadata={
                        'shadow_only': True
                    },
                )

            acked = event('FACE_COVERED')
            timeout = event('PRONE')
            failed = event('CRY')

            policy = ShadowAlertRouter(store)

            assert (
                policy.start(
                    acked,
                    now=0,
                    telegram_api_ok=True
                )
                == 'WAIT_ACK'
            )

            callback = policy.synthetic_callback(acked)

            bad = dict(callback)
            bad['from'] = {'id': 999}

            assert not policy.ack(
                acked,
                bad,
                now=10
            )

            assert policy.ack(
                acked,
                callback,
                now=15
            )

            assert policy.tick(now=35) == 0

            print('VALID_ACK_CANCELS_SMS: PASS')

            assert (
                policy.start(
                    timeout,
                    now=100,
                    telegram_api_ok=True
                )
                == 'WAIT_ACK'
            )

            assert policy.tick(now=129) == 0

            assert not policy.ack(
                timeout,
                policy.synthetic_callback(timeout),
                now=130
            )

            assert policy.tick(now=130) == 1
            assert policy.tick(now=300) == 0

            print('NO_ACK_30S_SMS_L2_ONCE: PASS')

            assert (
                policy.start(
                    failed,
                    now=200,
                    telegram_api_ok=False
                )
                == 'TG_FAILED'
            )

            assert (
                policy.start(
                    failed,
                    now=210,
                    telegram_api_ok=False
                )
                == 'DUPLICATE_IGNORED'
            )

            print(
                'TELEGRAM_FAILURE_SMS_L1_ONCE: PASS'
            )

            restarted = ShadowAlertRouter(store)

            assert restarted.tick(now=1000) == 0

            assert (
                restarted.start(
                    acked,
                    now=1000,
                    telegram_api_ok=True
                )
                == 'DUPLICATE_IGNORED'
            )

            history = store.connection.execute('''
                SELECT channel, status
                FROM alert_history
                ORDER BY id
            ''').fetchall()

            kinds = [
                row[0]
                for row in history
            ]

            assert kinds.count('TELEGRAM') == 3
            assert kinds.count('ACK') == 1
            assert kinds.count('SMS') == 2
            assert len(history) == 6

            print('RESTART_AND_DEDUP: PASS')
            print('DRY_RUN_HISTORY:', kinds)
            print(
                'REAL_NETWORK_CALLS: 0 | MODEM_CALLS: 0'
            )
            print('RESULT: 4 / 4 PASS')

        finally:
            store.close()


if __name__ == '__main__':

    if len(sys.argv) != 1:
        raise SystemExit(
            'STEP260R-18 takes no arguments'
        )

    preflight()
    selftest()

    print(
        'CAMERA OFF | MICROPHONE OFF | '
        'TELEGRAM OFF | SMS OFF | SPEAKER OFF'
    )
    print(
        'REAL_BABY_SHADOW_ONLY | '
        'LIVE INTEGRATION NOT YET'
    )
