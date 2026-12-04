#!/usr/bin/env python3
"""STEP260R-17: REAL BABY cry-event shadow bridge, no real audio I/O."""

import hashlib
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path('/home/pi4')

sys.path.insert(0, str(ROOT / 'yamnet_cry_pipeline_v2'))
sys.path.insert(0, str(ROOT / 'step260r16_candidate'))

from soothing_audio_player import DryRunSoothingAudioPlayer
from step260r16_evidence_bridge import EvidenceBridge, make_sample


SHA_CHECKS = {
    'yamnet_cry_pipeline_v2/event_store.py':
        'a0b6e1e3dd40be708ab7cf2165362277e35f6f8876a08b89b40f0e0e2de8588a',

    'baby_monitor_runtime_v1/runtime/cry_engine.py':
        'f3d253eb7cfcfa762715742806c2f89fa8c9f427c59bc2a3d2c7ff944ae69b0d',

    'baby_monitor_runtime_v1/runtime/audio_live_worker.py':
        '5174a81231e4750ca153db894b188fb7c2e56694355bec2469c128e7cb849fed',

    'yamnet_cry_pipeline_v2/soothing_audio_player.py':
        'a714246bf6c884a1e059966cf14930c61af32a6b60a6fe84a71a3b34a3e9490d',
}


def preflight():

    print('STEP260R-17 - REAL BABY CRY BRIDGE PREFLIGHT')

    for relative, expected in SHA_CHECKS.items():

        source = ROOT / relative
        digest = hashlib.sha256(source.read_bytes()).hexdigest()

        if digest != expected:
            raise RuntimeError(
                'SOURCE_MISMATCH: ' + str(source)
            )

        print('SOURCE PASS:', relative)

    for name in (
        'yamnet_embedding_frontend_float32.tflite',
        'classifier_v2_dynamic.tflite'
    ):

        path = ROOT / 'yamnet_cry_pipeline_v2' / name

        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(
                'CRY_MODEL_MISSING: ' + str(path)
            )

        print(
            'AUDIO_MODEL PRESENT:',
            name,
            path.stat().st_size
        )

    print(
        'ALSA_DEVICE: NOT_OPENED '
        '(verify separately before live audio)'
    )


class CryBridge:
    """Accept worker JSON and store distinct cry episodes."""

    def __init__(
        self,
        store,
        *,
        cooldown_seconds=45.0,
        player=None
    ):

        self.store = store
        self.cooldown_seconds = float(cooldown_seconds)

        self.player = (
            player
            if player is not None
            else DryRunSoothingAudioPlayer()
        )

        if not isinstance(
            self.player,
            DryRunSoothingAudioPlayer
        ):
            raise RuntimeError(
                'STEP260R-17 permits dry-run speaker only'
            )

        self.last_second = 0
        self.last_now = -math.inf
        self.last_recorded = -math.inf
        self.confirmed = False

    def process(self, item, *, now):

        if not isinstance(item, dict):
            raise ValueError(
                'Audio worker result must be dict'
            )

        now = float(now)

        if not math.isfinite(now) or now < self.last_now:
            raise ValueError(
                'Invalid/nonmonotonic reception time'
            )

        second = item.get('second')
        probability = item.get('p_cry')
        votes = item.get('votes')
        size = item.get('history_size')

        confirmed = item.get('confirmed')
        started = item.get('started')
        cleared = item.get('cleared')

        if type(second) is not int or second <= self.last_second:
            raise ValueError(
                'Repeated/reordered audio window'
            )

        if (
            not isinstance(probability, (int, float))
            or isinstance(probability, bool)
        ):
            raise ValueError('Invalid p_cry type')

        probability = float(probability)

        if (
            not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError('Invalid p_cry range')

        if type(size) is not int or not 1 <= size <= 3:
            raise ValueError('Invalid history size')

        if type(votes) is not int or not 0 <= votes <= size:
            raise ValueError('Invalid votes')

        if any(
            type(x) is not bool
            for x in (confirmed, started, cleared)
        ):
            raise ValueError('Invalid temporal flags')

        expected_confirmed = (
            size >= 2 and votes >= 2
        )

        if (
            confirmed != expected_confirmed
            or (started and not confirmed)
            or (cleared and confirmed)
        ):
            raise ValueError(
                'Impossible 2-of-3 temporal state'
            )

        # Trust local observed transition.
        # Prevent duplicate episodes from repeated started flags.

        episode_start = (
            confirmed and not self.confirmed
        )

        new_episode = (
            episode_start
            and now - self.last_recorded >= self.cooldown_seconds
        )

        recorded = None

        if new_episode:

            event_id = self.store.add_detection_event(
                event_type='CRY',
                source='REAL_BABY_YAMNET_V2_STEP260R17_SHADOW',
                probability=probability,
                threshold=0.53,
                temporal_rule='TWO_OF_THREE_5S_WINDOW_1S_STRIDE',
                confirmed=True,
                metadata={
                    'audio_second': second,
                    'votes': votes,
                    'history_size': size,
                    'snapshot': None,
                    'shadow_only': True,
                    'telegram_sent': False,
                    'sms_sent': False,
                    'speaker_dry_run': True,
                },
            )

            self.last_recorded = now

            # Dry-run only. Does not invoke ALSA/aplay.
            self.player.play()

            recorded = {
                'event_id': event_id,
                'type': 'CRY',
            }

        self.confirmed = confirmed
        self.last_second = second
        self.last_now = now

        return {
            'audio_second': second,
            'confirmed': confirmed,
            'recorded': recorded,
        }


def sample(
    second,
    confirmed,
    *,
    started=False,
    cleared=False,
    votes=1,
    probability=.80
):

    return {
        'second': second,
        'p_cry': probability,
        'confirmed': confirmed,
        'started': started,
        'cleared': cleared,
        'votes': votes,
        'history_size': min(3, second),
    }


def selftest():

    import numpy as np

    print('=' * 75)
    print(
        'STEP260R-17 - SHARED SQLITE + '
        'CRY + SPEAKER DRY-RUN TEST'
    )
    print('=' * 75)

    with tempfile.TemporaryDirectory(
        prefix='step260r17_'
    ) as temp:

        evidence = EvidenceBridge(
            Path(temp) / 'real_baby_evidence'
        )

        try:

            image = np.zeros(
                (64, 64, 3),
                dtype=np.uint8
            )

            initial = evidence.process(
                make_sample(
                    'FACE_COVERED',
                    posture=False
                ),
                image,
                now=0.0
            )

            assert len(initial['recorded']) == 1, (
                'Vision event not stored'
            )

            speaker = DryRunSoothingAudioPlayer()

            cry = CryBridge(
                evidence.store,
                player=speaker
            )

            tests = [
                (
                    'AUDIO_WARMUP',
                    1, False, False, False, 0, 0.0, 0
                ),
                (
                    'ONE_VOTE',
                    2, False, False, False, 1, 1.0, 0
                ),
                (
                    'CRY_START',
                    3, True, True, False, 2, 2.0, 1
                ),
                (
                    'CRY_CONTINUED',
                    4, True, False, False, 3, 3.0, 0
                ),
                (
                    'CRY_CLEARED',
                    5, False, False, True, 1, 4.0, 0
                ),
                (
                    'CRY_COOLDOWN',
                    6, True, True, False, 2, 10.0, 0
                ),
                (
                    'SECOND_CLEAR',
                    7, False, False, True, 1, 11.0, 0
                ),
                (
                    'SECOND_EPISODE',
                    50, True, True, False, 2, 50.0, 1
                ),
            ]

            for (
                label,
                sec,
                conf,
                started,
                cleared,
                votes,
                now,
                expected
            ) in tests:

                item = sample(
                    sec,
                    conf,
                    started=started,
                    cleared=cleared,
                    votes=votes
                )

                output = cry.process(
                    item,
                    now=now
                )

                count = (
                    1
                    if output['recorded'] is not None
                    else 0
                )

                assert count == expected, label

                print(
                    label,
                    '| NEW_CRY_EVENTS=', count,
                    '| PASS'
                )

            try:

                cry.process(
                    sample(49, False),
                    now=51.0
                )

            except ValueError:

                print(
                    'REPLAYED_AUDIO_WINDOW '
                    '| REJECTED | PASS'
                )

            else:

                raise AssertionError(
                    'Replay should have been rejected'
                )

            connection = evidence.store.connection

            events = connection.execute(
                'SELECT event_type '
                'FROM detection_events '
                'ORDER BY id'
            ).fetchall()

            names = [row[0] for row in events]

            alerts = connection.execute(
                'SELECT COUNT(*) FROM alert_history'
            ).fetchone()[0]

            assert names == [
                'FACE_COVERED',
                'CRY',
                'CRY'
            ], names

            assert speaker.play_count == 2
            assert alerts == 0

            print('SHARED_DB_EVENTS:', names)
            print(
                'SPEAKER_DRY_RUN_COUNT:',
                speaker.play_count
            )
            print(
                'TELEGRAM_SMS_HISTORY:',
                alerts
            )
            print('RESULT: 9 / 9 PASS')

        finally:
            evidence.close()


def model_smoke():

    import numpy as np

    sys.path.insert(
        0,
        str(ROOT / 'baby_monitor_runtime_v1/runtime')
    )

    from cry_engine import CryEngine

    engine = CryEngine(
        ROOT / 'yamnet_cry_pipeline_v2',
        threads=2,
        threshold=.53
    )

    # Five seconds of generated digital silence.
    # No microphone or audio device is used.

    result = engine.infer_window(
        np.zeros(80000, dtype=np.float32)
    )

    for key in (
        'p_cry',
        'raw_cry',
        'confirmed',
        'started',
        'cleared',
        'votes',
        'history_size'
    ):

        if key not in result:
            raise RuntimeError(
                'CRY_MODEL_OUTPUT_MISSING: ' + key
            )

    p_cry = result['p_cry']

    if (
        not isinstance(p_cry, (int, float))
        or not math.isfinite(p_cry)
        or not 0 <= p_cry <= 1
    ):
        raise RuntimeError(
            'CRY_MODEL_INVALID_SCORE'
        )

    print('=' * 75)
    print('CRY_MODEL_ZERO_WAVE_SMOKE: PASS')
    print('CRY_RUNTIME:', engine.runtime_name)
    print('P_CRY:', round(p_cry, 6))
    print(
        'MODEL_INFERENCE_ONLY: '
        'no microphone was opened'
    )
    print('=' * 75)


if __name__ == '__main__':

    if (
        len(sys.argv) not in (1, 2)
        or (
            len(sys.argv) == 2
            and sys.argv[1] != '--model-smoke'
        )
    ):
        raise SystemExit(
            'Usage: step260r17_cry_bridge.py '
            '[--model-smoke]'
        )

    preflight()

    if len(sys.argv) == 1:
        selftest()
    else:
        model_smoke()

    print(
        'CAMERA OFF | MICROPHONE OFF | '
        'TELEGRAM OFF | SMS OFF | REAL SPEAKER OFF'
    )
    print(
        'MODEL UNMODIFIED | '
        'LIVE INTEGRATION NOT YET'
    )
