#!/usr/bin/env python3
"""R37 REAL BABY candidate: FAST .70 or NORMAL .65, 2/3; no hold.

Maintains CLEAR .55 2/3, 45s cooldown, frozen YAMNet and V31 sources.
Only offline selftest/model-replay or live-dry-run are exposed.
"""

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import sys
import wave

ROOT = Path('/home/pi4')

R28 = ROOT / 'step260r28_candidate/step260r28_final_real_live.py'
R33 = ROOT / 'step260r33_candidate/step260r33_strict_cry_candidate.py'

EXPECTED_R28 = (
    'bc16a2f4ecba1f551048b4b8ad45b016b70150f46853b84276892ab9ca33e101'
)

EXPECTED_R33 = (
    'dabd35c4bff9125c684d1da20d17d13d4e921b76aed285a244aa4304f2cc044a'
)

NEGATIVE = (
    ROOT / 'step260r28_candidate/runs/'
    '20261107_230429_7CF8B7B0/audio.jsonl'
)

WAVS = (
    ROOT / 'yamnet_cry_pipeline_v2/tests/step46_mixed_stream/'
    'mixed_noncry_cry_gap_cry_80s.wav',

    ROOT / 'yamnet_cry_pipeline_v2/tests/step47_cooldown_test/'
    'mixed_second_cry_inside_cooldown_40s.wav',
)


class CryPolicyR37:
    def __init__(self, store, *, player=None, cooldown=45.0):
        self.store = store
        self.player = player
        self.cooldown = float(cooldown)

        self.fast = deque(maxlen=3)
        self.normal = deque(maxlen=3)
        self.clear = deque(maxlen=3)

        self.active = False
        self.last_second = 0
        self.last_now = -math.inf
        self.last_event = -math.inf

    def process(self, item, *, now):
        if not isinstance(item, dict):
            raise ValueError('INVALID_AUDIO_ITEM')

        second = item.get('second')
        p = item.get('p_cry')
        now = float(now)

        if type(second) is not int or second <= self.last_second:
            raise ValueError('NONMONOTONIC_AUDIO_SECOND')

        if (
            not isinstance(p, (int, float))
            or isinstance(p, bool)
            or not math.isfinite(float(p))
            or not 0 <= p <= 1
        ):
            raise ValueError('INVALID_AUDIO_SCORE')

        if not math.isfinite(now) or now < self.last_now:
            raise ValueError('NONMONOTONIC_AUDIO_CLOCK')

        size = item.get('history_size')
        votes = item.get('votes')

        if (
            type(size) is not int
            or not 1 <= size <= 3
            or type(votes) is not int
            or not 0 <= votes <= size
            or type(item.get('confirmed')) is not bool
            or item['confirmed'] != (size >= 2 and votes >= 2)
        ):
            raise ValueError('INCONSISTENT_FROZEN_WORKER')

        if self.last_second and second != self.last_second + 1:
            self.fast.clear()
            self.normal.clear()
            self.clear.clear()
            self.active = False

        self.last_second = second
        self.last_now = now

        self.fast.append(p >= .70)
        self.normal.append(p >= .65)
        self.clear.append(p < .55)

        fast_ready = (
            len(self.fast) >= 2
            and sum(self.fast) >= 2
        )

        normal_ready = (
            len(self.normal) >= 2
            and sum(self.normal) >= 2
        )

        clear_ready = (
            len(self.clear) >= 2
            and sum(self.clear) >= 2
        )

        if self.active and clear_ready:
            self.active = False

        decision = 'NONE'
        recorded = None

        if not self.active and (fast_ready or normal_ready):
            self.active = True

            decision = (
                'FAST' if fast_ready else 'NORMAL'
            )

            if now - self.last_event >= self.cooldown:
                eid = self.store.add_detection_event(
                    event_type='CRY',

                    source=(
                        'REAL_BABY_YAMNET_V2_STEP260R17_SHADOW'
                    ),

                    probability=float(p),

                    threshold=(
                        .70 if decision == 'FAST' else .65
                    ),

                    temporal_rule=(
                        'FAST_2_OF_3'
                        if decision == 'FAST'
                        else 'NORMAL_2_OF_3_NO_HOLD'
                    ),

                    confirmed=True,

                    metadata={
                        'audio_second': second,
                        'raw_p_cry': float(p),

                        'worker_confirmed_053':
                            item['confirmed'],

                        'policy':
                            'STEP260R37_FAST_NORMAL_NO_HOLD_CANDIDATE',

                        'fast_votes':
                            int(sum(self.fast)),

                        'normal_votes':
                            int(sum(self.normal)),

                        'snapshot': None,
                        'shadow_only': True,
                        'telegram_sent': False,
                        'sms_sent': False,
                        'speaker_dry_run': True,
                    },
                )

                self.last_event = now

                if self.player is not None:
                    self.player.play()

                recorded = {
                    'event_id': eid,
                    'type': 'CRY'
                }

        return {
            'audio_second': second,
            'confirmed': self.active,
            'recorded': recorded,

            'policy':
                'STEP260R37_FAST_NORMAL_NO_HOLD_CANDIDATE',

            'decision': decision,
            'p_cry': float(p),
            'fast_votes': int(sum(self.fast)),
            'normal_votes': int(sum(self.normal)),
        }


class MemoryStore:
    def __init__(self):
        self.events = []

    def add_detection_event(self, **kwargs):
        self.events.append(kwargs)
        return len(self.events)


def fake_worker_stream(scores):
    history = deque(maxlen=3)

    for second, p in enumerate(scores, start=1):
        history.append(p >= .53)

        votes = int(sum(history))

        yield {
            'second': second,
            'p_cry': p,
            'history_size': len(history),
            'votes': votes,
            'confirmed': (
                len(history) >= 2
                and votes >= 2
            ),
        }


def test_policy():
    print('=' * 76)
    print('STEP260R-37 - NO-HOLD CRY CANDIDATE SELFTEST')
    print('=' * 76)

    for label, values, expected in (
        (
            'FAST_070_2OF3',
            (.76, .78, .81),
            'FAST_2_OF_3'
        ),
        (
            'NORMAL_065_2OF3',
            (.66, .67, .66),
            'NORMAL_2_OF_3_NO_HOLD'
        ),
    ):
        store = MemoryStore()
        policy = CryPolicyR37(store)

        for item in fake_worker_stream(values):
            policy.process(
                item,
                now=float(item['second'])
            )

        assert len(store.events) == 1
        assert store.events[0]['temporal_rule'] == expected

        print(label + ': PASS')

    store = MemoryStore()
    policy = CryPolicyR37(store)

    scores = (.66, .66, .40, .40, .66, .66)

    for item in fake_worker_stream(scores):
        policy.process(
            item,
            now=float(item['second'])
        )

    assert len(store.events) == 1

    print('CLEAR_AND_COOLDOWN_ONCE: PASS')

    if not NEGATIVE.is_file():
        raise RuntimeError('ACTUAL_NEGATIVE_TRACE_MISSING')

    store = MemoryStore()
    policy = CryPolicyR37(store)

    lines = 0

    for line in NEGATIVE.read_text(
        encoding='utf-8'
    ).splitlines():

        if not line.strip():
            continue

        item = json.loads(line)['input']
        lines += 1

        policy.process(
            item,
            now=float(item['second'])
        )

    assert lines == 28
    assert len(store.events) == 0

    print('ACTUAL_R28_NEGATIVE_28_WINDOWS_ZERO_EVENTS: PASS')

    print('NO CAMERA | NO MIC | NO NETWORK | NO SPEAKER')
    print('NO MODEL CHANGE')


def model_replay():
    import numpy as np

    sys.path.insert(
        0,
        str(ROOT / 'baby_monitor_runtime_v1/runtime')
    )

    from cry_engine import CryEngine

    print('=' * 76)
    print('STEP260R-37 - ACTUAL MIXED WAV TEMPORAL MODEL REPLAY')
    print('=' * 76)

    engine = CryEngine(
        ROOT / 'yamnet_cry_pipeline_v2',
        threads=2,
        threshold=.53
    )

    for path, expected in zip(WAVS, (2, 1)):
        with wave.open(str(path), 'rb') as wav:
            spec = (
                wav.getframerate(),
                wav.getnchannels(),
                wav.getsampwidth(),
                wav.getcomptype()
            )

            if spec != (16000, 1, 2, 'NONE'):
                raise RuntimeError(
                    'UNEXPECTED_WAV_FORMAT ' + str(spec)
                )

            raw = wav.readframes(wav.getnframes())

        values = (
            np.frombuffer(raw, dtype='<i2')
            .astype(np.float32) / 32768.0
        )

        store = MemoryStore()
        policy = CryPolicyR37(store)

        engine.reset()

        for second in range(
            5,
            len(values) // 16000 + 1
        ):
            waveform = values[
                (second - 5) * 16000:
                second * 16000
            ]

            out = engine.infer_window(waveform)
            out['second'] = second

            policy.process(
                out,
                now=float(second)
            )

        found = [
            x['metadata']['audio_second']
            for x in store.events
        ]

        print(
            path.name,
            '| EVENTS:', len(found),
            '| SECONDS:', found
        )

        if len(found) != expected:
            raise AssertionError(
                'EXPECTED_EPISODE_COUNT_MISMATCH'
            )

        print('STREAM_TEMPORAL_RESULT: PASS')

    print('MODEL UNMODIFIED | NO AUDIO I/O | NO EXTERNAL SENDS')


def live_dryrun(seconds, device):
    for path, expected in (
        (R28, EXPECTED_R28),
        (R33, EXPECTED_R33),
    ):
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest()
            != expected
        ):
            raise RuntimeError(
                'FROZEN_CANDIDATE_HASH_CHANGED: ' + str(path)
            )

    sys.path.insert(0, str(R28.parent))

    import step260r28_final_real_live as launcher

    original = launcher.UnifiedParity

    def create_pipeline(*args, **kwargs):
        pipeline = original(*args, **kwargs)

        pipeline.audio = CryPolicyR37(
            pipeline.evidence.store,
            player=pipeline.speaker
        )

        return pipeline

    launcher.UnifiedParity = create_pipeline

    print(
        'CRY | FAST=0.70 (2/3) | '
        'NORMAL=0.65 (2/3) | CLEAR=0.55',
        flush=True
    )

    print(
        'STEP260R-37 | NO HOLD CANDIDATE | '
        'EXTERNAL SENDS HARD OFF',
        flush=True
    )

    sys.argv = [
        str(R28),
        'live',
        '--seconds', str(seconds),
        '--alsa-device', device,
        '--max-events', '3',
        '--alerts', 'dry-run',
        '--speaker', 'dry-run'
    ]

    launcher.main()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=(
            'selftest',
            'model-replay',
            'live-dry-run'
        )
    )

    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--alsa-device', default='plughw:3,0')

    args = parser.parse_args()

    if args.mode == 'selftest':
        test_policy()

    elif args.mode == 'model-replay':
        model_replay()

    else:
        if (
            not 20 <= args.seconds <= 300
            or not args.alsa_device.startswith('plughw:')
        ):
            parser.error(
                'Invalid seconds or ALSA device'
            )

        live_dryrun(
            args.seconds,
            args.alsa_device
        )


if __name__ == '__main__':
    main()
