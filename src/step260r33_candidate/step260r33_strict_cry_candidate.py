#!/usr/bin/env python3
"""R33 optional cry policy overlay for REAL V31; dry-run only.

Never patches R17, R28, DOLL, model weights, or existing journal files.
FAST >=.70 2/3; NORMAL >=.65 2/3 continuously held 5 seconds;
CLEAR <.55 2/3; event cooldown 45 seconds.
"""

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path('/home/pi4')
R28 = ROOT / 'step260r28_candidate/step260r28_final_real_live.py'
EXPECTED_R28_SHA = 'bc16a2f4ecba1f551048b4b8ad45b016b70150f46853b84276892ab9ca33e101'
LIVE_NEGATIVE = (ROOT / 'step260r28_candidate/runs'
                 / '20261107_230429_7CF8B7B0/audio.jsonl')


class StrictCryPolicy:
    """Drop-in `pipeline.audio` adapter; raw worker JSON remains in audio.jsonl."""

    def __init__(self, store, *, player=None, cooldown=45.0):
        self.store = store
        self.player = player
        self.cooldown = float(cooldown)
        self.fast = deque(maxlen=3)
        self.normal = deque(maxlen=3)
        self.clear = deque(maxlen=3)
        self.normal_since = None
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

        if (not isinstance(p, (int, float)) or isinstance(p, bool)
                or not math.isfinite(float(p)) or not 0 <= p <= 1):
            raise ValueError('INVALID_AUDIO_SCORE')

        if not math.isfinite(now) or now < self.last_now:
            raise ValueError('NONMONOTONIC_AUDIO_CLOCK')

        size, votes = item.get('history_size'), item.get('votes')

        if (type(size) is not int or not 1 <= size <= 3
                or type(votes) is not int or not 0 <= votes <= size
                or type(item.get('confirmed')) is not bool
                or item['confirmed'] != (size >= 2 and votes >= 2)):
            raise ValueError('INCONSISTENT_FROZEN_WORKER')

        if self.last_second and second != self.last_second + 1:
            self.fast.clear()
            self.normal.clear()
            self.clear.clear()
            self.normal_since = None
            self.active = False

        self.last_second = second
        self.last_now = now

        self.fast.append(p >= .70)
        self.normal.append(p >= .65)
        self.clear.append(p < .55)

        fast_eligible = len(self.fast) >= 2 and sum(self.fast) >= 2
        normal_eligible = len(self.normal) >= 2 and sum(self.normal) >= 2
        clear_eligible = len(self.clear) >= 2 and sum(self.clear) >= 2

        if normal_eligible:
            if self.normal_since is None:
                self.normal_since = now
        else:
            self.normal_since = None

        normal_held = (
            normal_eligible and self.normal_since is not None
            and now - self.normal_since >= 5.0
        )

        recorded = None
        decision = 'NONE'

        if self.active and clear_eligible:
            self.active = False
            self.normal_since = None

        if not self.active and (fast_eligible or normal_held):
            self.active = True
            decision = 'FAST' if fast_eligible else 'NORMAL'

            if now - self.last_event >= self.cooldown:
                event_id = self.store.add_detection_event(
                    event_type='CRY',
                    source='REAL_BABY_YAMNET_V2_STEP260R17_SHADOW',
                    probability=float(p),
                    threshold=(.70 if decision == 'FAST' else .65),
                    temporal_rule=(
                        'FAST_2_OF_3' if decision == 'FAST'
                        else 'NORMAL_2_OF_3_HOLD_5S'
                    ),
                    confirmed=True,
                    metadata={
                        'audio_second': second,
                        'raw_p_cry': float(p),
                        'worker_confirmed_053': item['confirmed'],
                        'policy': 'STEP260R33_FAST_NORMAL_CANDIDATE',
                        'fast_votes': int(sum(self.fast)),
                        'normal_votes': int(sum(self.normal)),
                        'shadow_only': True,
                        'snapshot': None,
                        'telegram_sent': False,
                        'sms_sent': False,
                        'speaker_dry_run': True,
                    },
                )

                self.last_event = now

                if self.player is not None:
                    self.player.play()

                recorded = {'event_id': event_id, 'type': 'CRY'}

        return {
            'audio_second': second,
            'confirmed': self.active,
            'recorded': recorded,
            'policy': 'STEP260R33_FAST_NORMAL_CANDIDATE',
            'decision': decision,
            'p_cry': float(p),
            'fast_votes': int(sum(self.fast)),
            'normal_votes': int(sum(self.normal)),
            'normal_hold_s': (
                round(now - self.normal_since, 2)
                if self.normal_since is not None else 0.0
            ),
        }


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
            'confirmed': len(history) >= 2 and votes >= 2,
        }


class TestStore:
    def __init__(self):
        self.events = []

    def add_detection_event(self, **kwargs):
        self.events.append(kwargs)
        return len(self.events)


def selftest():
    print('=' * 76)
    print('STEP260R-33 - STRICT CRY CANDIDATE OFFLINE SELFTEST')
    print('=' * 76)

    store = TestStore()
    guard = StrictCryPolicy(store)

    for item in fake_worker_stream((.76, .78, .81)):
        guard.process(item, now=float(item['second']))

    assert len(store.events) == 1
    assert store.events[0]['temporal_rule'] == 'FAST_2_OF_3'
    print('FAST_070_2_OF_3: PASS')

    store = TestStore()
    guard = StrictCryPolicy(store)

    for item in fake_worker_stream((.66,) * 8):
        guard.process(item, now=float(item['second']))

        if item['second'] == 5:
            assert not store.events

    assert len(store.events) == 1
    assert store.events[0]['temporal_rule'] == 'NORMAL_2_OF_3_HOLD_5S'
    print('NORMAL_065_HOLD5: PASS')

    store = TestStore()
    guard = StrictCryPolicy(store)

    for item in fake_worker_stream(
        (.68, .50, .68, .50, .68, .50, .68)
    ):
        guard.process(item, now=float(item['second']))

    assert not store.events
    print('INTERMITTENT_NORMAL_NOT_HELD: PASS')

    if LIVE_NEGATIVE.is_file():
        store = TestStore()
        guard = StrictCryPolicy(store)
        windows = 0

        for line in LIVE_NEGATIVE.read_text(
            encoding='utf-8'
        ).splitlines():
            if not line.strip():
                continue

            item = json.loads(line)['input']
            windows += 1

            guard.process(
                item,
                now=float(item['second'])
            )

        assert windows == 28, windows
        assert not store.events, store.events

        print('ACTUAL_R28_NEGATIVE_28_WINDOWS_NO_EVENT: PASS')

    else:
        print('ACTUAL_R28_NEGATIVE_REPLAY: NOT_AVAILABLE')

    print('CAMERA OFF | MICROPHONE OFF | TELEGRAM OFF | SMS OFF | SPEAKER OFF')
    print('NO TRAINING | NO MODEL CHANGES | LIVE INTEGRATION NOT YET')


def launch_dryrun(seconds, alsa_device):
    if (
        not R28.is_file()
        or hashlib.sha256(R28.read_bytes()).hexdigest() != EXPECTED_R28_SHA
    ):
        raise RuntimeError('REFUSE_UNVERIFIED_R28_SOURCE')

    sys.path.insert(0, str(R28.parent))
    import step260r28_final_real_live as live_module

    original = live_module.UnifiedParity

    def build_strict_pipeline(*args, **kwargs):
        pipeline = original(*args, **kwargs)

        pipeline.audio = StrictCryPolicy(
            pipeline.evidence.store,
            player=pipeline.speaker
        )

        return pipeline

    live_module.UnifiedParity = build_strict_pipeline

    print(
        'CRY | FAST=0.70 (2/3) | '
        'NORMAL=0.65 (2/3 + 5s) | CLEAR=0.55',
        flush=True
    )

    print(
        'STEP260R-33 | STRICT CANDIDATE | '
        'EXTERNAL ALERTS HARD OFF',
        flush=True
    )

    sys.argv = [
        str(R28),
        'live',
        '--seconds', str(seconds),
        '--alsa-device', alsa_device,
        '--max-events', '3',
        '--alerts', 'dry-run',
        '--speaker', 'dry-run'
    ]

    live_module.main()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('selftest', 'live-dry-run')
    )

    parser.add_argument('--seconds', type=int, default=30)
    parser.add_argument('--alsa-device', default='plughw:3,0')

    args = parser.parse_args()

    if args.mode == 'selftest':
        selftest()

    else:
        if not 20 <= args.seconds <= 300:
            parser.error('seconds outside 20..300')

        if not args.alsa_device.startswith('plughw:'):
            parser.error('explicit plughw input required')

        launch_dryrun(args.seconds, args.alsa_device)


if __name__ == '__main__':
    main()
