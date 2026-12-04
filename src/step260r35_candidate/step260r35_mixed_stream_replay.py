#!/usr/bin/env python3
"""STEP260R-35: verify R33 wiring and replay frozen YAMNet on mixed WAVs.

Reads files only. Does not access camera, microphone, network, serial or speaker.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import wave

import numpy as np

ROOT = Path('/home/pi4')

R33 = ROOT / 'step260r33_candidate/step260r33_strict_cry_candidate.py'

EXPECTED_R33 = (
    'dabd35c4bff9125c684d1da20d17d13d4e921b76aed285a244aa4304f2cc044a'
)

R34 = (
    ROOT / 'step260r28_candidate/runs'
    / '20261107_233112_0B73F828/audio.jsonl'
)

WAVS = [
    ROOT / 'yamnet_cry_pipeline_v2/tests/step46_mixed_stream/'
    'mixed_noncry_cry_gap_cry_80s.wav',

    ROOT / 'yamnet_cry_pipeline_v2/tests/step47_cooldown_test/'
    'mixed_second_cry_inside_cooldown_40s.wav',
]

sys.path.insert(0, str(R33.parent))
sys.path.insert(
    0,
    str(ROOT / 'baby_monitor_runtime_v1/runtime')
)

from step260r33_strict_cry_candidate import StrictCryPolicy, TestStore
from cry_engine import CryEngine


def verify_live_wiring():
    if not R34.is_file():
        raise RuntimeError('R34_AUDIO_TRACE_NOT_FOUND')

    policy = Counter()
    rows = 0

    for line in R34.read_text(
        encoding='utf-8'
    ).splitlines():

        if not line.strip():
            continue

        parsed = json.loads(line)
        rows += 1

        tag = (
            parsed.get('result', {})
            .get('audio', {})
            .get('policy')
        )

        policy[tag] += 1

    print('R34_AUDIO_LOG_ROWS:', rows)
    print('R34_POLICY_TAGS:', dict(policy))

    expected = Counter({
        'STEP260R33_FAST_NORMAL_CANDIDATE': 58
    })

    if rows != 58 or policy != expected:
        raise RuntimeError('R33_NOT_PROVEN_ACTIVE_IN_R34')

    print('R33_ACTUALLY_WIRED_IN_LIVE_R34: PASS')


def read_pcm16(path):
    if not path.is_file():
        print('SKIP_MISSING:', path)
        return None

    with wave.open(str(path), 'rb') as wav:
        rate = wav.getframerate()
        channel = wav.getnchannels()
        width = wav.getsampwidth()
        coding = wav.getcomptype()
        length = wav.getnframes()

        print(
            'WAV:', path.name,
            'RATE:', rate,
            'CHANNELS:', channel,
            'BITS:', width * 8,
            'SECONDS:', round(length / rate, 2)
        )

        if (rate, channel, width, coding) != (
            16000, 1, 2, 'NONE'
        ):
            print(
                'SKIP_UNSUPPORTED_WAV_FORMAT '
                '(no conversion attempted)'
            )
            return None

        raw = wav.readframes(length)

    if len(raw) != length * 2:
        raise RuntimeError('TRUNCATED_WAV: ' + str(path))

    return (
        np.frombuffer(raw, dtype='<i2').astype(np.float32)
        / 32768.0
    )


def replay(engine, path):
    print('-' * 78)

    data = read_pcm16(path)

    if data is None:
        return

    seconds = len(data) // 16000

    if seconds < 6:
        print('SKIP_TOO_SHORT_FOR_TEMPORAL_REPLAY')
        return

    engine.reset()

    store = TestStore()
    policy = StrictCryPolicy(store)

    old_started = []

    high53 = 0
    high65 = 0
    high70 = 0

    print('MODEL SCORES AT CONFIRMATION/TRANSITIONS:')

    start = time.monotonic()

    for second in range(5, seconds + 1):
        begin = (second - 5) * 16000
        end = second * 16000

        window = data[begin:end]

        if len(window) != 80000:
            raise RuntimeError('WINDOW_LENGTH_MISMATCH')

        result = engine.infer_window(window)
        result['second'] = second

        p = float(result['p_cry'])

        high53 += int(p >= .53)
        high65 += int(p >= .65)
        high70 += int(p >= .70)

        out = policy.process(
            result,
            now=float(second)
        )

        if result['started']:
            old_started.append(second)

        if (
            result['started']
            or out['recorded'] is not None
        ):
            print(
                f"  second={second:3d} "
                f"p_cry={p:.5f} "
                f"old_053_started={result['started']} "
                f"new_event={out['recorded'] is not None} "
                f"path={out['decision']}"
            )

    print('WINDOWS:', seconds - 4)

    print(
        'ABOVE_053:', high53,
        'ABOVE_065:', high65,
        'ABOVE_070:', high70
    )

    print('OLD_053_2_OF_3_STARTS:', old_started)
    print('R33_EVENTS:', len(store.events))

    for entry in store.events:
        print(
            'R33_EVENT:',
            entry['temporal_rule'],
            'at_second=',
            entry['metadata']['audio_second'],
            'p_cry=',
            round(entry['probability'], 5)
        )

    print(
        'ELAPSED_S:',
        round(time.monotonic() - start, 2)
    )


def main():
    print('=' * 78)
    print('STEP260R-35 - REAL CRY TEMPORAL REPLAY (OFFLINE)')
    print('=' * 78)

    actual = hashlib.sha256(
        R33.read_bytes()
    ).hexdigest()

    if actual != EXPECTED_R33:
        raise RuntimeError('R33_SOURCE_HASH_CHANGED')

    print('R33_SOURCE_HASH: PASS')

    verify_live_wiring()

    engine = CryEngine(
        ROOT / 'yamnet_cry_pipeline_v2',
        threads=2,
        threshold=.53
    )

    print('MODEL_RUNTIME:', engine.runtime_name)

    for path in WAVS:
        replay(engine, path)

    print('=' * 78)
    print(
        'SYNTHETIC/HISTORICAL STREAM TEST ONLY; '
        'NOT REAL BABY ACCURACY PROOF'
    )
    print('NO TRAINING | NO FILE WRITES | CAMERA OFF | MIC OFF')
    print('TELEGRAM OFF | SMS OFF | SPEAKER OFF')
    print('=' * 78)


if __name__ == '__main__':
    main()
