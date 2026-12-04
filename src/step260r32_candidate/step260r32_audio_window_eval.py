#!/usr/bin/env python3
"""STEP260R-32: frozen YAMNet V2, single-window offline evaluation.

No audio recording, camera, speakers, sending, training, or file writes.
Each 5-second file provides exactly one independent classifier score.
"""

from collections import deque
import hashlib
from pathlib import Path
import sys
import time
import wave
import json

import numpy as np

ROOT = Path('/home/pi4')
DATA = (ROOT / 'yamnet_cry_pipeline_v2/tests/unseen_live_eval_v1'
        / 'unseen_live_eval_v1')
MODELS = ROOT / 'yamnet_cry_pipeline_v2'
LIVE = (ROOT / 'step260r28_candidate/runs/20261107_230429_7CF8B7B0'
        / 'audio.jsonl')
THRESHOLDS = (0.53, 0.60, 0.65, 0.70)

sys.path.insert(0, str(ROOT / 'baby_monitor_runtime_v1/runtime'))
from cry_engine import CryEngine


def pcm16_5_seconds(path):
    with wave.open(str(path), 'rb') as wav:
        spec = (wav.getframerate(), wav.getnchannels(),
                wav.getsampwidth(), wav.getcomptype(), wav.getnframes())

        if spec != (16000, 1, 2, 'NONE', 80000):
            raise RuntimeError(
                f'WAV_FORMAT_UNEXPECTED {path.name}: {spec}'
            )

        raw = wav.readframes(80000)

    if len(raw) != 160000:
        raise RuntimeError(f'WAV_TRUNCATED: {path.name}')

    return (
        np.frombuffer(raw, dtype='<i2').astype(np.float32)
        / 32768.0
    )


def starts_by_2of3(items, threshold):
    votes = deque(maxlen=3)
    confirmed = False
    starts = []

    for second, p in items:
        votes.append(p >= threshold)

        current = (
            len(votes) >= 2
            and sum(votes) >= 2
        )

        if current and not confirmed:
            starts.append(second)

        confirmed = current

    return starts


def main():
    print('=' * 78)
    print('STEP260R-32 - FROZEN YAMNET V2 SINGLE-WINDOW THRESHOLD AUDIT')
    print('=' * 78)

    for name in (
        'yamnet_embedding_frontend_float32.tflite',
        'classifier_v2_dynamic.tflite',
    ):
        path = MODELS / name

        if not path.is_file():
            raise RuntimeError('MODEL_MISSING: ' + str(path))

        print(
            'MODEL_SHA256:',
            name,
            hashlib.sha256(path.read_bytes()).hexdigest()
        )

    candidates = []

    for label in ('cry', 'non_cry'):
        files = sorted((DATA / label).glob('*.wav'))

        if len(files) != 10:
            raise RuntimeError(
                f'EXPECTED_TEN_{label.upper()}_FILES; got {len(files)}'
            )

        candidates.extend(
            (label, path) for path in files
        )

    engine = CryEngine(
        MODELS,
        threads=2,
        threshold=0.53
    )

    print('MODEL_RUNTIME:', engine.runtime_name)
    print(
        'SCORING: ONE_5S_WINDOW_PER_FILE; '
        'NO_TEMPORAL_CONFIRMATION'
    )
    print('-' * 78)
    print(
        'FILE                     | TRUTH   |'
        '    P_CRY | .53 | .60 | .65 | .70'
    )
    print('-' * 78)

    outputs = []
    start = time.monotonic()

    for label, path in candidates:
        # Reset state between independent audio files.
        engine.reset()

        waveform = pcm16_5_seconds(path)
        out = engine.infer_window(waveform)

        p = float(out['p_cry'])

        if not (0 <= p <= 1 and np.isfinite(p)):
            raise RuntimeError('INVALID_MODEL_PROBABILITY')

        outputs.append((label, p, path.name))

        verdict = [
            'Y' if p >= threshold else '-'
            for threshold in THRESHOLDS
        ]

        print(
            f'{path.name:24s} | '
            f'{label:7s} | '
            f'{p:8.5f} | '
            + ' | '.join(f'{x:>3s}' for x in verdict),
            flush=True
        )

    print('-' * 78)
    print('CONFUSION_MATRIX_IS_FOR_SINGLE_5S_WINDOWS_ONLY')

    for threshold in THRESHOLDS:
        tp = sum(
            label == 'cry' and p >= threshold
            for label, p, _ in outputs
        )

        fn = sum(
            label == 'cry' and p < threshold
            for label, p, _ in outputs
        )

        fp = sum(
            label == 'non_cry' and p >= threshold
            for label, p, _ in outputs
        )

        tn = sum(
            label == 'non_cry' and p < threshold
            for label, p, _ in outputs
        )

        recall = tp / (tp + fn)
        fpr = fp / (fp + tn)

        print(
            f'THRESHOLD={threshold:.2f} | '
            f'TP={tp:2d} '
            f'FN={fn:2d} '
            f'FP={fp:2d} '
            f'TN={tn:2d} | '
            f'RECALL={recall:.2%} '
            f'FPR={fpr:.2%}'
        )

    print(
        'INFERENCE_ELAPSED_S:',
        round(time.monotonic() - start, 2)
    )

    print('-' * 78)
    print('SEPARATE_LIVE_NEGATIVE_2_OF_3_REPLAY')

    if LIVE.is_file():
        live_scores = []

        for line in LIVE.read_text(
            encoding='utf-8'
        ).splitlines():
            if not line.strip():
                continue

            item = json.loads(line)['input']

            live_scores.append((
                int(item['second']),
                float(item['p_cry'])
            ))

        print('LIVE_NEGATIVE_WINDOWS:', len(live_scores))

        for threshold in THRESHOLDS:
            starts = starts_by_2of3(
                live_scores,
                threshold
            )

            print(
                f'THRESHOLD={threshold:.2f} | '
                f'CONFIRMED_START_SECONDS={starts}'
            )

    else:
        print('LIVE_NEGATIVE_LOG: NOT_FOUND')

    print('=' * 78)
    print(
        'FILE_LABELS: HISTORICAL; '
        'NOT INDEPENDENT FINAL VALIDATION'
    )
    print(
        'NO TRAINING | NO OUTPUT FILES | '
        'CAMERA OFF | MIC OFF'
    )
    print(
        'TELEGRAM OFF | SMS OFF | SPEAKER OFF | '
        'FROZEN MODEL UNMODIFIED'
    )
    print('=' * 78)


if __name__ == '__main__':
    main()
