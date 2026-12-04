#!/usr/bin/env python3
"""STEP260R-20 REAL BABY V31 camera+microphone SHADOW live candidate.

No Telegram network, no SMS modem, no physical speaker, no training.
Existing frozen modules are imported read-only. Test evidence is isolated.
"""

import argparse
import collections
import json
import os
import queue
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path('/home/pi4')

sys.path.insert(
    0,
    str(ROOT / 'step260r19_candidate')
)

from step260r19_unified_shadow import (
    UnifiedShadow,
    build_real_vision,
    preflight as base_preflight,
)

AUDIO_PY = ROOT / 'baby_monitor_venvs/audio/bin/python'

AUDIO_WORKER = (
    ROOT / 'baby_monitor_runtime_v1/runtime/audio_live_worker.py'
)

MODEL_DIR = ROOT / 'yamnet_cry_pipeline_v2'

OUTPUT = ROOT / 'step260r20_candidate/runs'


def preflight(alsa_device):

    base_preflight()

    if not AUDIO_PY.is_file() or not AUDIO_WORKER.is_file():
        raise RuntimeError(
            'AUDIO_WORKER_OR_VENV_MISSING'
        )

    if not re.fullmatch(
        r'plughw:[0-9]+,[0-9]+',
        alsa_device
    ):
        raise ValueError(
            'Explicit ALSA input required: plughw:CARD,DEVICE'
        )

    print('AUDIO_PYTHON:', AUDIO_PY)
    print('AUDIO_MODEL_DIR:', MODEL_DIR)
    print('ALSA_INPUT_REQUESTED:', alsa_device)
    print('EXTERNAL_ALERT_TRANSPORTS: HARD OFF')


class AudioReader:

    def __init__(self, alsa_device):

        cmd = [
            str(AUDIO_PY),
            '-u',
            str(AUDIO_WORKER),
            '--model-dir',
            str(MODEL_DIR),
            '--alsa-device',
            alsa_device,
        ]

        env = os.environ.copy()

        # Keep vision system packages out of audio environment.
        env.pop('PYTHONPATH', None)

        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )

        self.events = queue.Queue(maxsize=256)
        self.stderr = collections.deque(maxlen=32)
        self.bad_lines = 0
        self.dropped = 0

        threading.Thread(
            target=self._read_stdout,
            daemon=True
        ).start()

        threading.Thread(
            target=self._read_stderr,
            daemon=True
        ).start()

    def _read_stdout(self):

        for line in self.proc.stdout:

            try:
                data = json.loads(line)

                if not isinstance(data, dict):
                    raise ValueError(
                        'worker JSON object expected'
                    )

                try:
                    self.events.put_nowait(data)

                except queue.Full:
                    self.dropped += 1

            except (json.JSONDecodeError, ValueError):
                self.bad_lines += 1

    def _read_stderr(self):

        for line in self.proc.stderr:
            self.stderr.append(
                line.strip()[:300]
            )

    def drain(self):

        items = []

        while True:

            try:
                items.append(
                    self.events.get_nowait()
                )

            except queue.Empty:
                return items

    def check(self):

        code = self.proc.poll()

        if code is not None:
            raise RuntimeError(
                'AUDIO_WORKER_EXITED_'
                + str(code)
                + ' STDERR='
                + ' | '.join(self.stderr)
            )

    def stop(self):

        # Terminate only the process group created for
        # this audio worker, including its arecord child.

        try:
            os.killpg(
                self.proc.pid,
                signal.SIGTERM
            )

        except ProcessLookupError:
            pass

        try:
            self.proc.wait(timeout=4)

        except subprocess.TimeoutExpired:

            try:
                os.killpg(
                    self.proc.pid,
                    signal.SIGKILL
                )

            except ProcessLookupError:
                pass

            self.proc.wait(timeout=4)


def live_run(seconds, scenario, alsa_device):

    import cv2
    from picamera2 import Picamera2

    # Initialize real frozen V31 before opening devices.
    vision = build_real_vision()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    run_path = OUTPUT / (
        time.strftime('%Y%m%d_%H%M%S')
        + '_'
        + secrets.token_hex(3)
        + '_'
        + scenario
    )

    pipeline = UnifiedShadow(
        run_path,
        vision
    )

    audio = None
    cam = None
    started = False

    frame_count = 0
    audio_count = 0
    baby_eligible = 0

    gate_states = collections.Counter()

    status = 'INCOMPLETE'
    start = None

    print(
        'RUN_DIRECTORY:',
        run_path,
        flush=True
    )

    try:

        audio = AudioReader(alsa_device)

        cam = Picamera2()

        cam.configure(
            cam.create_video_configuration(
                main={
                    'size': (1280, 960),
                    'format': 'RGB888'
                },
                buffer_count=3,
                queue=False,
            )
        )

        cam.start()
        started = True

        time.sleep(2)

        start = time.monotonic()

        with (
            run_path / 'frames.jsonl'
        ).open('w', encoding='utf-8') as frames, (
            run_path / 'audio.jsonl'
        ).open('w', encoding='utf-8') as sounds:

            while time.monotonic() - start < seconds:

                audio.check()

                request = cam.capture_request(
                    flush=True
                )

                try:
                    frame = request.make_array(
                        'main'
                    )

                finally:
                    request.release()

                frame = cv2.rotate(
                    frame,
                    cv2.ROTATE_90_CLOCKWISE
                )

                now = time.monotonic()

                outcome = pipeline.on_frame(
                    frame,
                    now=now
                )

                vision_out = outcome['vision']

                gate = vision_out['vision']['gate']

                state = vision_out['unified_live_state']

                gate_states[gate['state']] += 1

                eligible = (
                    vision_out['vision']
                    ['unknown_policy']
                    ['baby_confirmed']
                    is True
                )

                baby_eligible += int(eligible)

                row = {
                    'frame': frame_count,
                    'elapsed_s': round(
                        now - start, 2
                    ),
                    'gate': gate,
                    'unified_live_state': state,
                    'posture_live_state': vision_out.get(
                        'posture_live_state'
                    ),
                    'unknown_reason': (
                        vision_out['vision']
                        ['unknown_policy']
                        ['reason']
                    ),
                    'cadence': vision_out.get(
                        'cadence'
                    ),
                    'processing_ms': vision_out.get(
                        'processing_ms'
                    ),
                    'recorded_events': (
                        outcome['evidence']['recorded']
                    ),
                    'dry_run_routes': outcome['routes'],
                }

                frames.write(
                    json.dumps(
                        row,
                        ensure_ascii=False
                    ) + '\n'
                )

                frames.flush()

                frame_count += 1

                print(
                    'FRAME',
                    frame_count,
                    'GATE',
                    gate['state'],
                    'CONF',
                    round(
                        gate['gated_conf'],
                        4
                    ),
                    'LIVE',
                    state,
                    'EVENTS',
                    len(
                        outcome['evidence']['recorded']
                    ),
                    flush=True
                )

                for item in audio.drain():

                    aout = pipeline.on_cry_window(
                        item,
                        now=time.monotonic()
                    )

                    audio_count += 1

                    sounds.write(
                        json.dumps(
                            {
                                'input': item,
                                'outcome': aout,
                            },
                            ensure_ascii=False
                        ) + '\n'
                    )

                    sounds.flush()

                pipeline.alerts.tick(
                    now=time.monotonic()
                )

                # Adult negative:
                # Stop if the gate confirms a baby target.
                if (
                    scenario == 'adult_negative'
                    and gate['state'] == 'CONFIRMED_BABY'
                    and gate['gated_conf'] >= 0.020
                ):
                    status = (
                        'ADULT_FALSE_POSITIVE_SUSPECTED'
                    )

                    break

        if status == 'INCOMPLETE':

            if audio_count == 0:
                status = 'AUDIO_NO_WINDOWS'

            elif frame_count < 8:
                status = (
                    'INCONCLUSIVE_LESS_THAN_8_FRAMES'
                )

            elif (
                scenario == 'adult_negative'
                and baby_eligible == 0
            ):
                status = (
                    'ADULT_NEGATIVE_GATE_OBSERVED'
                )

            elif (
                scenario == 'baby_positive'
                and baby_eligible > 0
            ):
                status = (
                    'BABY_POSITIVE_GATE_OBSERVED'
                )

            else:
                status = 'BABY_NOT_CONFIRMED'

        if audio.dropped or audio.bad_lines:
            status += '_AUDIO_QUEUE_WARNING'

    finally:

        cleanups = []

        if started:
            cleanups.append((
                'CAMERA_STOP',
                cam.stop
            ))

        if cam is not None:
            cleanups.append((
                'CAMERA_CLOSE',
                cam.close
            ))

        if audio is not None:
            cleanups.append((
                'AUDIO_STOP',
                audio.stop
            ))

        cleanups.append((
            'SQLITE_CLOSE',
            pipeline.close
        ))

        for label, cleanup in cleanups:

            try:
                cleanup()

            except Exception as error:

                print(
                    'CLEANUP_WARNING:',
                    label,
                    type(error).__name__,
                    flush=True
                )

                status = (
                    'CLEANUP_FAILURE_' + label
                )

        print('=' * 75)
        print('STEP260R-20 - SHADOW LIVE SUMMARY')
        print('RUN_DIRECTORY:', run_path)
        print('STATUS:', status)
        print('FRAMES:', frame_count)
        print('AUDIO_WINDOWS:', audio_count)
        print('GATE_STATES:', dict(gate_states))
        print(
            'CURRENT_BABY_ELIGIBLE:',
            baby_eligible
        )
        print(
            'AUDIO_QUEUE_DROPPED:',
            audio.dropped if audio else 'N/A'
        )
        print(
            'AUDIO_BAD_LINES:',
            audio.bad_lines if audio else 'N/A'
        )
        print(
            'TELEGRAM REAL: OFF | '
            'SMS REAL: OFF | '
            'SPEAKER REAL: OFF'
        )
        print(
            'TRAINING: OFF | '
            'FROZEN MODEL MODIFIED: NO'
        )
        print('=' * 75, flush=True)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('preflight', 'live')
    )

    parser.add_argument(
        '--alsa-device',
        default='plughw:3,0'
    )

    parser.add_argument(
        '--seconds',
        type=float,
        default=20.0
    )

    parser.add_argument(
        '--scenario',
        choices=(
            'adult_negative',
            'baby_positive'
        ),
        default='adult_negative'
    )

    args = parser.parse_args()

    if (
        args.mode == 'live'
        and not (10 <= args.seconds <= 60)
    ):
        raise SystemExit(
            'Live duration must be 10..60 seconds'
        )

    preflight(args.alsa_device)

    if args.mode == 'preflight':

        print(
            'PREFLIGHT_PASS: '
            'NO CAMERA OR MICROPHONE OPENED'
        )

    else:

        live_run(
            args.seconds,
            args.scenario,
            args.alsa_device
        )
