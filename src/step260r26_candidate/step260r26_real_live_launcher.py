#!/usr/bin/env python3
"""STEP260R-26: REAL BABY full live SHADOW launcher.

Real camera + microphone, frozen V31, R15-R17, R25 event router,
SQLite, JPEG snapshots, optional white noise x8.

Telegram and SMS real transmissions remain disabled.
No DOLL vision/audio model is imported or modified.
"""

import argparse
import array
import collections
from contextlib import contextmanager
import fcntl
import json
import random
import secrets
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path('/home/pi4')

for name in (
    'step260r20_candidate',
    'step260r22_candidate',
    'step260r23_candidate',
    'step260r24_candidate',
    'step260r25_candidate',
    'yamnet_cry_pipeline_v2',
):
    sys.path.insert(
        0,
        str(ROOT / name)
    )

from step260r20_shadow_live import AudioReader

from step260r23_unified_parity import (
    UnifiedParity,
    build_real_vision,
)

from step260r25_live_shadow_wiring import (
    WiredDryRunRouter,
)

from soothing_audio_player import (
    DryRunSoothingAudioPlayer,
)


OUTROOT = (
    ROOT / 'step260r26_candidate/runs'
)

SHARED_LOCK = (
    ROOT
    / 'doll_posture_v9_candidate'
    / 'runs'
    / 'dual_live_camera.lock'
)


class QuietDryRunSpeaker(DryRunSoothingAudioPlayer):

    def play(self):
        self.play_count += 1
        return True


class WhiteNoiseSpeaker:
    """One playback request per confirmed cry event."""

    def __init__(
        self,
        folder,
        *,
        mode='dry-run',
        device='plughw:CARD=CD002AUDIO,DEV=0',
    ):
        if mode not in ('dry-run', 'real'):
            raise ValueError(
                'Unknown speaker mode'
            )

        if (
            not isinstance(device, str)
            or not device.startswith('plughw:')
        ):
            raise ValueError(
                'Explicit plughw speaker device required'
            )

        self.folder = Path(folder)
        self.mode = mode
        self.device = device

        self.gain = 8.0
        self.duration = 12

        self.process = None
        self.play_count = 0

        self.audio_path = (
            self.folder
            / 'white_noise_gain_x8.wav'
        )

    def write_noise(self):
        self.folder.mkdir(
            parents=True,
            exist_ok=True
        )

        rng = random.Random(26026)

        samples = array.array('h')

        for _ in range(
            16000 * self.duration
        ):
            baseline = rng.randint(
                -450,
                450
            )

            value = round(
                baseline * self.gain
            )

            samples.append(
                max(
                    -32768,
                    min(32767, value)
                )
            )

        if sys.byteorder != 'little':
            samples.byteswap()

        with wave.open(
            str(self.audio_path),
            'wb'
        ) as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)

            output.writeframes(
                samples.tobytes()
            )

        return self.audio_path

    def is_playing(self):
        return (
            self.process is not None
            and self.process.poll() is None
        )

    def play_once(self):
        if self.is_playing():
            return False

        self.play_count += 1

        if self.mode == 'dry-run':
            print(
                'SPEAKER  | CRY_CONFIRMED    | '
                'DRY_RUN_ONCE',
                flush=True
            )

            return True

        if not self.audio_path.is_file():
            self.write_noise()

        self.process = subprocess.Popen(
            [
                'aplay',
                '-q',
                '-D',
                self.device,
                str(self.audio_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

        print(
            'SPEAKER  | CRY_CONFIRMED    | '
            'PLAYING_ONCE_X8',
            flush=True
        )

        return True

    def stop(self):
        if not self.is_playing():
            return

        self.process.terminate()

        try:
            self.process.wait(timeout=3)

        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3)


class SpeakerAudioGuard:
    """Ignore audio during playback and microphone recovery."""

    def __init__(self, speaker):
        self.speaker = speaker

        self.was_playing = False
        self.recovery_until = None
        self.fresh_windows = 0

    def accept(self, now):
        if self.speaker.mode == 'dry-run':
            return True

        playing = self.speaker.is_playing()

        if playing:
            self.was_playing = True
            self.recovery_until = None
            self.fresh_windows = 0

            return False

        if self.was_playing:
            self.was_playing = False
            self.recovery_until = now + 5.0
            self.fresh_windows = 0

        if self.recovery_until is not None:

            if now < self.recovery_until:
                return False

            if self.fresh_windows < 3:
                self.fresh_windows += 1
                return False

            self.recovery_until = None

        return True


@contextmanager
def exclusive_camera_lock():
    SHARED_LOCK.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with SHARED_LOCK.open('a+') as lock:
        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )

        except BlockingIOError:
            raise RuntimeError(
                'ANOTHER_DOLL_OR_REAL_'
                'CAMERA_SESSION_RUNNING'
            ) from None

        yield


def preflight(alsa_device):
    from step260r25_live_shadow_wiring import (
        preflight as r25_preflight,
    )

    r25_preflight()

    if not alsa_device.startswith('plughw:'):
        raise ValueError(
            'Use explicit plughw microphone device'
        )

    print(
        'STEP260R-26 LIVE INPUT:',
        alsa_device
    )

    print(
        'TELEGRAM REAL: HARD OFF | '
        'SMS REAL: HARD OFF'
    )


def live(
    seconds,
    alsa_device,
    speaker_mode,
    speaker_device,
    max_events,
):
    import cv2
    from picamera2 import Picamera2

    engine = build_real_vision()

    OUTROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    stamp = time.strftime(
        '%Y%m%d_%H%M%S'
    )

    session = secrets.token_hex(
        4
    ).upper()

    run_dir = OUTROOT / (
        stamp + '_' + session
    )

    run_dir.mkdir(
        parents=False,
        exist_ok=False
    )

    pipeline = UnifiedParity(
        run_dir / 'evidence',
        engine,
        max_events=max_events,
    )

    pipeline.alerts = WiredDryRunRouter(
        pipeline.evidence.store,
        session=session,
        max_events=max_events,
    )

    quiet = QuietDryRunSpeaker()

    pipeline.audio.player = quiet
    pipeline.speaker = quiet

    speaker = WhiteNoiseSpeaker(
        run_dir,
        mode=speaker_mode,
        device=speaker_device,
    )

    guard = SpeakerAudioGuard(
        speaker
    )

    mic = None
    camera = None

    camera_started = False

    frames = 0
    windows = 0
    audio_paused = 0
    baby_eligible = 0

    gate_states = collections.Counter()

    status = 'INCOMPLETE'

    print(
        'LIVE     | REAL BABY | '
        'Telegram=DRY_RUN SMS=DRY_RUN '
        f'speaker=x8({speaker_mode})',
        flush=True
    )

    print(
        'MODELS   | frozen | '
        'Cry YAMNET V2',
        flush=True
    )

    print(
        f'DEBUG    | {run_dir / "frames.jsonl"}',
        flush=True
    )

    try:
        mic = AudioReader(
            alsa_device
        )

        camera = Picamera2()

        camera.configure(
            camera.create_video_configuration(
                main={
                    'size': (1280, 960),
                    'format': 'RGB888',
                },
                buffer_count=3,
                queue=False,
            )
        )

        camera.start()
        camera_started = True

        time.sleep(2)

        start = time.monotonic()

        with (
            run_dir / 'frames.jsonl'
        ).open(
            'w',
            encoding='utf-8'
        ) as video_log, (
            run_dir / 'audio.jsonl'
        ).open(
            'w',
            encoding='utf-8'
        ) as audio_log:

            while (
                time.monotonic() - start
                < seconds
            ):
                mic.check()

                request = camera.capture_request(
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

                result = pipeline.on_frame(
                    frame,
                    now=now
                )

                vision = result['vision']

                gate = (
                    vision['vision']['gate']
                )

                gate_states[
                    gate['state']
                ] += 1

                baby_eligible += int(
                    vision['vision']
                    ['unknown_policy']
                    ['baby_confirmed']
                    is True
                )

                frames += 1

                video_log.write(
                    json.dumps(
                        {
                            'frame': frames,
                            'elapsed_s': round(
                                now - start,
                                3
                            ),
                            'gate': gate,
                            'unified_live_state':
                                vision[
                                    'unified_live_state'
                                ],
                            'cadence':
                                vision.get('cadence'),
                            'matured':
                                result['matured'],
                            'recorded':
                                result['evidence']
                                ['recorded'],
                        },
                        ensure_ascii=False,
                        default=str,
                    ) + '\n'
                )

                video_log.flush()

                for item in mic.drain():
                    now_audio = (
                        time.monotonic()
                    )

                    windows += 1

                    if not guard.accept(
                        now_audio
                    ):
                        audio_paused += 1

                        pipeline.alerts.observe_audio(
                            'UNKNOWN',
                            now=now_audio,
                        )

                        continue

                    outcome = (
                        pipeline.on_cry_window(
                            item,
                            now=now_audio,
                        )
                    )

                    recorded = (
                        outcome['audio']
                        ['recorded']
                    )

                    audio_log.write(
                        json.dumps(
                            {
                                'window': item,
                                'outcome': outcome,
                            },
                            ensure_ascii=False,
                            default=str,
                        ) + '\n'
                    )

                    audio_log.flush()

                    if recorded is not None:
                        speaker.play_once()

                pipeline.alerts.tick(
                    now=time.monotonic()
                )

        status = 'LIVE_SHADOW_COMPLETED'

        if windows == 0:
            status = 'NO_AUDIO_WINDOWS'

        elif frames < 8:
            status = (
                'INCONCLUSIVE_TOO_FEW_FRAMES'
            )

        if mic.bad_lines or mic.dropped:
            status += (
                '_AUDIO_QUEUE_WARNING'
            )

    finally:
        if camera_started:
            try:
                camera.stop()

            except Exception as exc:
                print(
                    'CLEANUP_WARNING: CAMERA_STOP',
                    type(exc).__name__
                )

        if camera is not None:
            camera.close()

        if mic is not None:
            mic.stop()

        speaker.stop()

        db = (
            pipeline.evidence.store.connection
        )

        n_events = db.execute(
            'SELECT COUNT(*) '
            'FROM detection_events'
        ).fetchone()[0]

        n_actions = db.execute(
            'SELECT COUNT(*) '
            'FROM step260r22_actions'
        ).fetchone()[0]

        integrity = db.execute(
            'PRAGMA integrity_check'
        ).fetchone()[0]

        journal = (
            pipeline.evidence.store.database_path
        )

        pipeline.close()

        print(
            f'DONE     | events={n_events} '
            f'actions={n_actions} '
            f'db={integrity}',
            flush=True
        )

        print(
            f'JOURNAL  | {journal}',
            flush=True
        )

        print(
            'STATUS   |',
            status,
            flush=True
        )

        print(
            'FRAMES   |',
            frames,
            'AUDIO_WINDOWS:',
            windows,
            flush=True
        )

        print(
            'GATE     |',
            dict(gate_states),
            'BABY_ELIGIBLE:',
            baby_eligible,
            flush=True
        )

        print(
            'AUDIO    | PAUSED:',
            audio_paused,
            'DROPPED:',
            mic.dropped if mic else 'N/A',
            'BAD:',
            mic.bad_lines if mic else 'N/A',
            flush=True
        )

        print(
            'EXTERNAL SENDS: 0 | '
            'REAL TELEGRAM: OFF | REAL SMS: OFF',
            flush=True
        )


def speaker_selftest():
    with tempfile.TemporaryDirectory(
        prefix='step260r26_'
    ) as temporary:

        device = (
            'plughw:CARD=CD002AUDIO,DEV=0'
        )

        speaker = WhiteNoiseSpeaker(
            temporary,
            mode='dry-run',
            device=device,
        )

        path = speaker.write_noise()

        with wave.open(
            str(path),
            'rb'
        ) as wav:
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getframerate() == 16000

            assert (
                wav.getnframes()
                == 12 * 16000
            )

        assert speaker.play_once()
        assert speaker.play_count == 1

        assert speaker.play_once()
        assert speaker.play_count == 2

        print(
            'WHITE_NOISE_X8_PCM_FORMAT: PASS'
        )

        print(
            'SPEAKER_DRYRUN_TWO_EPISODES: PASS'
        )

        real = WhiteNoiseSpeaker(
            temporary,
            mode='real',
            device=device,
        )

        guard = SpeakerAudioGuard(
            real
        )

        real.is_playing = (
            lambda: True
        )

        assert guard.accept(0) is False

        real.is_playing = (
            lambda: False
        )

        assert guard.accept(1) is False
        assert guard.accept(5) is False
        assert guard.accept(6) is False
        assert guard.accept(7) is False
        assert guard.accept(8) is False
        assert guard.accept(9) is True

        print(
            'SPEAKER_MIC_PAUSE_AND_RECOVERY: PASS'
        )

        print(
            'RESULT: 3 / 3 PASS'
        )

    print(
        'CAMERA OFF | MICROPHONE OFF | '
        'NETWORK OFF | MODEM OFF | SPEAKER OFF'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=(
            'preflight',
            'speaker-selftest',
            'live',
        ),
    )

    parser.add_argument(
        '--seconds',
        type=int,
        default=30,
    )

    parser.add_argument(
        '--alsa-device',
        default='plughw:3,0',
    )

    parser.add_argument(
        '--max-events',
        type=int,
        default=3,
    )

    parser.add_argument(
        '--speaker',
        choices=('dry-run', 'real'),
        default='dry-run',
    )

    parser.add_argument(
        '--speaker-device',
        default='plughw:CARD=CD002AUDIO,DEV=0',
    )

    parser.add_argument(
        '--speaker-volume-checked',
        action='store_true',
    )

    args = parser.parse_args()

    if args.mode == 'speaker-selftest':
        speaker_selftest()

    else:
        preflight(
            args.alsa_device
        )

        if args.mode == 'preflight':
            print(
                'PREFLIGHT_PASS | '
                'DEVICES NOT OPENED'
            )

        else:
            if not 20 <= args.seconds <= 180:
                parser.error(
                    'Live test duration '
                    'must be 20..180 seconds'
                )

            if not 1 <= args.max_events <= 10:
                parser.error(
                    'max-events must be 1..10'
                )

            if (
                args.speaker == 'real'
                and not args.speaker_volume_checked
            ):
                parser.error(
                    'Real speaker requires '
                    '--speaker-volume-checked'
                )

            with exclusive_camera_lock():
                live(
                    args.seconds,
                    args.alsa_device,
                    args.speaker,
                    args.speaker_device,
                    args.max_events,
                )
