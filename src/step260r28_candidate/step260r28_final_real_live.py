#!/usr/bin/env python3
"""STEP260R-28 FINAL REAL BABY live integration candidate.

Default: DRY_RUN.

Real Telegram + SMS requires explicit confirmation.
Physical speaker requires a separate explicit confirmation.

Frozen REAL models remain unchanged.
DOLL AI components are not imported.
"""

import argparse
import collections
import fcntl
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/pi4')

for directory in (
    'step260r20_candidate',
    'step260r23_candidate',
    'step260r24_candidate',
    'step260r25_candidate',
    'step260r26_candidate',
    'step260r27_candidate',
):
    sys.path.insert(
        0,
        str(ROOT / directory)
    )

from step260r20_shadow_live import AudioReader

from step260r23_unified_parity import (
    UnifiedParity,
    build_real_vision,
)

from step260r24_real_transports import (
    RealTransports,
)

from step260r25_live_shadow_wiring import (
    WiredDryRunRouter,
    preflight as real_preflight,
)

from step260r26_real_live_launcher import (
    WhiteNoiseSpeaker,
    SpeakerAudioGuard,
    QuietDryRunSpeaker,
    exclusive_camera_lock,
)

from step260r27_delivery_coordinator import (
    DeliveryCoordinator,
    ModemAndTelegramFactory,
)


RUNS = (
    ROOT / 'step260r28_candidate/runs'
)


def listener_running(tg):
    connection = tg.connection()
    connection.close()

    with tg.LOCK.open('a+') as lock:

        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )

        except BlockingIOError:
            return True

        else:
            fcntl.flock(
                lock,
                fcntl.LOCK_UN
            )

            return False


def ensure_listener(tg, folder):

    if listener_running(tg):
        print(
            'TELEGRAM ACK LISTENER: READY',
            flush=True
        )

        return

    path = (
        Path(folder)
        / 'ack_listener_console.log'
    )

    with path.open(
        'a',
        encoding='utf-8'
    ) as sink:

        subprocess.Popen(
            [
                sys.executable,
                '-u',
                str(tg.__file__),
                'listen',
            ],
            cwd=str(tg.ROOT),
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    for _ in range(40):
        time.sleep(0.25)

        if listener_running(tg):
            print(
                'TELEGRAM ACK LISTENER: STARTED',
                flush=True
            )

            return

    raise RuntimeError(
        'TELEGRAM_ACK_LISTENER_START_FAILED'
    )


def create_router(
    store,
    run_dir,
    *,
    alerts_mode,
    session,
    max_events,
):
    if alerts_mode == 'dry-run':

        return WiredDryRunRouter(
            store,
            session=session,
            max_events=max_events,
        )

    # Explicit REAL mode only.
    # Load configured recipients before opening camera/mic.
    reader = RealTransports(
        store.connection,
        allow_real=True,
        echo=False,
    )

    reader.tg.preflight(
        reader.token,
        reader.chat,
    )

    reader.sms.contacts()
    reader.sms.modem_path()

    ensure_listener(
        reader.tg,
        run_dir,
    )

    return DeliveryCoordinator(
        store,
        session=session,
        transport_factory=(
            ModemAndTelegramFactory(
                store.database_path
            )
        ),
        ack_lookup=reader.ack_state,
        max_events=max_events,
    )


def run_live(args):
    import cv2
    from picamera2 import Picamera2

    engine = build_real_vision()

    RUNS.mkdir(
        parents=True,
        exist_ok=True,
    )

    session = secrets.token_hex(
        4
    ).upper()

    name = (
        time.strftime('%Y%m%d_%H%M%S')
        + '_'
        + session
    )

    folder = RUNS / name

    folder.mkdir(
        parents=False,
        exist_ok=False,
    )

    pipeline = UnifiedParity(
        folder / 'evidence',
        engine,
        max_events=args.max_events,
    )

    silent = QuietDryRunSpeaker()

    pipeline.speaker = silent
    pipeline.audio.player = silent

    speaker = WhiteNoiseSpeaker(
        folder,
        mode=args.speaker,
        device=args.speaker_device,
    )

    guard = SpeakerAudioGuard(
        speaker
    )

    camera = None
    mic = None

    camera_started = False

    frames = 0
    windows = 0
    suppressed = 0
    eligible = 0

    gate_counter = collections.Counter()

    status = 'INCOMPLETE'

    alert_label = (
        'REAL'
        if args.alerts == 'real'
        else 'DRY_RUN'
    )

    sms_label = (
        'FALLBACK'
        if args.alerts == 'real'
        else 'DRY_RUN'
    )

    print(
        'LIVE     | REAL BABY | '
        f'Telegram={alert_label} '
        f'SMS={sms_label} '
        f'speaker=x8({args.speaker})',
        flush=True
    )

    print(
        'MODELS   | frozen | Cry YAMNET V2',
        flush=True
    )

    print(
        f'DEBUG    | {folder / "frames.jsonl"}',
        flush=True
    )

    try:
        pipeline.alerts = create_router(
            pipeline.evidence.store,
            folder,
            alerts_mode=args.alerts,
            session=session,
            max_events=args.max_events,
        )

        mic = AudioReader(
            args.alsa_device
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
            folder / 'frames.jsonl'
        ).open(
            'w',
            encoding='utf-8'
        ) as frame_log, (
            folder / 'audio.jsonl'
        ).open(
            'w',
            encoding='utf-8'
        ) as audio_log:

            while (
                time.monotonic() - start
                < args.seconds
            ):
                mic.check()

                request = (
                    camera.capture_request(
                        flush=True
                    )
                )

                try:
                    frame = request.make_array(
                        'main'
                    )

                finally:
                    request.release()

                frame = cv2.rotate(
                    frame,
                    cv2.ROTATE_90_CLOCKWISE,
                )

                now = time.monotonic()

                outcome = pipeline.on_frame(
                    frame,
                    now=now,
                )

                vision = outcome['vision']

                gate = (
                    vision['vision']['gate']
                )

                frames += 1

                gate_counter[
                    gate['state']
                ] += 1

                eligible += int(
                    vision['vision']
                    ['unknown_policy']
                    ['baby_confirmed']
                    is True
                )

                frame_log.write(
                    json.dumps(
                        {
                            'frame': frames,
                            'elapsed_s': round(
                                now - start,
                                2
                            ),
                            'gate': gate,
                            'state':
                                vision[
                                    'unified_live_state'
                                ],
                            'cadence':
                                vision.get('cadence'),
                            'evidence':
                                outcome['evidence']
                                ['recorded'],
                        },
                        ensure_ascii=False,
                        default=str,
                    ) + '\n'
                )

                frame_log.flush()

                for item in mic.drain():
                    received = time.monotonic()

                    windows += 1

                    if not guard.accept(
                        received
                    ):
                        suppressed += 1

                        pipeline.alerts.observe_audio(
                            'UNKNOWN',
                            now=received,
                        )

                        continue

                    audio = (
                        pipeline.on_cry_window(
                            item,
                            now=received,
                        )
                    )

                    audio_log.write(
                        json.dumps(
                            {
                                'input': item,
                                'result': audio,
                            },
                            ensure_ascii=False,
                            default=str,
                        ) + '\n'
                    )

                    audio_log.flush()

                    if (
                        audio['audio']['recorded']
                        is not None
                    ):
                        speaker.play_once()

                pipeline.alerts.tick(
                    now=time.monotonic()
                )

        status = 'LIVE_COMPLETED'

        if windows == 0:
            status = 'NO_AUDIO_WINDOWS'

        elif frames < 8:
            status = (
                'INCONCLUSIVE_TOO_FEW_FRAMES'
            )

        if mic.dropped or mic.bad_lines:
            status += (
                '_AUDIO_QUEUE_WARNING'
            )

    finally:

        if camera_started:
            try:
                camera.stop()

            except Exception:
                print(
                    'CLEANUP_WARNING: CAMERA_STOP',
                    flush=True
                )

        if camera is not None:
            camera.close()

        if mic is not None:
            mic.stop()

        speaker.stop()

        if (
            pipeline.alerts is not None
            and callable(
                getattr(
                    pipeline.alerts,
                    'close',
                    None
                )
            )
        ):
            pipeline.alerts.close()

        db = (
            pipeline.evidence.store.connection
        )

        event_count = db.execute(
            'SELECT COUNT(*) '
            'FROM detection_events'
        ).fetchone()[0]

        route_table = (
            'step260r27_actions'
            if args.alerts == 'real'
            else 'step260r22_actions'
        )

        exists = db.execute(
            'SELECT 1 FROM sqlite_master '
            'WHERE type=? AND name=?',
            (
                'table',
                route_table,
            )
        ).fetchone()

        action_count = (
            db.execute(
                'SELECT COUNT(*) '
                'FROM ' + route_table
            ).fetchone()[0]
            if exists
            else 0
        )

        integrity = db.execute(
            'PRAGMA integrity_check'
        ).fetchone()[0]

        journal = (
            pipeline.evidence.store.database_path
        )

        transport_table_exists = db.execute(
            'SELECT 1 FROM sqlite_master '
            'WHERE type=? AND name=?',
            (
                'table',
                'step260r24_transport_attempts',
            )
        ).fetchone()

        transport_attempts = (
            db.execute(
                'SELECT COUNT(*) '
                'FROM step260r24_transport_attempts'
            ).fetchone()[0]
            if transport_table_exists
            else 0
        )

        pipeline.close()

        print(
            f'DONE     | events={event_count} '
            f'actions={action_count} '
            f'db={integrity}',
            flush=True
        )

        print(
            f'JOURNAL  | {journal}',
            flush=True
        )

        print(
            f'STATUS   | {status}',
            flush=True
        )

        print(
            f'FRAMES   | {frames} '
            f'AUDIO_WINDOWS: {windows}',
            flush=True
        )

        print(
            f'GATE     | {dict(gate_counter)} '
            f'BABY_ELIGIBLE: {eligible}',
            flush=True
        )

        dropped = (
            mic.dropped
            if mic else 'N/A'
        )

        bad = (
            mic.bad_lines
            if mic else 'N/A'
        )

        print(
            f'AUDIO    | PAUSED: {suppressed} '
            f'DROPPED: {dropped} BAD: {bad}',
            flush=True
        )

        print(
            f'TRANSPORT_ATTEMPTS: {transport_attempts} '
            f'| MODE: {args.alerts}',
            flush=True
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'mode',
        choices=('preflight', 'live'),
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
        '--alerts',
        choices=('dry-run', 'real'),
        default='dry-run',
    )

    parser.add_argument(
        '--confirm-real-messages',
        action='store_true',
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

    if (
        args.alerts == 'real'
        and not args.confirm_real_messages
    ):
        parser.error(
            'Real Telegram/SMS requires '
            '--confirm-real-messages'
        )

    if (
        args.speaker == 'real'
        and not args.speaker_volume_checked
    ):
        parser.error(
            'Real speaker requires '
            '--speaker-volume-checked'
        )

    if not (
        20 <= args.seconds <= 300
        and 1 <= args.max_events <= 10
    ):
        parser.error(
            'Invalid seconds or max-events'
        )

    if not args.alsa_device.startswith(
        'plughw:'
    ):
        parser.error(
            'Explicit plughw microphone input required'
        )

    real_preflight()

    print(
        'ALERT TRANSPORT MODE:',
        args.alerts
    )

    print(
        'SPEAKER MODE:',
        args.speaker
    )

    if args.mode == 'preflight':
        print(
            'STEP260R-28 PREFLIGHT PASS | '
            'EXTERNAL SENDS: 0'
        )

    else:
        with exclusive_camera_lock():
            run_live(args)


if __name__ == '__main__':
    main()
