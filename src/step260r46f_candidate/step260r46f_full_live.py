#!/usr/bin/env python3
"""R46F continuous REAL BABY integration (explicit opt-in transports).

Read-only frozen REAL vision/audio, R37 cry, R43 guarded SIM7600,
R44 lifecycle, Telegram ACK, SQLite snapshots, and optional speaker.
Each run has a new journal. Real sends require explicit CLI confirmation.
This is a research test candidate, not a validated infant safety device.

This is a separate R46-derived launcher; the frozen R46/R46B/R46E sources
are never modified. --seconds 0 means run until a stop signal is received.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import secrets
import signal
import sys
import time

ROOT = Path('/home/pi4')
SOURCES = {
    'R28': (ROOT / 'step260r28_candidate/step260r28_final_real_live.py',
            'bc16a2f4ecba1f551048b4b8ad45b016b70150f46853b84276892ab9ca33e101'),
    'R37': (ROOT / 'step260r37_candidate/step260r37_cry_nohold_candidate.py',
            'eef1f933bda0bd23ef4ed612eddcee745a6c9b912af3c8b84958cd5fbe1d8495'),
    'R43': (ROOT / 'step260r43_candidate/step260r43_ack_guard.py',
            '19ede166f58518a1c07c43c9198aff2947d37d3b085eabc547dfbb984e554a27'),
    'R44': (ROOT / 'step260r44_candidate/step260r44_lifecycle_candidate.py',
            '5cc3b81945c313ee3e713b840c67518dc3ba91ea4eb9c699c743d3c3da0afd46'),
}

for part in (
    'step260r19_candidate', 'step260r20_candidate',
    'step260r22_candidate', 'step260r23_candidate',
    'step260r24_candidate', 'step260r25_candidate',
    'step260r26_candidate', 'step260r27_candidate',
    'step260r28_candidate', 'step260r37_candidate',
    'step260r43_candidate', 'step260r44_candidate',
    'yamnet_cry_pipeline_v2',
):
    sys.path.insert(0, str(ROOT / part))

RUNS = ROOT / 'step260r46f_candidate/runs'
STOP_REQUESTED = False


def request_graceful_stop(signum, _frame):
    """First stop signal finishes the loop; second requests an urgent exit."""
    global STOP_REQUESTED
    if STOP_REQUESTED:
        raise KeyboardInterrupt
    STOP_REQUESTED = True
    print(f'STOP     | SIGNAL {signum} | finishing loop; ACK/SMS grace follows',
          flush=True)


def preflight():
    for label, (path, sha) in SOURCES.items():
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise RuntimeError('SOURCE_MISSING_OR_CHANGED: ' + label)
        print('HASH PASS:', label)
    from step260r25_live_shadow_wiring import preflight as original_preflight
    original_preflight()
    print('CRY POLICY: R37 FAST .70/NORMAL .65, 2/3, NO HOLD')
    print('ACK/SMS: R43 NO AUTOMATIC RESUBMISSION')
    print('LIFECYCLE: R44 REAL-TIME GRACE UP TO 55S')


def create_router(store, folder, session, max_events, alerts):
    from step260r25_live_shadow_wiring import WiredDryRunRouter
    from step260r24_real_transports import RealTransports
    from step260r43_ack_guard import GuardedFactory
    from step260r44_lifecycle_candidate import LifecycleCoordinator
    from step260r28_final_real_live import ensure_listener

    if alerts == 'dry-run':
        return WiredDryRunRouter(store, session=session, max_events=max_events)

    # Validate credentials/recipient configuration before opening camera/mic.
    reader = RealTransports(store.connection, allow_real=True, echo=False)
    reader.tg.preflight(reader.token, reader.chat)
    reader.sms.contacts()
    reader.sms.modem_path()
    ensure_listener(reader.tg, folder)
    return LifecycleCoordinator(
        store, session=session,
        transport_factory=GuardedFactory(store.database_path),
        ack_lookup=reader.ack_state,
        max_events=max_events,
    )


def run_live(args):
    import cv2
    from picamera2 import Picamera2
    from step260r20_shadow_live import AudioReader
    from step260r23_unified_parity import UnifiedParity, build_real_vision
    from step260r26_real_live_launcher import (
        WhiteNoiseSpeaker, SpeakerAudioGuard, QuietDryRunSpeaker,
    )
    from step260r37_cry_nohold_candidate import CryPolicyR37

    engine = build_real_vision()
    RUNS.mkdir(parents=True, exist_ok=True)
    session = secrets.token_hex(4).upper()
    folder = RUNS / (time.strftime('%Y%m%d_%H%M%S') + '_' + session)
    folder.mkdir(exist_ok=False)

    pipeline = UnifiedParity(folder / 'evidence', engine, max_events=args.max_events)
    quiet = QuietDryRunSpeaker()
    pipeline.speaker = quiet
    pipeline.audio = CryPolicyR37(pipeline.evidence.store, player=quiet)
    speaker = WhiteNoiseSpeaker(folder, mode=args.speaker, device=args.speaker_device)
    speaker_guard = SpeakerAudioGuard(speaker)

    mic = None
    camera = None
    camera_started = False
    logs = None
    alerts_ready = False
    frames = windows = audio_paused = baby_eligible = 0
    gate_counts = Counter()
    status = 'INCOMPLETE'
    grace = 'NOT_STARTED'
    start = None

    label = 'REAL' if args.alerts == 'real' else 'DRY_RUN'
    print(f'LIVE     | REAL BABY | Telegram={label} '
          f'SMS={"FALLBACK" if args.alerts == "real" else "DRY_RUN"} '
          f'speaker=x8({args.speaker})', flush=True)
    print('MODELS   | frozen | Cry YAMNET V2 | R37', flush=True)
    print('WARNING  | V4 may mistake adults for babies; vision false alerts possible',
          flush=True)
    if args.alerts == 'real':
        print('WARNING  | SIM7600 submission may be uncertain; no automatic retry',
              flush=True)
    print(f'DEBUG    | {folder / "frames.jsonl"}', flush=True)

    def process_audio(alog):
        nonlocal windows, audio_paused
        mic.check()
        for item in mic.drain():
            now = time.monotonic()
            windows += 1
            if not speaker_guard.accept(now):
                audio_paused += 1
                pipeline.alerts.observe_audio('UNKNOWN', now=now)
                continue
            outcome = pipeline.on_cry_window(item, now=now)
            alog.write(json.dumps({
                'input': item, 'result': outcome,
            }, ensure_ascii=False, default=str) + '\n')
            alog.flush()
            if outcome['audio']['recorded'] is not None:
                speaker.play_once()

    try:
        pipeline.alerts = create_router(
            pipeline.evidence.store, folder, session, args.max_events, args.alerts,
        )
        alerts_ready = True
        mic = AudioReader(args.alsa_device)
        camera = Picamera2()
        camera.configure(camera.create_video_configuration(
            main={'size': (1280, 960), 'format': 'RGB888'},
            buffer_count=3, queue=False,
        ))
        camera.start()
        camera_started = True
        time.sleep(2)
        start = time.monotonic()

        with (folder / 'frames.jsonl').open('w', encoding='utf-8') as flog, \
             (folder / 'audio.jsonl').open('w', encoding='utf-8') as alog:
            while (not STOP_REQUESTED and
                   (args.seconds == 0 or time.monotonic() - start < args.seconds)):
                mic.check()
                request = camera.capture_request(flush=True)
                try:
                    frame = request.make_array('main')
                finally:
                    request.release()
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                now = time.monotonic()
                outcome = pipeline.on_frame(frame, now=now)
                result = outcome['vision']
                gate = result['vision']['gate']
                frames += 1
                gate_counts[gate['state']] += 1
                baby_eligible += int(
                    result['vision']['unknown_policy']['baby_confirmed'] is True
                )
                flog.write(json.dumps({
                    'frame': frames, 'elapsed_s': round(now - start, 3),
                    'gate': gate, 'state': result['unified_live_state'],
                    'cadence': result.get('cadence'),
                    'evidence': outcome['evidence']['recorded'],
                }, ensure_ascii=False, default=str) + '\n')
                flog.flush()
                process_audio(alog)
                pipeline.alerts.tick(now=time.monotonic())

            status = 'LIVE_STOP_REQUESTED' if STOP_REQUESTED else 'LIVE_COMPLETED'
            if windows == 0:
                status = 'NO_AUDIO_WINDOWS'
            elif frames < 8:
                status = 'INCONCLUSIVE_TOO_FEW_FRAMES'
            if mic.dropped or mic.bad_lines:
                status += '_AUDIO_QUEUE_WARNING'

            # Stop the camera, keep the mic alive for pending CRY status.
            if camera_started:
                camera.stop()
                camera_started = False
            camera.close()
            camera = None

            if args.alerts == 'real':
                deadline = time.monotonic() + args.grace_seconds
                print('GRACE    | REAL | monitoring ACK/SMS after capture', flush=True)
                while time.monotonic() < deadline:
                    process_audio(alog)
                    pipeline.alerts.tick(now=time.monotonic())
                    if not pipeline.alerts.unresolved() and not pipeline.alerts.pending:
                        grace = 'SETTLED'
                        break
                    time.sleep(.2)
                else:
                    grace = 'UNRESOLVED'
                if grace == 'UNRESOLVED':
                    status += '_ESCALATION_UNRESOLVED'
                    print('GRACE    | UNRESOLVED: ' +
                          str(pipeline.alerts.unresolved()), flush=True)
            else:
                # Dry-run policy timing is simulated, never external I/O.
                base = time.monotonic()
                for sec in range(56):
                    pipeline.alerts.tick(now=base + sec)
                grace = 'SIMULATED_55S'

    finally:
        if camera_started:
            try:
                camera.stop()
            except Exception:
                print('CLEANUP_WARNING: CAMERA_STOP', flush=True)
        if camera is not None:
            camera.close()
        if mic is not None:
            mic.stop()
        speaker.stop()
        if alerts_ready and callable(getattr(pipeline.alerts, 'close', None)):
            pipeline.alerts.close()

        db = pipeline.evidence.store.connection
        event_count = db.execute('SELECT COUNT(*) FROM detection_events').fetchone()[0]
        table = 'step260r27_actions' if args.alerts == 'real' else 'step260r22_actions'
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        actions = db.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0] if exists else 0
        integrity = db.execute('PRAGMA integrity_check').fetchone()[0]
        transport_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='step260r24_transport_attempts'"
        ).fetchone()
        attempts = db.execute(
            'SELECT COUNT(*) FROM step260r24_transport_attempts'
        ).fetchone()[0] if transport_table else 0
        journal = pipeline.evidence.store.database_path
        pipeline.close()
        print(f'DONE     | events={event_count} actions={actions} db={integrity}', flush=True)
        print(f'JOURNAL  | {journal}', flush=True)
        print(f'STATUS   | {status}', flush=True)
        print(f'FRAMES   | {frames} AUDIO_WINDOWS: {windows}', flush=True)
        print(f'GATE     | {dict(gate_counts)} BABY_ELIGIBLE: {baby_eligible}', flush=True)
        print(f'AUDIO    | PAUSED: {audio_paused} '
              f'DROPPED: {mic.dropped if mic else "N/A"} '
              f'BAD: {mic.bad_lines if mic else "N/A"}', flush=True)
        print(f'TRANSPORT_ATTEMPTS: {attempts} | MODE: {args.alerts}', flush=True)
        print(f'GRACE    | {grace}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('preflight', 'live'))
    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--grace-seconds', type=int, default=55)
    parser.add_argument('--alsa-device', default='plughw:3,0')
    parser.add_argument('--max-events', type=int, default=3)
    parser.add_argument('--alerts', choices=('dry-run', 'real'), default='dry-run')
    parser.add_argument('--confirm-real-messages', action='store_true')
    parser.add_argument('--acknowledge-sim7600-uncertain', action='store_true')
    parser.add_argument('--speaker', choices=('dry-run', 'real'), default='dry-run')
    parser.add_argument('--speaker-device', default='plughw:CARD=CD002AUDIO,DEV=0')
    parser.add_argument('--speaker-volume-checked', action='store_true')
    args = parser.parse_args()
    if not (args.seconds == 0 or 20 <= args.seconds <= 300) or not 1 <= args.max_events <= 10:
        parser.error('Invalid seconds / max-events')
    if not 0 <= args.grace_seconds <= 180:
        parser.error('Invalid grace seconds')
    if not args.alsa_device.startswith('plughw:'):
        parser.error('Explicit microphone plughw device required')
    if args.alerts == 'real' and not (
        args.confirm_real_messages and args.acknowledge_sim7600_uncertain
    ):
        parser.error('REAL alerts require both explicit send and uncertain-modem opt-ins')
    if args.speaker == 'real' and not args.speaker_volume_checked:
        parser.error('Real speaker needs --speaker-volume-checked')

    preflight()
    print('ALERT TRANSPORT MODE:', args.alerts)
    print('SPEAKER MODE:', args.speaker)
    if args.mode == 'preflight':
        print('R46 FULL PREFLIGHT PASS | EXTERNAL SENDS: 0')
        return
    from step260r26_real_live_launcher import exclusive_camera_lock
    previous_handlers = {}
    try:
        if args.seconds == 0:
            print('CONTINUOUS | FIRST Ctrl+C: graceful stop and ACK/SMS grace; '
                  'SECOND Ctrl+C: emergency interruption', flush=True)
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, request_graceful_stop)
        with exclusive_camera_lock():
            run_live(args)
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    raise SystemExit(
        'Do not launch this module directly: use '
        'step260r46f_continuous.py so the frozen R46E baby gate is enforced.'
    )
