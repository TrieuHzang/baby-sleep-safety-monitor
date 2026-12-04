#!/usr/bin/env python3
"""Run candidate with full original log and a compact on-screen status.

Ctrl+C once: forwards SIGINT ONLY to candidate, allowing ACK/SMS grace.
Ctrl+C again: emergency termination. No grep/tee workers to interrupt.
"""
from pathlib import Path
from datetime import datetime
import argparse
import os
import re
import signal
import subprocess
import sys
import time

ROOT = Path('/home/pi4/step260r46i_candidate')
CANDIDATE = ROOT / 'r46l_real_live_candidate.py'
VENV_PY = Path('/home/pi4/baby_monitor_venvs/vision/bin/python')
LOG_DIR = ROOT / 'demo_logs'

parser = argparse.ArgumentParser()
parser.add_argument('--real', action='store_true', help='Real Telegram; SMS fallback opt-in')
parser.add_argument('--speaker-real', action='store_true', help='Real speaker, requires volume confirmation')
parser.add_argument('--volume-checked', action='store_true')
parser.add_argument('--seconds', type=int, default=120)
parser.add_argument('--max-events', type=int, default=3)
parser.add_argument('--alsa-device', default='plughw:3,0')
args = parser.parse_args()
if args.real and args.max_events == 0:
    CANDIDATE = ROOT / 'r46i_unlimited_boot.py'

if not CANDIDATE.is_file() or not VENV_PY.is_file():
    raise SystemExit('ERROR: Candidate/venv missing; run setup_candidate.py first')
if args.speaker_real and (not args.real or not args.volume_checked):
    raise SystemExit('ERROR: --speaker-real requires --real --volume-checked')
if (args.seconds < 0 or args.max_events < 0 or args.max_events > 10 or (args.max_events == 0 and not args.real)):
    raise SystemExit('ERROR: invalid duration/event limit')

LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG = LOG_DIR / f"r46l_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

cmd = [str(VENV_PY), '-u', str(CANDIDATE), 'live',
       '--seconds', str(args.seconds), '--grace-seconds', '55',
       '--alsa-device', args.alsa_device,
       '--max-events', str(10 if args.max_events == 0 else args.max_events)]
if args.real:
    cmd += ['--alerts', 'real', '--confirm-real-messages',
            '--acknowledge-sim7600-uncertain']
else:
    cmd += ['--alerts', 'dry-run']
if args.speaker_real:
    cmd += ['--speaker', 'real', '--speaker-volume-checked']
else:
    cmd += ['--speaker', 'dry-run']

env = os.environ.copy()
env.update({'PYTHONPATH': '/usr/lib/python3/dist-packages',
            'LIBCAMERA_LOG_LEVELS': '*:ERROR', 'OMP_NUM_THREADS': '2',
            'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '2'})

print('R46L | CANDIDATE=ADAPTIVE_DEMO_NOT_4HZ | MODEL=REAL_INFERENCE', flush=True)
print('R46L | ALERTS=' + ('REAL' if args.real else 'DRY_RUN') +
      ' | SPEAKER=' + ('REAL' if args.speaker_real else 'DRY_RUN'), flush=True)
print('RAW_LOG:', LOG, flush=True)

child = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         bufsize=1, text=True, start_new_session=True,
                         errors='replace')
stop_count = 0

def handle_sigint(signum, frame):
    global stop_count
    stop_count += 1
    if child.poll() is None:
        if stop_count == 1:
            print('CONTROL | GRACEFUL_STOP_REQUESTED; waiting for ACK/SMS grace', flush=True)
            os.killpg(child.pid, signal.SIGINT)
        else:
            print('CONTROL | EMERGENCY_TERMINATION_REQUESTED', flush=True)
            os.killpg(child.pid, signal.SIGTERM)

signal.signal(signal.SIGINT, handle_sigint)

last_raw = {}
last_model_line = None
last_model_at = 0.0
last_status_sig = None
last_status_at = 0.0

def get_field(line, field):
    m = re.search(r'\b' + re.escape(field) + r'=([^\s|]+)', line)
    return m.group(1) if m else '-'

def show(line):
    global last_raw, last_model_line, last_model_at, last_status_sig, last_status_at
    if line.startswith('R46J_RAW |'):
        last_raw = {
            't': time.monotonic(), 'state': get_field(line, 'POSTURE'),
            'p': get_field(line, 'P_PRONE'),
            'face': get_field(line, 'FACE'),
            'updated': get_field(line, 'UPDATED'),
        }
        if last_raw['state'] in ('PRONE', 'SAFE'):
            current = f"MODEL | POSTURE={last_raw['state']} | P_PRONE={last_raw['p'][:10]} | FACE_RAW={last_raw['face']}"
            if current != last_model_line or time.monotonic() - last_model_at > 5:
                print(current, flush=True)
                last_model_line, last_model_at = current, time.monotonic()
        return
    if line.startswith('R46H |') and 'BABY=' in line:
        baby = get_field(line, 'BABY')
        final = get_field(line, 'UNIFIED')
        event_state = get_field(line, 'ALERT')
        recent = last_raw and time.monotonic() - last_raw['t'] < 2.5
        pred = last_raw['state'] if recent else 'UNKNOWN'
        if pred in ('WARMUP', 'UNKNOWN'):
            pred = 'UNKNOWN'
        face_raw = last_raw.get('face', 'UNKNOWN') if recent else 'UNKNOWN'
        if baby != 'CONFIRMED_BABY':
            face_raw = 'UNKNOWN'

        face_runtime = get_field(line, 'FACE')
        cry_runtime = get_field(line, 'CRY')

        signature = (baby, final, event_state, pred, face_raw,
                     face_runtime, cry_runtime)
        now = time.monotonic()
        if signature != last_status_sig or now - last_status_at >= 1.0:
            print(f'STATUS | BABY={baby} | POSTURE_AI={pred} '
                  f'| FACE_RAW={face_raw} | FACE_RUNTIME={face_runtime} '
                  f'| CRY_RUNTIME={cry_runtime} | FINAL={final} '
                  f'| ALERT={event_state} '
                  f'| ROUTE_GATED={int(baby != "CONFIRMED_BABY")}', flush=True)
            last_status_sig, last_status_at = signature, now
        return
    if line.startswith(('R46L_CADENCE ', 'R46L_CADENCE_INSTALLED',
                        'DONE ', 'JOURNAL ', 'STATUS   ', 'FRAMES ',
                        'GATE ', 'TRANSPORT_ATTEMPTS', 'R46I_SHARED_CACHE_INSTALLED')):
        print(line, flush=True)
    elif line.startswith(('TELEGRAM ', 'SMS ', 'ACK ', 'ALERT ', 'ESCALATION ',
                          'SPEAKER ')) and not 'DRY_RUN ONLY' in line:
        print('EVENT | ' + line, flush=True)
    elif ('Traceback (most recent call last)' in line or
          'RuntimeError:' in line or 'ERROR:' in line or 'FATAL' in line):
        print('ERROR | ' + line, flush=True)

try:
    with LOG.open('w', encoding='utf-8', buffering=1) as log:
        for line in child.stdout:
            log.write(line)
            show(line.rstrip('\n'))
finally:
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    rc = child.wait()
    print(f'CONTROL | CHILD_EXIT={rc} | RAW_LOG={LOG}', flush=True)

if rc != 0:
    sys.exit(rc if rc > 0 else 128 - rc)
