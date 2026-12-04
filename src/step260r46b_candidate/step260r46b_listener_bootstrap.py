#!/usr/bin/env python3
"""R46B: DOLL V10 ACK listener startup for R46 REAL live.

Uses the same frozen Telegram/ACK/SMS transports. Fixes R28's short
10-second readiness wait without modifying any of its source files.
An existing listener is never replaced or duplicated.
"""

import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/pi4')
R46 = ROOT / 'step260r46_candidate/step260r46_full_live.py'
EXPECTED_R46 = '81b1060f0ae5671d8a387222848914f30550f5f2b85a3fec0952ed12f5e92d21'


def source_check():
    if not R46.is_file() or hashlib.sha256(R46.read_bytes()).hexdigest() != EXPECTED_R46:
        raise RuntimeError('R46_FULL_SOURCE_HASH_MISMATCH')
    print('HASH PASS: R46_FULL', flush=True)


def running_listener_pids(script):
    target = str(Path(script).resolve()).encode()
    found = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = [a for a in path.read_bytes().split(b'\0') if a]
            if b'listen' in argv and any(
                Path(a.decode(errors='replace')).as_posix().encode() == target
                for a in argv if a.startswith(b'/')
            ):
                found.append(int(path.parent.name))
        except (OSError, ValueError):
            continue
    return sorted(found)


def ensure_listener_ready(tg, folder):
    # Same lock semantics as the frozen DOLL V10 listener.
    tg.connection().close()
    with tg.LOCK.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('TELEGRAM ACK LISTENER: READY (DOLL V10 LOCK HELD)', flush=True)
            return
        else:
            fcntl.flock(lock, fcntl.LOCK_UN)

    pids = running_listener_pids(tg.__file__)
    proc = None
    if pids:
        print('TELEGRAM ACK LISTENER: WAIT EXISTING PID(S) ' +
              ','.join(map(str, pids)), flush=True)
    else:
        log = Path(folder) / 'ack_listener_console.log'
        with log.open('a', encoding='utf-8') as sink:
            proc = subprocess.Popen(
                [sys.executable, '-u', str(tg.__file__), 'listen'],
                cwd=str(tg.ROOT), stdin=subprocess.DEVNULL,
                stdout=sink, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print('TELEGRAM ACK LISTENER: START REQUESTED', flush=True)

    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        # Once the V10 process owns this lock it has completed its own
        # network preflight, opened the journal, and entered its listener.
        with tg.LOCK.open('a+') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print('TELEGRAM ACK LISTENER: READY (DOLL V10 LOCK HELD)',
                      flush=True)
                return
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)
        if proc is not None and proc.poll() is not None:
            raise RuntimeError('DOLL_ACK_LISTENER_EXITED_{}'.format(proc.returncode))
        if pids and not running_listener_pids(tg.__file__):
            raise RuntimeError('DOLL_ACK_LISTENER_EXITED_WHILE_WAITING')
        time.sleep(0.25)
    raise RuntimeError('DOLL_ACK_LISTENER_NOT_READY_AFTER_60S')


def main():
    source_check()
    sys.path.insert(0, str(R46.parent))
    import step260r46_full_live as launcher
    import step260r28_final_real_live as r28

    r28.ensure_listener = ensure_listener_ready
    print('R46B: R28 SHORT LISTENER WAIT REPLACED IN MEMORY ONLY', flush=True)
    print('DOLL TELEGRAM/SMS FROZEN: UNMODIFIED', flush=True)
    launcher.main()


if __name__ == '__main__':
    main()
