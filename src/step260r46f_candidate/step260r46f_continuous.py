#!/usr/bin/env python3
"""Continuous REAL BABY entrypoint preserving the frozen R46E baby gate.

This research-only launcher imports a separately versioned R46F runtime in
memory under the module name expected by the frozen R46B bootstrap. The
frozen R46, R46B, R46E, R23 and their model/transport dependencies are never
modified. External Telegram/SMS and audio playback remain opt-in.

IMPORTANT: --seconds 0 keeps the monitoring loop running, but --max-events
is still a per-session cap of 1..10; this is not a production baby monitor.
"""

import hashlib
from pathlib import Path
import sys


ROOT = Path('/home/pi4')
THIS_DIR = Path(__file__).resolve().parent
EXPECTED_DIR = ROOT / 'step260r46f_candidate'

FROZEN = {
    'R46_FULL': (
        ROOT / 'step260r46_candidate/step260r46_full_live.py',
        '81b1060f0ae5671d8a387222848914f30550f5f2b85a3fec0952ed12f5e92d21',
    ),
    'R46B': (
        ROOT / 'step260r46b_candidate/step260r46b_listener_bootstrap.py',
        'b413bc5f81f5397e34dce7b0b93be38f6d592066a11803efb247cc85c29f845f',
    ),
    'R46E': (
        ROOT / 'step260r46e_candidate/step260r46e_baby_required_cry.py',
        '7756d01c4422d98e495e2b250452b9726795f2e2d003d85f2c98af2cfdf305a9',
    ),
    'R23': (
        ROOT / 'step260r23_candidate/step260r23_unified_parity.py',
        '38f915c1e8094dfd71845f2bf8d0ce2d4419f1e727d28ac07ab77fd9f6b4f8e0',
    ),
    'R46F_CONTINUOUS': (
        THIS_DIR / 'step260r46f_full_live.py',
        '305276d2ccea658becb21e4a2f3bb043b0818cc293e6fd061331b8d227bc9b96',
    ),
}


def verify_sources():
    if THIS_DIR != EXPECTED_DIR:
        raise RuntimeError(
            'R46F_INSTALL_PATH_MISMATCH: expected ' + str(EXPECTED_DIR)
        )
    for label, (source, expected) in FROZEN.items():
        if not source.is_file():
            raise RuntimeError('MISSING_SOURCE: ' + label + ' ' + str(source))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError('FROZEN_OR_R46F_HASH_MISMATCH: ' + label)
        print('HASH PASS:', label, flush=True)


def main():
    verify_sources()

    for directory in (
        ROOT / 'step260r46_candidate',
        ROOT / 'step260r46b_candidate',
        ROOT / 'step260r46e_candidate',
        ROOT / 'step260r23_candidate',
        THIS_DIR,
    ):
        path = str(directory)
        if path not in sys.path:
            sys.path.insert(0, path)

    # Import the new runtime under its own name. It has an independent runs/
    # directory and supports --seconds 0 plus graceful signal handling.
    import step260r46f_full_live as continuous
    import step260r46e_baby_required_cry as baby_guard

    # R46B's frozen main imports the name step260r46_full_live after checking
    # the *original* R46 file hash. Alias only in memory for this process.
    alias = 'step260r46_full_live'
    if alias in sys.modules:
        raise RuntimeError('R46_MODULE_ALREADY_IMPORTED: refusing ambiguous alias')

    sys.modules[alias] = continuous
    print('R46F | R46B bootstrap -> isolated continuous R46F engine', flush=True)
    print('R46F | R46E baby gate remains the authoritative guard', flush=True)
    print('R46F | monitoring is research-only; event cap stays 1..10', flush=True)

    try:
        # R46E applies its fail-closed patches to UnifiedParity.on_frame
        # and on_cry_window, invokes R46B, and restores the patches after.
        baby_guard.main()
    finally:
        sys.modules.pop(alias, None)


if __name__ == '__main__':
    main()
