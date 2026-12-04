#!/usr/bin/env python3
"""R46E: require confirmed baby before cry events and external actions.

Applies a fail-closed vision gate in memory to the R46B live launcher.
Frozen vision/audio models and all existing candidate files remain unchanged.
The microphone/YAMNET worker still runs and its probabilities are logged.
"""

from pathlib import Path
import hashlib
import sys

ROOT = Path('/home/pi4')
R46 = ROOT / 'step260r46_candidate/step260r46_full_live.py'
R46B = ROOT / 'step260r46b_candidate/step260r46b_listener_bootstrap.py'
EXPECTED = {
    'R46_FULL': (R46, '81b1060f0ae5671d8a387222848914f30550f5f2b85a3fec0952ed12f5e92d21'),
    'R46B': (R46B, 'b413bc5f81f5397e34dce7b0b93be38f6d592066a11803efb247cc85c29f845f'),
}


def main():
    for name, (path, expected_sha) in EXPECTED.items():
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise RuntimeError('FROZEN_CANDIDATE_MISSING_OR_CHANGED: ' + name)
        print('HASH PASS:', name, flush=True)

    for path in (
        ROOT / 'step260r46_candidate',
        ROOT / 'step260r46b_candidate',
        ROOT / 'step260r23_candidate',
    ):
        sys.path.insert(0, str(path))

    import step260r46b_listener_bootstrap as bootstrap
    from step260r23_unified_parity import UnifiedParity

    original_frame = UnifiedParity.on_frame
    original_cry = UnifiedParity.on_cry_window
    stats = {'gated_audio': 0, 'eligible_audio': 0, 'gate_changes': 0}

    def gated_on_frame(self, frame, *, now):
        if self.vision is None:
            raise RuntimeError('FROZEN_REAL_VISION_NOT_INITIALIZED')

        result = self.vision.process(frame)
        if any(result['alerts'].values()) or result['telegram_allowed']:
            raise RuntimeError('FROZEN_VISION_MUST_NOT_SEND_ALERTS')

        vision = result.get('vision') or {}
        gate = vision.get('gate') or {}
        policy = vision.get('unknown_policy') or {}
        eligible = (gate.get('state') == 'CONFIRMED_BABY'
                    and policy.get('baby_confirmed') is True)

        previous = getattr(self, '_r46e_baby_eligible', None)
        self._r46e_baby_eligible = eligible
        if previous is None or previous != eligible:
            stats['gate_changes'] += 1
            print('R46E_GATE | ' + ('BABY_CONFIRMED' if eligible else 'UNKNOWN_NO_BABY'),
                  flush=True)

        # on_vision_result invokes alerts.tick(); update its audio eligibility
        # FIRST, so a pending CRY SMS cannot be scheduled from stale audio.
        if not eligible:
            self.alerts.observe_audio('UNKNOWN', now=now)

        return self.on_vision_result(result, frame, now=now)

    def gated_on_cry(self, item, *, now):
        if getattr(self, '_r46e_baby_eligible', False):
            stats['eligible_audio'] += 1
            return original_cry(self, item, now=now)

        stats['gated_audio'] += 1
        self.alerts.observe_audio('UNKNOWN', now=now)
        return {
            'audio': {
                'audio_second': item.get('second'),
                'confirmed': False,
                'recorded': None,
                'policy': 'STEP260R46E_BABY_REQUIRED_CRY',
                'decision': 'GATED_UNKNOWN_NO_BABY',
                'p_cry': item.get('p_cry'),
                'fast_votes': 0,
                'normal_votes': 0,
            },
            'routes': [],
        }

    UnifiedParity.on_frame = gated_on_frame
    UnifiedParity.on_cry_window = gated_on_cry

    print('R46E: NO_BABY/UNCONFIRMED -> UNKNOWN FOR VISION AND CRY', flush=True)
    print('R46E: YAMNET SCORES LOGGED; NO NEW CRY EVENTS',
          'WHILE BABY IS UNCONFIRMED', flush=True)
    print('R46E: R37 THRESHOLDS AND FROZEN SOURCES UNCHANGED', flush=True)
    try:
        bootstrap.main()
    finally:
        UnifiedParity.on_frame = original_frame
        UnifiedParity.on_cry_window = original_cry
        print('R46E_GATE_SUMMARY:', stats, flush=True)


if __name__ == '__main__':
    main()
