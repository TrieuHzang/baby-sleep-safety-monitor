#!/usr/bin/env python3
"""Generate an isolated R46L demo candidate from the Pi's already-tested R46J.

Never edits a frozen source or the existing R46J/R46I launchers.
"""
from pathlib import Path
import hashlib
import py_compile

ROOT = Path('/home/pi4/step260r46i_candidate')
SOURCE = ROOT / 'r46j_posture_diagnostic.py'
TARGET = ROOT / 'r46l_real_live_candidate.py'
ANCHOR = '    engine.infer = trace_infer\n'

PATCH = r'''
    # R46L RESEARCH-ONLY: actual-timestamp adaptive cadence for the demo.
    # Original model, R46E presence guard, router and transport remain intact.
    from collections import deque as _r46l_deque
    import math as _r46l_math

    _r46l_runtime = getattr(guarded, 'runtime', None)
    if _r46l_runtime is None or getattr(_r46l_runtime, 'engine', None) is not engine:
        raise RuntimeError('R46L_RUNTIME_LINK_NOT_VERIFIED')
    _r46l_cadence = getattr(_r46l_runtime, 'cadence', None)
    if _r46l_cadence is None or not callable(getattr(_r46l_cadence, 'update', None)):
        raise RuntimeError('R46L_CADENCE_OBJECT_NOT_FOUND')

    _r46l_update_original = _r46l_cadence.update
    _r46l_reset_original = getattr(_r46l_cadence, 'reset', None)
    _r46l_timestamps = _r46l_deque(maxlen=8)
    _r46l_postures = _r46l_deque(maxlen=5)
    _r46l_sample_n = 0
    _r46l_last_report = None

    _r46l_infer_original = engine.infer
    def _r46l_infer(*a, **k):
        result = _r46l_infer_original(*a, **k)
        if not isinstance(result, dict):
            raise RuntimeError('R46L_INFER_CONTRACT_CHANGED')
        posture = result.get('posture') or {}
        if posture.get('updated'):
            label = str(posture.get('state', 'UNKNOWN')).upper()
            try:
                score = float(posture.get('p_prone'))
            except (TypeError, ValueError):
                score = None
            _r46l_postures.append((label, score))
        return result
    engine.infer = _r46l_infer

    def _r46l_update(timestamp):
        nonlocal _r46l_sample_n, _r46l_last_report
        original = _r46l_update_original(timestamp)
        if not isinstance(original, dict):
            raise RuntimeError('R46L_CADENCE_RETURN_CONTRACT_CHANGED')
        ts = float(timestamp)
        if not _r46l_math.isfinite(ts):
            raise RuntimeError('R46L_INVALID_TIMESTAMP')
        if _r46l_timestamps and ts <= _r46l_timestamps[-1]:
            raise RuntimeError('R46L_NONMONOTONIC_FRAME_TIME')
        if _r46l_timestamps and ts - _r46l_timestamps[-1] > 2.2:
            # Do not certify a temporal series across a capture stall.
            _r46l_timestamps.clear()
            _r46l_postures.clear()
        _r46l_timestamps.append(ts)
        _r46l_sample_n += 1
        gaps = [b - a for a, b in zip(_r46l_timestamps, list(_r46l_timestamps)[1:])]
        mean_gap = sum(gaps) / len(gaps) if gaps else 0.0
        hz = 1.0 / mean_gap if mean_gap > 0 else 0.0
        max_gap = max(gaps) if gaps else 0.0
        min_gap = min(gaps) if gaps else 0.0
        time_ok = (len(_r46l_timestamps) >= 6 and hz >= 0.60
                   and max_gap <= 2.20 and min_gap >= 0.20)
        strong_prone = sum(1 for lbl, p in _r46l_postures
                           if lbl == 'PRONE' and p is not None and p >= 0.90)
        strong_safe = sum(1 for lbl, p in _r46l_postures
                          if lbl == 'SAFE' and p is not None and p <= 0.10)
        stable_model = len(_r46l_postures) == 5 and (
            strong_prone >= 4 or strong_safe >= 4)
        satisfied = bool(time_ok and stable_model)
        ready = len(_r46l_timestamps) >= 6
        updated = dict(original)
        updated.update({
            'ready': ready,
            'satisfied': satisfied,
            'effective_hz': hz,
            'mean_interval': mean_gap,
            'interval_count': len(gaps),
            'min_interval': min_gap,
            'max_interval': max_gap,
            'policy': 'R46L_ADAPTIVE_DEMO_NOT_4HZ',
        })
        report = (ready, satisfied, strong_prone, strong_safe)
        if report != _r46l_last_report or _r46l_sample_n % 10 == 0:
            print('R46L_CADENCE | POLICY=ADAPTIVE_DEMO_NOT_4HZ '
                  f'| N={_r46l_sample_n} | HZ={hz:.2f} '
                  f'| READY={int(ready)} | OK={int(satisfied)} '
                  f'| PRONE5={strong_prone} | SAFE5={strong_safe}',
                  flush=True)
            _r46l_last_report = report
        return updated
    _r46l_cadence.update = _r46l_update

    if callable(_r46l_reset_original):
        def _r46l_reset():
            nonlocal _r46l_last_report
            _r46l_timestamps.clear()
            _r46l_postures.clear()
            _r46l_last_report = None
            return _r46l_reset_original()
        _r46l_cadence.reset = _r46l_reset

    print('R46L_CADENCE_INSTALLED | MODE=ADAPTIVE_DEMO_NOT_4HZ '
          '| ORIGINAL_FROZEN_SOURCES=UNMODIFIED', flush=True)
'''

if not SOURCE.is_file():
    raise SystemExit(f'ERROR: Existing tested R46J not found: {SOURCE}')
s = SOURCE.read_text(encoding='utf-8')
if s.count(ANCHOR) != 1:
    raise SystemExit('ERROR: R46J integration anchor missing or duplicated; do not patch blindly')
if 'R46J_RAW' not in s or 'trace_infer' not in s:
    raise SystemExit('ERROR: R46J diagnostic contract unexpected')
proposed = s.replace(ANCHOR, ANCHOR + PATCH, 1)
compile(proposed, str(TARGET), 'exec')
TARGET.write_text(proposed, encoding='utf-8')
py_compile.compile(str(TARGET), doraise=True)
print('R46L_CANDIDATE_READY:', TARGET)
print('ORIGINAL_R46J_SHA256:', hashlib.sha256(s.encode('utf-8')).hexdigest())
print('R46L_SHA256:', hashlib.sha256(proposed.encode('utf-8')).hexdigest())
print('NOTE: DEMO cadence at measured FPS is NOT the frozen 4-Hz contract')
