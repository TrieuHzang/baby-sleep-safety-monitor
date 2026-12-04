#!/usr/bin/env python3
"""R46I: Shared Inference Live Candidate."""

import copy
import inspect
import sys
from collections import deque

sys.path.insert(
    0,
    "/home/pi4/step260r46f_candidate"
)

import step260r46h_real_live_status as r46h


# ============================================================
# 1. Find existing Unified Vision Engine
# ============================================================

def find_engine(*roots):
    queue = deque(
        (root, f"root{i}", 0)
        for i, root in enumerate(roots)
    )

    visited = set()

    while queue and len(visited) < 600:
        obj, location, depth = queue.popleft()

        if id(obj) in visited or depth > 7:
            continue

        visited.add(id(obj))

        if (
            hasattr(obj, "detector")
            and hasattr(obj, "pose_module")
            and hasattr(obj, "posture")
            and hasattr(obj, "face")
            and callable(getattr(obj, "infer", None))
        ):
            return obj, location

        if inspect.ismethod(obj):
            queue.append((
                obj.__self__,
                location + ".__self__",
                depth + 1
            ))
            queue.append((
                obj.__func__,
                location + ".__func__",
                depth + 1
            ))

        if inspect.isfunction(obj) and obj.__closure__:
            for i, cell in enumerate(obj.__closure__):
                try:
                    queue.append((
                        cell.cell_contents,
                        location + f".closure{i}",
                        depth + 1
                    ))
                except ValueError:
                    pass

        if isinstance(obj, dict):
            children = obj.items()

        elif isinstance(obj, (tuple, list)):
            children = enumerate(obj)

        elif (
            hasattr(obj, "__dict__")
            and not type(obj).__module__.startswith(
                (
                    "numpy",
                    "torch",
                    "onnxruntime",
                    "ultralytics",
                    "cv2"
                )
            )
        ):
            children = vars(obj).items()

        else:
            children = ()

        for key, value in children:
            queue.append((
                value,
                location + "." + str(key),
                depth + 1
            ))

    raise RuntimeError(
        "R46I_ENGINE_NOT_FOUND; no frozen code changed"
    )


# ============================================================
# 2. Snapshot input arguments
# ============================================================

def snapshot(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.copy()

    if isinstance(value, dict):
        return {
            k: snapshot(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):
        return type(value)(
            snapshot(v) for v in value
        )

    return value


# ============================================================
# 3. Compare inputs
# ============================================================

def equal(a, b):
    import numpy as np

    if a is b:
        return True

    if type(a) is not type(b):
        return False

    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)

    if isinstance(a, dict):
        return (
            a.keys() == b.keys()
            and all(
                equal(a[k], b[k])
                for k in a
            )
        )

    if isinstance(a, (tuple, list)):
        return (
            len(a) == len(b)
            and all(
                equal(x, y)
                for x, y in zip(a, b)
            )
        )

    if isinstance(
        a,
        (str, float, int, bool, type(None))
    ):
        return a == b

    return False


# ============================================================
# 4. Install Shared Inference
# ============================================================

def install(vision):
    guarded = original_guard(vision)

    engine, found_at = find_engine(
        guarded,
        vision,
        guarded.process
    )

    print(
        "R46I_ENGINE_FOUND:",
        found_at,
        flush=True
    )

    # R46J: Observe raw model output before CadenceGuard.
    # Diagnostic only; original decision and alerts unchanged.
    original_infer = engine.infer
    raw_count = 0

    def trace_infer(*args, **kwargs):
        nonlocal raw_count

        output = original_infer(*args, **kwargs)
        raw_count += 1

        posture = output.get("posture") or {}
        face = output.get("face") or {}

        if raw_count == 1:
            print(
                "R46J_POSTURE_FIELDS:",
                sorted(posture.keys()),
                flush=True
            )

        print(
            "R46J_RAW | "
            f"FRAME={raw_count} | "
            f"UPDATED={posture.get('updated')} | "
            f"POSTURE={posture.get('state')} | "
            f"P_PRONE={posture.get('p_prone')} | "
            f"FACE={face.get('raw_label')} | "
            f"BABY_CONF={face.get('baby_confidence')}",
            flush=True
        )

        return output

    engine.infer = trace_infer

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

    original_det = engine.detector.predict
    original_pose = engine.pose_module.inference
    old_process = guarded.process

    cache = {}
    stats = {}
    frame_no = 0

    def cache_call(name, original, args, kwargs):
        signature = snapshot((args, kwargs))

        if (
            name in cache
            and equal(cache[name][0], signature)
        ):
            stats[name + "_hit"] += 1
            return copy.deepcopy(cache[name][1])

        output = original(*args, **kwargs)

        stats[name + "_run"] += 1

        if name not in cache:
            cache[name] = (
                signature,
                copy.deepcopy(output)
            )

        return output

    engine.detector.predict = (
        lambda *a, **kw:
        cache_call("det", original_det, a, kw)
    )

    engine.pose_module.inference = (
        lambda *a, **kw:
        cache_call("pose", original_pose, a, kw)
    )

    def process_shared(frame):
        nonlocal frame_no, stats

        # Clear cache for every new frame
        cache.clear()

        stats = {
            "det_run": 0,
            "det_hit": 0,
            "pose_run": 0,
            "pose_hit": 0
        }

        result = old_process(frame)

        frame_no += 1

        if frame_no <= 5 or frame_no % 10 == 0:
            print(
                f"R46I_CACHE FRAME={frame_no} "
                f"DET={stats['det_run']} "
                f"DET_HIT={stats['det_hit']} "
                f"POSE={stats['pose_run']} "
                f"POSE_HIT={stats['pose_hit']}",
                flush=True
            )

        return result

    guarded.process = process_shared

    print(
        "R46I_SHARED_CACHE_INSTALLED",
        flush=True
    )

    return guarded


# ============================================================
# 5. Launch existing R46H through R46I wrapper
# ============================================================

original_guard = r46h.r46g._guard_real_vision

r46h.r46g._guard_real_vision = install

try:
    r46h.main()

finally:
    r46h.r46g._guard_real_vision = original_guard
