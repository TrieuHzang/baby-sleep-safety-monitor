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

        # R46K: Fixed ROI on camera frame.
        # Reference image: bo_prone.png, 1076x811.
        # Coordinates are normalized to current camera resolution.
        frame = args[0]
        h, w = frame.shape[:2]

        x1 = round(w * 425 / 1076)
        y1 = round(h * 52 / 811)
        x2 = round(w * 816 / 1076)
        y2 = round(h * 634 / 811)

        assert 0 <= x1 < x2 <= w
        assert 0 <= y1 < y2 <= h

        roi = frame[y1:y2, x1:x2].copy()

        if raw_count == 0:
            print(
                f"R46K_ROI | CAMERA={w}x{h} "
                f"| BOX=({x1},{y1},{x2},{y2}) "
                f"| ROI={roi.shape[1]}x{roi.shape[0]} "
                f"| SOURCE=MANUAL_FIXED_ROI",
                flush=True
            )

        output = original_infer(
            roi, *args[1:], **kwargs
        )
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
