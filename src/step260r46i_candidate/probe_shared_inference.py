import sys
import time
import copy
import cv2
import numpy as np

sys.path.insert(0, "/home/pi4/real_baby_unified_v31/runtime")
import vision_engine_v31_face_v2 as m

frame = cv2.imread("/home/pi4/bo_probe_v4/in_roi180.jpg")
assert frame is not None, "IMAGE_NOT_FOUND"

engine = m.UnifiedRealInfantVisionV31()

original_det = engine.detector.predict
original_pose = engine.pose_module.inference

cache = {}
stats = {}

def snapshot(x):
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, dict):
        return {k: snapshot(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(snapshot(v) for v in x)
    return x

def same(a, b):
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(
            same(a[k], b[k]) for k in a
        )
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(
            same(x, y) for x, y in zip(a, b)
        )
    if isinstance(a, (str, int, float, bool, type(None))):
        return a == b
    return False

def cached_call(name, original, args, kwargs):
    stats[name + "_requests"] += 1
    signature = snapshot((args, kwargs))

    if name in cache and same(cache[name][0], signature):
        stats[name + "_hits"] += 1
        return copy.deepcopy(cache[name][1])

    result = original(*args, **kwargs)
    stats[name + "_runs"] += 1

    if name not in cache:
        cache[name] = (signature, copy.deepcopy(result))

    return result

def detect_wrapper(*args, **kwargs):
    return cached_call("det", original_det, args, kwargs)

def pose_wrapper(*args, **kwargs):
    return cached_call("pose", original_pose, args, kwargs)

engine.detector.predict = detect_wrapper
engine.pose_module.inference = pose_wrapper

for i in range(5):
    cache.clear()
    stats = {
        "det_requests": 0,
        "det_runs": 0,
        "det_hits": 0,
        "pose_requests": 0,
        "pose_runs": 0,
        "pose_hits": 0,
    }

    t0 = time.perf_counter()

    result = engine.infer(
        frame,
        now=time.monotonic(),
        force_posture=True
    )

    elapsed = (time.perf_counter() - t0) * 1000

    print(
        f"FRAME={i+1} "
        f"TOTAL_MS={elapsed:.1f} "
        f"DET_RUNS={stats['det_runs']} "
        f"DET_HITS={stats['det_hits']} "
        f"POSE_RUNS={stats['pose_runs']} "
        f"POSE_HITS={stats['pose_hits']} "
        f"POSTURE={result['posture'].get('state')} "
        f"FACE={result['face'].get('raw_label')}",
        flush=True
    )

print("R46I_CACHE_PROBE_COMPLETE")
