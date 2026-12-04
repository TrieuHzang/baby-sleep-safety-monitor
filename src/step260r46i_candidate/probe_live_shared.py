import sys
import time
import copy
import cv2
import numpy as np

sys.path.insert(0, "/home/pi4/real_baby_unified_v31/runtime")

from picamera2 import Picamera2
import vision_engine_v31_face_v2 as m
from pi_live_runtime_v31_face_v2 import CadenceGuard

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
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, (str, int, float, bool, type(None))):
        return a == b
    return False

engine = m.UnifiedRealInfantVisionV31()
guard = CadenceGuard()

original_det = engine.detector.predict
original_pose = engine.pose_module.inference

cache = {}
stats = {}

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

engine.detector.predict = lambda *a, **k: cached_call(
    "det", original_det, a, k
)
engine.pose_module.inference = lambda *a, **k: cached_call(
    "pose", original_pose, a, k
)

camera = Picamera2()
camera.configure(camera.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    buffer_count=2
))

last_start = None
times = []

try:
    camera.start()
    time.sleep(2)
    print("R46I_LIVE_SHARED_START", flush=True)

    for i in range(20):
        cache.clear()
        stats = {
            "det_requests": 0, "det_runs": 0, "det_hits": 0,
            "pose_requests": 0, "pose_runs": 0, "pose_hits": 0,
        }

        frame = camera.capture_array()
        start = time.monotonic()

        result = engine.infer(
            frame,
            now=start,
            force_posture=True
        )

        elapsed = (time.monotonic() - start) * 1000
        posture = result["posture"]
        face = result["face"]

        if posture.get("updated", False):
            cadence = guard.update(start)
        else:
            cadence = {
                "ready": False,
                "satisfied": None,
                "effective_hz": None
            }

        interval_hz = (
            1.0 / (start - last_start)
            if last_start is not None and start > last_start
            else 0.0
        )
        last_start = start
        times.append(elapsed)

        print(
            f"FRAME={i+1} "
            f"MS={elapsed:.1f} "
            f"FPS={interval_hz:.2f} "
            f"DET={stats['det_runs']} "
            f"DET_HIT={stats['det_hits']} "
            f"POSE={stats['pose_runs']} "
            f"POSE_HIT={stats['pose_hits']} "
            f"RAW_POSTURE={posture.get('state')} "
            f"FACE={face.get('raw_label')} "
            f"BABY_CONF={face.get('baby_confidence')} "
            f"CADENCE_READY={cadence['ready']} "
            f"CADENCE_OK={cadence['satisfied']}",
            flush=True
        )

    print(
        "MEAN_MS_EXCLUDING_FIRST:",
        round(float(np.mean(times[1:])), 1)
    )
    print("R46I_LIVE_SHARED_COMPLETE")

finally:
    camera.stop()
    camera.close()
