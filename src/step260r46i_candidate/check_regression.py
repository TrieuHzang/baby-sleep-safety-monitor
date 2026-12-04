import sys
import time
import copy
import cv2
import numpy as np

sys.path.insert(0, "/home/pi4/real_baby_unified_v31/runtime")
import vision_engine_v31_face_v2 as m

VIDEOS = {
    "SAFE": "/home/pi4/real_baby_dev_plus/baby_safe_01.mp4",
    "PRONE": "/home/pi4/real_baby_dev_plus/baby_prone_01.mp4",
}

def read_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert cap.isOpened() and fps > 0, f"VIDEO_INVALID: {path}"

    indices = [round((0.1 + i * 0.25) * fps) for i in range(5)]
    assert len(set(indices)) == 5, "DUPLICATE_FRAME_INDICES"

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        assert ok, f"FRAME_READ_FAILED: {idx}"
        frames.append(frame)

    cap.release()
    return frames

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
    if isinstance(a, (int, float, str, bool, type(None))):
        return a == b
    return False

def relevant(result):
    p = result["posture"]
    f = result["face"]
    return {
        "posture_state": p.get("state"),
        "posture_updated": p.get("updated"),
        "p_prone": p.get("p_prone"),
        "face_label": f.get("raw_label"),
        "p_covered": f.get("p_covered"),
        "face_confirmed": f.get("confirmed"),
        "baby_present": f.get("baby_present"),
        "baby_confidence": f.get("baby_confidence"),
        "unified": result.get("unified_state"),
    }

def approximately_equal(a, b):
    if a.keys() != b.keys():
        return False
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            if not isinstance(y, (int, float)):
                return False
            if not np.isclose(x, y, atol=1e-6, rtol=1e-5, equal_nan=True):
                return False
        elif x != y:
            return False
    return True

def run(frames, use_cache):
    engine = m.UnifiedRealInfantVisionV31()
    counts = {"det_run": 0, "pose_run": 0,
              "det_hit": 0, "pose_hit": 0}

    if use_cache:
        orig_det = engine.detector.predict
        orig_pose = engine.pose_module.inference
        cache = {}

        def cached(name, original, args, kwargs):
            signature = snapshot((args, kwargs))
            if name in cache and same(cache[name][0], signature):
                counts[name + "_hit"] += 1
                return copy.deepcopy(cache[name][1])

            result = original(*args, **kwargs)
            counts[name + "_run"] += 1
            if name not in cache:
                cache[name] = (signature, copy.deepcopy(result))
            return result

        engine.detector.predict = (
            lambda *a, **k: cached("det", orig_det, a, k)
        )
        engine.pose_module.inference = (
            lambda *a, **k: cached("pose", orig_pose, a, k)
        )

    outputs = []
    t0 = time.perf_counter()

    for i, frame in enumerate(frames):
        if use_cache:
            cache.clear()

        result = engine.infer(
            frame,
            now=1000.0 + i * 0.25,
            force_posture=True
        )
        outputs.append(relevant(result))

    ms = (time.perf_counter() - t0) * 1000
    return outputs, ms, counts

for label, path in VIDEOS.items():
    frames = read_frames(path)

    baseline, base_ms, _ = run(frames, False)
    optimized, opt_ms, stats = run(frames, True)

    equal_count = 0

    print(f"\nVIDEO={label}", flush=True)

    for i, (a, b) in enumerate(zip(baseline, optimized), 1):
        equal = approximately_equal(a, b)
        equal_count += int(equal)

        print(
            f"FRAME={i} "
            f"MATCH={equal} "
            f"BASE={a['posture_state']} "
            f"CACHE={b['posture_state']} "
            f"P_PRONE={b['p_prone']} "
            f"FACE={b['face_label']}",
            flush=True
        )

        if not equal:
            print("BASE_DETAIL:", a)
            print("CACHE_DETAIL:", b)

    print("MATCHED_FRAMES:", equal_count, "/5")
    print("BASELINE_MS:", round(base_ms, 1))
    print("OPTIMIZED_MS:", round(opt_ms, 1))
    print("CACHE_STATS:", stats)
    print(
        "REGRESSION:",
        "PASS" if equal_count == 5 else "FAIL",
        flush=True
    )

print("\nR46I_REGRESSION_COMPLETE")
