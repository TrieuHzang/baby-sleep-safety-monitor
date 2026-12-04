import sys
import time
import copy
from collections import defaultdict
import cv2
import numpy as np

sys.path.insert(0, '/home/pi4/real_baby_unified_v31/runtime')
import vision_engine_v31_face_v2 as m

VIDEOS = {
    'SAFE': '/home/pi4/real_baby_dev_plus/baby_safe_01.mp4',
    'PRONE': '/home/pi4/real_baby_dev_plus/baby_prone_01.mp4',
}

def snapshot(x):
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, dict):
        return {k: snapshot(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(snapshot(v) for v in x)
    return x

def equal(a, b):
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (str, int, float, bool, type(None))):
        return a == b
    return False

for label, filename in VIDEOS.items():
    cap = cv2.VideoCapture(filename)
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert cap.isOpened() and fps > 0, f'VIDEO_INVALID: {filename}'

    engine = m.UnifiedRealInfantVisionV31()
    cache = {}
    ms = defaultdict(float)
    calls = defaultdict(int)

    def cached(name, original):
        def invoke(*args, **kwargs):
            signature = snapshot((args, kwargs))

            if name in cache and equal(cache[name][0], signature):
                calls[name + '_hit'] += 1
                return copy.deepcopy(cache[name][1])

            t = time.perf_counter()
            output = original(*args, **kwargs)
            ms[name] += (time.perf_counter() - t) * 1000
            calls[name + '_run'] += 1

            if name not in cache:
                cache[name] = (
                    signature,
                    copy.deepcopy(output)
                )

            return output
        return invoke

    engine.detector.predict = cached(
        'det', engine.detector.predict
    )

    engine.pose_module.inference = cached(
        'pose', engine.pose_module.inference
    )

    original_face = engine.face._classify_face

    def measured_face(*args, **kwargs):
        t = time.perf_counter()
        out = original_face(*args, **kwargs)
        ms['face'] += (time.perf_counter() - t) * 1000
        calls['face_run'] += 1
        return out

    engine.face._classify_face = measured_face
    records = []

    print('\nVIDEO:', label, flush=True)

    for i in range(10):
        index = round((0.1 + i * 0.25) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)

        ok, frame = cap.read()
        assert ok, f'FRAME_READ_FAILED: {label} {index}'

        cache.clear()

        before = {
            key: ms[key]
            for key in ('det', 'pose', 'face')
        }

        t = time.perf_counter()

        result = engine.infer(
            frame,
            now=1000.0 + i * 0.25,
            force_posture=True
        )

        total = (time.perf_counter() - t) * 1000

        det, pose, face = (
            ms[k] - before[k]
            for k in ('det', 'pose', 'face')
        )

        other = total - det - pose - face
        records.append((total, det, pose, face, other))

        print(
            f'F={i+1} TOTAL={total:.1f} '
            f'DET={det:.1f} POSE={pose:.1f} '
            f'FACE={face:.1f} OTHER={other:.1f} '
            f'POSTURE={result["posture"].get("state")} '
            f'FACE_LABEL={result["face"].get("raw_label")}',
            flush=True
        )

    cap.release()

    avg = np.mean(np.asarray(records[1:]), axis=0)

    print(
        f'AVG_EX_FIRST_MS TOTAL={avg[0]:.1f} '
        f'DET={avg[1]:.1f} POSE={avg[2]:.1f} '
        f'FACE={avg[3]:.1f} OTHER={avg[4]:.1f}',
        flush=True
    )
    print('CALLS:', dict(calls), flush=True)

print('\nSTEP13_PROFILE_COMPLETE', flush=True)
