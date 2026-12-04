from pathlib import Path
import importlib.util
import json
import hashlib

import cv2
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
)


ROOT = Path("/home/pi4/real_baby_validation_v2")

WORKER_PATH = Path(
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "runtime/vision_v2_2_dual_view.py"
)

POSE_PATH = Path(
    "/home/pi4/posture_real_baby_test/"
    "runtime/test_real_baby_keypoints.py"
)

OUT = ROOT / "results" / "step232c3"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

LOCK_DIR = ROOT / "locks"
LOCK_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------
# FIXED development set
# -----------------------------------------------------------

VIDEOS = [
    # OLD SAFE
    ("old_safe_01",
     "/home/pi4/posture_real_baby_test/videos/real_baby_safe_01.mp4", 0),

    ("old_safe_02",
     "/home/pi4/posture_real_baby_test/videos/real_baby_safe_02.mp4", 0),

    # OLD PRONE
    ("old_prone_01",
     "/home/pi4/posture_real_baby_test/videos/real_baby_prone_01.mp4", 1),

    ("old_prone_02",
     "/home/pi4/posture_real_baby_test/videos/real_baby_prone_02.mp4", 1),

    ("old_prone_tummy",
     "/home/pi4/web_external_v2/raw/prone_tummy_01.mp4", 1),

    # NEW SAFE
    ("plus_safe_01",
     "/home/pi4/real_baby_dev_plus/baby_safe_01.mp4", 0),

    ("plus_safe_02",
     "/home/pi4/real_baby_dev_plus/baby_safe_02.mp4", 0),

    ("plus_safe_03",
     "/home/pi4/real_baby_dev_plus/baby_safe_03.mp4", 0),

    # NEW PRONE
    ("plus_prone_02",
     "/home/pi4/real_baby_dev_plus/baby_prone_02.mp4", 1),

    ("plus_prone_03",
     "/home/pi4/real_baby_dev_plus/baby_prone_03.mp4", 1),

    ("plus_prone_04",
     "/home/pi4/real_baby_dev_plus/baby_prone_04.mp4", 1),

    ("plus_prone_05",
     "/home/pi4/real_baby_dev_plus/baby_prone_05.mp4", 1),

    ("plus_prone_06",
     "/home/pi4/real_baby_dev_plus/baby_prone_06.mp4", 1),
]

SAMPLES_PER_VIDEO = 30
THRESHOLD = 0.5


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def make_model():
    return Pipeline([
        ("scale", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                C=1.0,
                max_iter=5000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


worker = load_module(
    "worker",
    WORKER_PATH,
)

pose_mod = load_module(
    "pose_mod",
    POSE_PATH,
)

worker.verify_artifacts()
runtime = worker.load_runtime()


Xs = []
ys = []
groups = []

print("=" * 100)
print("STEP232C3 - REAL INFANT XY34 + EXPANDED DEVELOPMENT SET")
print("=" * 100)
print("Recipe FIXED: XY34 weighted | LogisticRegression C=1 | threshold=0.5")
print("FRESH test2: NOT USED")
print()


for gid, (name, filename, label) in enumerate(VIDEOS):

    cap = cv2.VideoCapture(filename)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open: {filename}"
        )

    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    targets = set(
        np.linspace(
            0,
            total - 1,
            SAMPLES_PER_VIDEO,
            dtype=int,
        ).tolist()
    )

    feats = []

    frame_id = 0
    requested = 0
    detected = 0

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        if frame_id not in targets:
            frame_id += 1
            continue

        requested += 1

        (
            baby_main,
            baby_conf,
            baby_bbox,
        ) = worker.detect_baby(
            frame,
            runtime,
        )

        if baby_main:

            detected += 1

            roi, _ = (
                worker.expanded_rect_crop(
                    frame,
                    baby_bbox,
                )
            )

            h, w = roi.shape[:2]

            keypoints, scores = (
                pose_mod.pose_inference(
                    roi,
                    runtime,
                )
            )

            f187 = worker.build_pose_feature(
                keypoints,
                scores,
                w,
                h,
            )

            # LOCKED representation from STEP232C1/C2:
            # weighted x,y = dimensions 17:51
            xy34 = (
                f187[17:51]
                .astype(np.float32)
            )

            feats.append(xy34)

        frame_id += 1

    cap.release()

    rate = (
        detected / requested
        if requested
        else 0
    )

    print(
        f"{name:22s}"
        f" GT={'PRONE' if label else 'SAFE':5s}"
        f" Baby={detected:2d}/{requested:2d}"
        f" ({rate:.3f})"
        f" features={len(feats):2d}"
    )

    if len(feats) < 20:
        raise RuntimeError(
            f"Too few features: {name}"
        )

    Xi = np.asarray(
        feats,
        dtype=np.float32,
    )

    Xs.append(Xi)

    ys.append(
        np.full(
            len(Xi),
            label,
            dtype=np.int64,
        )
    )

    groups.append(
        np.full(
            len(Xi),
            gid,
            dtype=np.int64,
        )
    )


X = np.concatenate(Xs)
y = np.concatenate(ys)
g = np.concatenate(groups)

print()
print("X:", X.shape)
print("SAFE :", int(np.sum(y == 0)))
print("PRONE:", int(np.sum(y == 1)))


# -----------------------------------------------------------
# Leave-one-video-out
# -----------------------------------------------------------

oof_prob = np.zeros(len(y))
oof_pred = np.zeros(len(y), dtype=np.int64)

per_video = {}


for gid, (name, _, label) in enumerate(VIDEOS):

    train = g != gid
    test = g == gid

    model = make_model()

    model.fit(
        X[train],
        y[train],
    )

    prob = model.predict_proba(
        X[test]
    )[:, 1]

    pred = (
        prob >= THRESHOLD
    ).astype(np.int64)

    oof_prob[test] = prob
    oof_pred[test] = pred

    acc = float(
        np.mean(
            pred == y[test]
        )
    )

    per_video[name] = {
        "gt":
            "PRONE" if label else "SAFE",

        "n":
            int(np.sum(test)),

        "accuracy":
            acc,

        "mean_p_prone":
            float(np.mean(prob)),
    }

    print(
        f"{name:22s}"
        f" GT={'PRONE' if label else 'SAFE':5s}"
        f" Acc={acc:.4f}"
        f" meanP={np.mean(prob):.4f}"
    )


tn, fp, fn, tp = (
    confusion_matrix(
        y,
        oof_pred,
        labels=[0, 1],
    ).ravel()
)

sens = tp / (tp + fn)
spec = tn / (tn + fp)

ba = balanced_accuracy_score(
    y,
    oof_pred,
)

worst = min(
    x["accuracy"]
    for x in per_video.values()
)

status = (
    "PASS"
    if (
        ba >= 0.80
        and worst >= 0.60
    )
    else "REVIEW"
)


print()
print("=" * 100)
print("STEP232C3 SUMMARY")
print("=" * 100)

print("Balanced accuracy :", f"{ba:.4f}")
print("Sensitivity       :", f"{sens:.4f}")
print("Specificity       :", f"{spec:.4f}")
print("Worst video       :", f"{worst:.4f}")
print("STATUS            :", status)
print("FRESH TEST2       : UNTOUCHED")


summary = {
    "step": "STEP232C3",
    "status": status,
    "recipe": {
        "feature": "RTMPOSE_WEIGHTED_XY34",
        "classifier": "LogisticRegression",
        "C": 1.0,
        "threshold": 0.5,
        "split": "leave_one_video_out",
    },
    "n_videos": len(VIDEOS),
    "balanced_accuracy": float(ba),
    "sensitivity": float(sens),
    "specificity": float(spec),
    "worst_video_accuracy": float(worst),
    "per_video": per_video,
    "fresh_test2_used": False,
}

(OUT / "step232c3_summary.json").write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )
)


# -----------------------------------------------------------
# Only create final candidate when gate passes
# -----------------------------------------------------------

if status == "PASS":

    model = make_model()

    model.fit(
        X,
        y,
    )

    model_path = (
        MODEL_DIR
        / "real_infant_posture_v2_xy34.joblib"
    )

    joblib.dump(
        model,
        model_path,
    )

    sha = sha256(
        model_path
    )

    lock = {
        "step": "STEP232C3_LOCK",
        "status": "LOCKED_BEFORE_FRESH_TEST",
        "model": str(model_path),
        "sha256": sha,
        "feature": "RTMPOSE_WEIGHTED_XY34",
        "threshold": 0.5,
        "temporal": "3 PRONE / 3 SAFE",
        "fresh_test2_used": False,
        "no_retune_after_test": True,
    }

    lock_path = (
        LOCK_DIR
        / "STEP232C3_REAL_INFANT_POSTURE_V2_LOCK.json"
    )

    lock_path.write_text(
        json.dumps(
            lock,
            indent=2,
        )
    )

    print()
    print("MODEL :", model_path)
    print("SHA256:", sha)
    print("LOCK  :", lock_path)

else:

    print()
    print(
        "Candidate NOT created because development gate did not pass."
    )
