from pathlib import Path
import hashlib
import importlib.util
import json

import cv2
import joblib
import numpy as np
import torch

from PIL import Image

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
)


ROOT = Path(
    "/home/pi4/real_baby_validation_v2"
)

RESULT_DIR = (
    ROOT
    / "results"
    / "step232c4"
)

MODEL_DIR = (
    ROOT
    / "models"
)

LOCK_DIR = (
    ROOT
    / "locks"
)

WORKER_PATH = Path(
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "runtime/vision_v2_2_dual_view.py"
)

POSE_SCRIPT = Path(
    "/home/pi4/posture_real_baby_test/"
    "runtime/test_real_baby_keypoints.py"
)


# ============================================================
# FROZEN DEVELOPMENT SET
# plus_prone_04 excluded BEFORE posture evaluation
# because Baby V4 rate = 13/30 = 0.433
# ============================================================

VIDEOS = [
    (
        "old_safe_01",
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_safe_01.mp4",
        0,
    ),
    (
        "old_safe_02",
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_safe_02.mp4",
        0,
    ),
    (
        "old_prone_01",
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_prone_01.mp4",
        1,
    ),
    (
        "old_prone_02",
        "/home/pi4/posture_real_baby_test/"
        "videos/real_baby_prone_02.mp4",
        1,
    ),
    (
        "old_prone_tummy",
        "/home/pi4/web_external_v2/raw/"
        "prone_tummy_01.mp4",
        1,
    ),

    (
        "plus_safe_01",
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_01.mp4",
        0,
    ),
    (
        "plus_safe_02",
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_02.mp4",
        0,
    ),
    (
        "plus_safe_03",
        "/home/pi4/real_baby_dev_plus/"
        "baby_safe_03.mp4",
        0,
    ),

    (
        "plus_prone_02",
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_02.mp4",
        1,
    ),
    (
        "plus_prone_03",
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_03.mp4",
        1,
    ),
    (
        "plus_prone_05",
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_05.mp4",
        1,
    ),
    (
        "plus_prone_06",
        "/home/pi4/real_baby_dev_plus/"
        "baby_prone_06.mp4",
        1,
    ),
]


SAMPLES_PER_VIDEO = 30

THRESHOLD = 0.5

MIN_FEATURES = 20


def load_module(
    name,
    path,
):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot load: {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def make_model():

    return Pipeline([
        (
            "scale",
            StandardScaler(),
        ),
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


def extract_video(
    name,
    filename,
    label,
    worker,
    pose_mod,
    runtime,
):

    cap = cv2.VideoCapture(
        filename
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open: {filename}"
        )

    total = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    if total <= 0:

        raise RuntimeError(
            f"Invalid video: {filename}"
        )

    targets = set(
        np.linspace(
            0,
            total - 1,
            SAMPLES_PER_VIDEO,
            dtype=int,
        ).tolist()
    )

    poses = []
    apps = []
    fusions = []

    requested = 0
    baby_count = 0

    frame_id = 0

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

        if not baby_main:

            frame_id += 1
            continue

        baby_count += 1

        roi, _ = (
            worker.expanded_rect_crop(
                frame,
                baby_bbox,
            )
        )

        roi_h, roi_w = (
            roi.shape[:2]
        )

        # ----------------------------------------------------
        # RTMPose -> pose 187
        # ----------------------------------------------------

        keypoints, scores = (
            pose_mod.pose_inference(
                roi,
                runtime,
            )
        )

        pose = (
            worker.build_pose_feature(
                keypoints,
                scores,
                roi_w,
                roi_h,
            )
            .astype(
                np.float32
            )
        )

        if pose.shape != (187,):

            raise RuntimeError(
                f"Pose shape: "
                f"{pose.shape}"
            )

        # ----------------------------------------------------
        # MobileNet frozen appearance -> 576
        # EXACT old preprocessing
        # ----------------------------------------------------

        rgb = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2RGB,
        )

        pil = Image.fromarray(
            rgb
        )

        tensor = runtime[
            "appearance_transform"
        ](
            pil
        ).unsqueeze(0)

        with torch.inference_mode():

            appearance = runtime[
                "appearance_model"
            ].features(
                tensor
            )

            appearance = runtime[
                "appearance_model"
            ].avgpool(
                appearance
            )

            appearance = (
                torch.flatten(
                    appearance,
                    1,
                )
                .cpu()
                .numpy()[0]
                .astype(
                    np.float32
                )
            )

        if appearance.shape != (576,):

            raise RuntimeError(
                f"Appearance shape: "
                f"{appearance.shape}"
            )

        # ----------------------------------------------------
        # Fusion 763
        # ----------------------------------------------------

        fusion = np.concatenate(
            [
                pose,
                appearance,
            ]
        ).astype(
            np.float32
        )

        if fusion.shape != (763,):

            raise RuntimeError(
                f"Fusion shape: "
                f"{fusion.shape}"
            )

        poses.append(
            pose
        )

        apps.append(
            appearance
        )

        fusions.append(
            fusion
        )

        frame_id += 1

    cap.release()

    rate = (
        baby_count / requested
        if requested
        else 0.0
    )

    print(
        f"{name:22s}"
        f" GT="
        f"{'PRONE' if label else 'SAFE':5s}"
        f" Baby="
        f"{baby_count:2d}/{requested:2d}"
        f" ({rate:.3f})"
        f" Features="
        f"{len(poses):2d}"
    )

    if len(poses) < MIN_FEATURES:

        raise RuntimeError(
            f"Too few valid features "
            f"for {name}: "
            f"{len(poses)}"
        )

    return (
        np.asarray(
            poses,
            dtype=np.float32,
        ),
        np.asarray(
            apps,
            dtype=np.float32,
        ),
        np.asarray(
            fusions,
            dtype=np.float32,
        ),
    )


def evaluate_representation(
    name,
    X,
    y,
    groups,
):

    print()
    print("=" * 100)
    print(name)
    print("=" * 100)

    oof_prob = np.zeros(
        len(y),
        dtype=np.float64,
    )

    oof_pred = np.zeros(
        len(y),
        dtype=np.int64,
    )

    per_video = {}

    for gid in sorted(
        np.unique(groups)
    ):

        train = (
            groups != gid
        )

        test = (
            groups == gid
        )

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
        ).astype(
            np.int64
        )

        oof_prob[test] = prob
        oof_pred[test] = pred

        video_name = (
            VIDEOS[
                int(gid)
            ][0]
        )

        gt = int(
            VIDEOS[
                int(gid)
            ][2]
        )

        acc = float(
            np.mean(
                pred == y[test]
            )
        )

        per_video[
            video_name
        ] = {
            "gt":
                (
                    "PRONE"
                    if gt
                    else "SAFE"
                ),

            "n":
                int(
                    np.sum(
                        test
                    )
                ),

            "accuracy":
                acc,

            "mean_p_prone":
                float(
                    np.mean(
                        prob
                    )
                ),

            "min_p_prone":
                float(
                    np.min(
                        prob
                    )
                ),

            "max_p_prone":
                float(
                    np.max(
                        prob
                    )
                ),
        }

        print(
            f"{video_name:22s}"
            f" GT="
            f"{'PRONE' if gt else 'SAFE':5s}"
            f" Acc={acc:.4f}"
            f" meanP={np.mean(prob):.4f}"
        )

    tn, fp, fn, tp = (
        confusion_matrix(
            y,
            oof_pred,
            labels=[
                0,
                1,
            ],
        ).ravel()
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp
        else 0.0
    )

    ba = balanced_accuracy_score(
        y,
        oof_pred,
    )

    worst = min(
        item[
            "accuracy"
        ]
        for item
        in per_video.values()
    )

    return {
        "balanced_accuracy":
            float(
                ba
            ),

        "sensitivity":
            float(
                sensitivity
            ),

        "specificity":
            float(
                specificity
            ),

        "worst_video_accuracy":
            float(
                worst
            ),

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp),

        "per_video":
            per_video,
    }


def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOCK_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "STEP232C4 - REAL INFANT "
        "POSE vs APPEARANCE vs FUSION"
    )
    print("=" * 100)

    print(
        "Classifier : "
        "LogisticRegression C=1"
    )

    print(
        "Threshold  : 0.5"
    )

    print(
        "Split      : Leave-one-video-out"
    )

    print(
        "FRESH test2: UNTOUCHED"
    )

    print()

    worker = load_module(
        "worker",
        WORKER_PATH,
    )

    pose_mod = load_module(
        "pose_diag",
        POSE_SCRIPT,
    )

    worker.verify_artifacts()

    runtime = worker.load_runtime()

    pose_parts = []
    app_parts = []
    fusion_parts = []

    y_parts = []
    group_parts = []

    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    for gid, (
        name,
        filename,
        label,
    ) in enumerate(VIDEOS):

        (
            X_pose,
            X_app,
            X_fusion,
        ) = extract_video(
            name,
            filename,
            label,
            worker,
            pose_mod,
            runtime,
        )

        n = len(
            X_pose
        )

        pose_parts.append(
            X_pose
        )

        app_parts.append(
            X_app
        )

        fusion_parts.append(
            X_fusion
        )

        y_parts.append(
            np.full(
                n,
                label,
                dtype=np.int64,
            )
        )

        group_parts.append(
            np.full(
                n,
                gid,
                dtype=np.int64,
            )
        )

    X_pose = np.concatenate(
        pose_parts,
        axis=0,
    )

    X_app = np.concatenate(
        app_parts,
        axis=0,
    )

    X_fusion = np.concatenate(
        fusion_parts,
        axis=0,
    )

    y = np.concatenate(
        y_parts,
        axis=0,
    )

    groups = np.concatenate(
        group_parts,
        axis=0,
    )

    print()
    print(
        "POSE      :",
        X_pose.shape,
    )

    print(
        "APPEARANCE:",
        X_app.shape,
    )

    print(
        "FUSION    :",
        X_fusion.shape,
    )

    print(
        "SAFE      :",
        int(
            np.sum(
                y == 0
            )
        ),
    )

    print(
        "PRONE     :",
        int(
            np.sum(
                y == 1
            )
        ),
    )

    np.savez_compressed(
        RESULT_DIR
        / "step232c4_features.npz",

        X_pose=
            X_pose,

        X_appearance=
            X_app,

        X_fusion=
            X_fusion,

        y=
            y,

        groups=
            groups,
    )

    # ========================================================
    # REPRESENTATION ABLATION
    # ========================================================

    representations = {
        "POSE187":
            X_pose,

        "APPEARANCE576":
            X_app,

        "FUSION763":
            X_fusion,
    }

    results = {}

    for name, X in (
        representations.items()
    ):

        results[
            name
        ] = evaluate_representation(
            name,
            X,
            y,
            groups,
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 100)
    print("STEP232C4 SUMMARY")
    print("=" * 100)

    for name in [
        "POSE187",
        "APPEARANCE576",
        "FUSION763",
    ]:

        r = results[
            name
        ]

        print(
            f"{name:16s}"
            f" BA={r['balanced_accuracy']:.4f}"
            f" Sens={r['sensitivity']:.4f}"
            f" Spec={r['specificity']:.4f}"
            f" Worst={r['worst_video_accuracy']:.4f}"
        )

    # Select only by development metrics.
    selected = max(
        results.keys(),
        key=lambda n: (
            results[n][
                "balanced_accuracy"
            ],
            results[n][
                "worst_video_accuracy"
            ],
        ),
    )

    best = results[
        selected
    ]

    status = (
        "PASS"
        if (
            best[
                "balanced_accuracy"
            ] >= 0.80
            and
            best[
                "worst_video_accuracy"
            ] >= 0.60
        )
        else "REVIEW"
    )

    print()
    print(
        "SELECTED:",
        selected,
    )

    print(
        "BEST BA :",
        f"{best['balanced_accuracy']:.4f}",
    )

    print(
        "BEST WORST:",
        f"{best['worst_video_accuracy']:.4f}",
    )

    print(
        "STATUS:",
        status,
    )

    print(
        "FRESH TEST2: UNTOUCHED"
    )

    summary = {
        "step":
            "STEP232C4",

        "status":
            status,

        "development_videos":
            len(
                VIDEOS
            ),

        "classifier":
            "LogisticRegression_C1",

        "threshold":
            THRESHOLD,

        "split":
            "leave_one_video_out",

        "representations":
            results,

        "selected":
            selected,

        "fresh_test2_used":
            False,
    }

    summary_path = (
        RESULT_DIR
        / "step232c4_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ========================================================
    # CREATE MODEL ONLY IF GATE PASSES
    # ========================================================

    if status == "PASS":

        X_selected = (
            representations[
                selected
            ]
        )

        model = make_model()

        model.fit(
            X_selected,
            y,
        )

        model_path = (
            MODEL_DIR
            / "real_infant_posture_v3.joblib"
        )

        joblib.dump(
            model,
            model_path,
        )

        model_sha = sha256(
            model_path
        )

        lock = {
            "step":
                "STEP232C4_LOCK",

            "status":
                "LOCKED_BEFORE_FRESH_TEST",

            "model":
                str(
                    model_path
                ),

            "sha256":
                model_sha,

            "representation":
                selected,

            "threshold":
                THRESHOLD,

            "classifier":
                "LogisticRegression_C1",

            "temporal": {
                "confirm_prone":
                    3,

                "clear_safe":
                    3,
            },

            "fresh_test2_used":
                False,

            "no_retune_after_test":
                True,
        }

        lock_path = (
            LOCK_DIR
            / "STEP232C4_REAL_INFANT_POSTURE_V3_LOCK.json"
        )

        lock_path.write_text(
            json.dumps(
                lock,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print()
        print(
            "MODEL:",
            model_path,
        )

        print(
            "SHA256:",
            model_sha,
        )

        print(
            "LOCK:",
            lock_path,
        )

    else:

        print()
        print(
            "NO CANDIDATE CREATED."
        )


if __name__ == "__main__":
    main()
