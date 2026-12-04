from pathlib import Path
import csv
import hashlib
import importlib.util
import json

import cv2
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
)


ROOT = Path(
    "/home/pi4/real_baby_validation_v2"
)

RESULT_DIR = ROOT / "results" / "step232c"
MODEL_DIR = ROOT / "models"
LOCK_DIR = ROOT / "locks"

WORKER_PATH = Path(
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "runtime/vision_v2_2_dual_view.py"
)

POSE_SCRIPT = Path(
    "/home/pi4/posture_real_baby_test/"
    "runtime/test_real_baby_keypoints.py"
)


VIDEOS = [
    {
        "name": "real_baby_safe_01",
        "path":
            "/home/pi4/posture_real_baby_test/"
            "videos/real_baby_safe_01.mp4",
        "label": 0,
    },
    {
        "name": "real_baby_safe_02",
        "path":
            "/home/pi4/posture_real_baby_test/"
            "videos/real_baby_safe_02.mp4",
        "label": 0,
    },
    {
        "name": "real_baby_prone_01",
        "path":
            "/home/pi4/posture_real_baby_test/"
            "videos/real_baby_prone_01.mp4",
        "label": 1,
    },
    {
        "name": "real_baby_prone_02",
        "path":
            "/home/pi4/posture_real_baby_test/"
            "videos/real_baby_prone_02.mp4",
        "label": 1,
    },
    {
        "name": "prone_tummy_01",
        "path":
            "/home/pi4/web_external_v2/raw/"
            "prone_tummy_01.mp4",
        "label": 1,
    },
]


# Keep contribution of each video similar.
SAMPLES_PER_VIDEO = 30

# Baby V4 must work sufficiently well before
# allowing training.
MIN_BABY_RATE = 0.80


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot load {path}"
        )

    m = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(m)

    return m


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def extract_video(
    item,
    worker,
    pose_module,
    runtime,
):

    path = Path(
        item["path"]
    )

    cap = cv2.VideoCapture(
        str(path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open {path}"
        )

    total = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    fps = float(
        cap.get(
            cv2.CAP_PROP_FPS
        )
    )

    if total <= 0:
        raise RuntimeError(
            f"Invalid video: {path}"
        )

    # Equally spaced source frames.
    targets = np.linspace(
        0,
        total - 1,
        SAMPLES_PER_VIDEO,
        dtype=int,
    )

    target_set = set(
        int(x)
        for x in targets
    )

    X = []
    rows = []

    frame_index = 0
    requested = 0
    detected = 0

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        if frame_index not in target_set:
            frame_index += 1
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

            rows.append({
                "video":
                    item["name"],

                "label":
                    item["label"],

                "source_frame":
                    frame_index,

                "time_s":
                    (
                        frame_index / fps
                        if fps > 0
                        else None
                    ),

                "baby_main":
                    0,

                "baby_conf":
                    float(
                        baby_conf
                    ),

                "pose_score":
                    None,
            })

            frame_index += 1
            continue

        detected += 1

        roi, _ = (
            worker.expanded_rect_crop(
                frame,
                baby_bbox,
            )
        )

        roi_h, roi_w = (
            roi.shape[:2]
        )

        keypoints, scores = (
            pose_module.pose_inference(
                roi,
                runtime,
            )
        )

        feature = (
            worker.build_pose_feature(
                keypoints,
                scores,
                roi_w,
                roi_h,
            )
            .astype(np.float32)
        )

        if feature.shape != (187,):
            raise RuntimeError(
                f"Unexpected feature "
                f"{feature.shape}"
            )

        pose_score = float(
            np.asarray(
                scores,
                dtype=np.float64,
            ).mean()
        )

        X.append(feature)

        rows.append({
            "video":
                item["name"],

            "label":
                item["label"],

            "source_frame":
                frame_index,

            "time_s":
                (
                    frame_index / fps
                    if fps > 0
                    else None
                ),

            "baby_main":
                1,

            "baby_conf":
                float(
                    baby_conf
                ),

            "pose_score":
                pose_score,
        })

        frame_index += 1

    cap.release()

    baby_rate = (
        detected / requested
        if requested
        else 0.0
    )

    print(
        f"{item['name']:24s}"
        f" | label="
        f"{'PRONE' if item['label'] else 'SAFE':5s}"
        f" | Baby={detected:2d}/{requested:2d}"
        f" ({baby_rate:.3f})"
        f" | features={len(X):2d}"
    )

    if baby_rate < MIN_BABY_RATE:

        raise RuntimeError(
            f"Baby detection rate too low "
            f"for {item['name']}: "
            f"{baby_rate:.3f}"
        )

    return (
        np.asarray(
            X,
            dtype=np.float32,
        ),
        rows,
    )


def make_candidates():

    return {
        "LOGREG_C0.1":
            Pipeline([
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=0.1,
                        max_iter=5000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]),

        "LOGREG_C1":
            Pipeline([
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
            ]),

        "RBF_C1":
            Pipeline([
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "clf",
                    SVC(
                        C=1.0,
                        kernel="rbf",
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]),

        "RBF_C10":
            Pipeline([
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "clf",
                    SVC(
                        C=10.0,
                        kernel="rbf",
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]),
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
    print("STEP232C - REAL INFANT POSTURE CLASSIFIER")
    print("=" * 100)

    print()
    print(
        "Fresh test2 is NOT used here."
    )
    print()

    worker = load_module(
        "worker",
        WORKER_PATH,
    )

    pose_module = load_module(
        "pose_diag",
        POSE_SCRIPT,
    )

    worker.verify_artifacts()

    runtime = worker.load_runtime()

    X_parts = []
    y_parts = []
    group_parts = []

    manifest_rows = []

    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    for group_id, item in enumerate(
        VIDEOS
    ):

        Xi, rows = extract_video(
            item,
            worker,
            pose_module,
            runtime,
        )

        X_parts.append(
            Xi
        )

        y_parts.append(
            np.full(
                len(Xi),
                item["label"],
                dtype=np.int64,
            )
        )

        group_parts.append(
            np.full(
                len(Xi),
                group_id,
                dtype=np.int64,
            )
        )

        manifest_rows.extend(
            [
                r
                for r in rows
                if r["baby_main"] == 1
            ]
        )

    X = np.concatenate(
        X_parts,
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
        "X shape:",
        X.shape,
    )

    print(
        "SAFE:",
        int(
            np.sum(y == 0)
        ),
    )

    print(
        "PRONE:",
        int(
            np.sum(y == 1)
        ),
    )

    np.savez_compressed(
        RESULT_DIR
        / "step232c_features.npz",
        X=X,
        y=y,
        groups=groups,
    )

    # ========================================================
    # LEAVE-ONE-VIDEO-OUT OOF
    # ========================================================

    candidates = make_candidates()

    candidate_results = {}

    all_oof_rows = []

    for candidate_name, model in (
        candidates.items()
    ):

        print()
        print("-" * 100)
        print(candidate_name)
        print("-" * 100)

        oof_prob = np.zeros(
            len(y),
            dtype=np.float64,
        )

        oof_pred = np.zeros(
            len(y),
            dtype=np.int64,
        )

        per_video = {}

        for held_group in sorted(
            np.unique(groups)
        ):

            train_mask = (
                groups != held_group
            )

            test_mask = (
                groups == held_group
            )

            model.fit(
                X[train_mask],
                y[train_mask],
            )

            prob = (
                model.predict_proba(
                    X[test_mask]
                )[:, 1]
            )

            pred = (
                prob >= 0.5
            ).astype(
                np.int64
            )

            oof_prob[
                test_mask
            ] = prob

            oof_pred[
                test_mask
            ] = pred

            video_name = (
                VIDEOS[
                    int(held_group)
                ]["name"]
            )

            gt = int(
                VIDEOS[
                    int(held_group)
                ]["label"]
            )

            acc = float(
                np.mean(
                    pred == gt
                )
            )

            per_video[
                video_name
            ] = {
                "ground_truth":
                    (
                        "PRONE"
                        if gt == 1
                        else "SAFE"
                    ),

                "n":
                    int(
                        np.sum(
                            test_mask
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
                f"{video_name:24s}"
                f" GT="
                f"{'PRONE' if gt else 'SAFE':5s}"
                f" Acc={acc:.4f}"
                f" meanP="
                f"{np.mean(prob):.4f}"
            )

        tn, fp, fn, tp = (
            confusion_matrix(
                y,
                oof_pred,
                labels=[0, 1],
            ).ravel()
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp)
            else 0.0
        )

        sensitivity = (
            tp / (tp + fn)
            if (tp + fn)
            else 0.0
        )

        ba = balanced_accuracy_score(
            y,
            oof_pred,
        )

        worst_video = min(
            x["accuracy"]
            for x in per_video.values()
        )

        candidate_results[
            candidate_name
        ] = {
            "balanced_accuracy":
                float(ba),

            "specificity":
                float(
                    specificity
                ),

            "sensitivity":
                float(
                    sensitivity
                ),

            "tn":
                int(tn),

            "fp":
                int(fp),

            "fn":
                int(fn),

            "tp":
                int(tp),

            "worst_video_accuracy":
                float(
                    worst_video
                ),

            "per_video":
                per_video,
        }

        print()
        print(
            "BA       :",
            f"{ba:.4f}",
        )

        print(
            "Sensitivity:",
            f"{sensitivity:.4f}",
        )

        print(
            "Specificity:",
            f"{specificity:.4f}",
        )

        print(
            "Worst video:",
            f"{worst_video:.4f}",
        )

        for i in range(
            len(y)
        ):

            all_oof_rows.append({
                "candidate":
                    candidate_name,

                "group":
                    int(
                        groups[i]
                    ),

                "video":
                    VIDEOS[
                        int(groups[i])
                    ]["name"],

                "ground_truth":
                    int(
                        y[i]
                    ),

                "p_prone":
                    float(
                        oof_prob[i]
                    ),

                "prediction":
                    int(
                        oof_pred[i]
                    ),
            })

    # ========================================================
    # SELECT CANDIDATE
    # Priority:
    # 1. Balanced accuracy
    # 2. Worst-video accuracy
    # 3. Prefer simpler candidate when tied
    # ========================================================

    preference = {
        "LOGREG_C0.1": 4,
        "LOGREG_C1": 3,
        "RBF_C1": 2,
        "RBF_C10": 1,
    }

    selected_name = max(
        candidate_results,
        key=lambda name: (
            candidate_results[
                name
            ][
                "balanced_accuracy"
            ],
            candidate_results[
                name
            ][
                "worst_video_accuracy"
            ],
            preference[
                name
            ],
        ),
    )

    selected_result = (
        candidate_results[
            selected_name
        ]
    )

    print()
    print("=" * 100)
    print("SELECTED CANDIDATE")
    print("=" * 100)

    print(
        "Model:",
        selected_name,
    )

    print(
        "OOF BA:",
        selected_result[
            "balanced_accuracy"
        ],
    )

    print(
        "OOF sensitivity:",
        selected_result[
            "sensitivity"
        ],
    )

    print(
        "OOF specificity:",
        selected_result[
            "specificity"
        ],
    )

    print(
        "Worst video:",
        selected_result[
            "worst_video_accuracy"
        ],
    )

    # ========================================================
    # REFIT ALL DEVELOPMENT DATA
    # ========================================================

    final_model = (
        make_candidates()[
            selected_name
        ]
    )

    final_model.fit(
        X,
        y,
    )

    MODEL_PATH = (
        MODEL_DIR
        / "real_infant_posture_v1.joblib"
    )

    joblib.dump(
        final_model,
        MODEL_PATH,
    )

    model_sha = sha256(
        MODEL_PATH
    )

    # ========================================================
    # WRITE RESULTS
    # ========================================================

    summary = {
        "step":
            "STEP232C",

        "scope":
            "REAL_INFANT_DEVELOPMENT_ONLY",

        "fresh_test2_used":
            False,

        "feature":
            "RTMPOSE_POSE_187",

        "feature_dim":
            187,

        "decision_threshold":
            0.5,

        "split":
            "LEAVE_ONE_VIDEO_OUT",

        "samples_per_video_target":
            SAMPLES_PER_VIDEO,

        "selected_candidate":
            selected_name,

        "selected_metrics":
            selected_result,

        "all_candidates":
            candidate_results,

        "development_videos":
            VIDEOS,

        "model_path":
            str(
                MODEL_PATH
            ),

        "model_sha256":
            model_sha,
    }

    SUMMARY_PATH = (
        RESULT_DIR
        / "step232c_summary.json"
    )

    SUMMARY_PATH.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with (
        RESULT_DIR
        / "step232c_oof_predictions.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        fields = [
            "candidate",
            "group",
            "video",
            "ground_truth",
            "p_prone",
            "prediction",
        ]

        w = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        w.writeheader()

        w.writerows(
            all_oof_rows
        )

    lock = {
        "step":
            "STEP232C_LOCK",

        "model":
            str(
                MODEL_PATH
            ),

        "sha256":
            model_sha,

        "selected_candidate":
            selected_name,

        "feature":
            "RTMPOSE_POSE_187",

        "threshold":
            0.5,

        "temporal_policy": {
            "confirm_prone":
                "3 consecutive PRONE",

            "clear_safe":
                "3 consecutive SAFE",
        },

        "important":
            [
                "test2 was not used for training",
                "test2 was not used for model selection",
                "test2 was not used for threshold tuning",
                "do not retune after opening fresh test",
            ],
    }

    LOCK_PATH = (
        LOCK_DIR
        / "STEP232C_REAL_INFANT_POSTURE_V1_LOCK.json"
    )

    LOCK_PATH.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 100)
    print("STEP232C FINAL")
    print("=" * 100)

    print(
        "SELECTED:",
        selected_name,
    )

    print(
        "OOF BA:",
        f"{selected_result['balanced_accuracy']:.4f}",
    )

    print(
        "Sensitivity:",
        f"{selected_result['sensitivity']:.4f}",
    )

    print(
        "Specificity:",
        f"{selected_result['specificity']:.4f}",
    )

    print(
        "Worst video:",
        f"{selected_result['worst_video_accuracy']:.4f}",
    )

    print(
        "MODEL:",
        MODEL_PATH,
    )

    print(
        "SHA256:",
        model_sha,
    )

    print(
        "LOCK:",
        LOCK_PATH,
    )

    print(
        "FRESH TEST2:",
        "UNTOUCHED",
    )


if __name__ == "__main__":
    main()
