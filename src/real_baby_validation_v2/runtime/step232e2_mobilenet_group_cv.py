from pathlib import Path
import csv
import hashlib
import json
import random

import numpy as np
import torch
import torch.nn as nn

from PIL import Image

from torch.utils.data import (
    Dataset,
    DataLoader,
)

from torchvision.models import (
    mobilenet_v3_small,
)

from torchvision.transforms import (
    Compose,
    Resize,
    RandomHorizontalFlip,
    ColorJitter,
    RandomErasing,
    ToTensor,
    Normalize,
)

from sklearn.model_selection import (
    StratifiedGroupKFold,
)

from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/home/pi4/real_baby_validation_v2"
)

MANIFEST = (
    ROOT
    / "results"
    / "step232e1"
    / "step232e1_manifest.csv"
)

EXPECTED_MANIFEST_SHA = (
    "884c918b7bc5a1c8a2288e3c82106fc"
    "af4ed06f0ba21275b229c909d3953fd40"
)

PRETRAINED = Path(
    "/home/pi4/baby_monitor_v2_2_candidate/"
    "models/posture/"
    "mobilenet_v3_small_imagenet1k_v1.pth"
)

RESULT_DIR = (
    ROOT
    / "results"
    / "step232e2"
)

MODEL_DIR = (
    ROOT
    / "models"
)

LOCK_DIR = (
    ROOT
    / "locks"
)


# ============================================================
# FIXED RECIPE
# ============================================================

SEED = 42

N_SPLITS = 4

BATCH_SIZE = 8

STAGE1_EPOCHS = 4
STAGE2_EPOCHS = 8

LR_STAGE1 = 1e-3
LR_STAGE2 = 5e-5

WEIGHT_DECAY = 1e-4

THRESHOLD = 0.5

GATE_BA = 0.80
GATE_WORST = 0.60


# ============================================================
# UTILITIES
# ============================================================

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


def seed_all(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)


def freeze_bn(model):

    for m in model.modules():

        if isinstance(
            m,
            nn.modules.batchnorm._BatchNorm,
        ):
            m.eval()

            for p in m.parameters():
                p.requires_grad = False


# ============================================================
# QUARTER TURN
# ============================================================

class RandomQuarterTurn:

    def __call__(self, image):

        k = random.randint(
            0,
            3,
        )

        if k == 0:
            return image

        return image.rotate(
            90 * k,
            expand=True,
        )


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = Compose([
    RandomQuarterTurn(),

    RandomHorizontalFlip(
        p=0.5
    ),

    ColorJitter(
        brightness=0.18,
        contrast=0.18,
        saturation=0.10,
        hue=0.02,
    ),

    # Direct resize, no padding.
    Resize(
        (224, 224)
    ),

    ToTensor(),

    Normalize(
        mean=[
            0.485,
            0.456,
            0.406,
        ],
        std=[
            0.229,
            0.224,
            0.225,
        ],
    ),

    RandomErasing(
        p=0.15,
        scale=(
            0.02,
            0.07,
        ),
        ratio=(
            0.5,
            2.0,
        ),
        value="random",
    ),
])


eval_transform = Compose([
    Resize(
        (224, 224)
    ),

    ToTensor(),

    Normalize(
        mean=[
            0.485,
            0.456,
            0.406,
        ],
        std=[
            0.229,
            0.224,
            0.225,
        ],
    ),
])


# ============================================================
# DATASET
# ============================================================

class PostureDataset(Dataset):

    def __init__(
        self,
        rows,
        transform,
    ):

        self.rows = rows
        self.transform = transform

    def __len__(self):

        return len(
            self.rows
        )

    def __getitem__(
        self,
        index,
    ):

        row = self.rows[
            index
        ]

        image = Image.open(
            row["crop_path"]
        ).convert(
            "RGB"
        )

        image = self.transform(
            image
        )

        label = int(
            row["label_id"]
        )

        return (
            image,
            label,
            row["video"],
            row["crop_path"],
        )


# ============================================================
# MODEL
# ============================================================

def build_model():

    model = mobilenet_v3_small(
        weights=None
    )

    state = torch.load(
        PRETRAINED,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    in_features = (
        model.classifier[3]
        .in_features
    )

    model.classifier[3] = (
        nn.Linear(
            in_features,
            2,
        )
    )

    return model


def set_stage1(model):

    for p in model.parameters():
        p.requires_grad = False

    for p in (
        model.classifier.parameters()
    ):
        p.requires_grad = True


def set_stage2(model):

    for p in model.parameters():
        p.requires_grad = False

    # Last 3 MobileNet feature blocks.
    for block in (
        model.features[-3:]
    ):
        for p in block.parameters():
            p.requires_grad = True

    for p in (
        model.classifier.parameters()
    ):
        p.requires_grad = True

    # Keep BN frozen.
    freeze_bn(
        model
    )


# ============================================================
# TRAINING
# ============================================================

def train_epochs(
    model,
    loader,
    criterion,
    optimizer,
    epochs,
    stage_name,
):

    for epoch in range(
        1,
        epochs + 1,
    ):

        model.train()

        freeze_bn(
            model
        )

        total_loss = 0.0
        correct = 0
        count = 0

        for images, labels, _, _ in loader:

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                images
            )

            loss = criterion(
                logits,
                labels
            )

            loss.backward()

            optimizer.step()

            total_loss += (
                float(
                    loss.item()
                )
                * len(labels)
            )

            pred = torch.argmax(
                logits,
                dim=1,
            )

            correct += int(
                torch.sum(
                    pred == labels
                ).item()
            )

            count += len(
                labels
            )

        mean_loss = (
            total_loss / count
        )

        acc = (
            correct / count
        )

        print(
            f"  {stage_name}"
            f" epoch={epoch:02d}/{epochs}"
            f" loss={mean_loss:.5f}"
            f" train_acc={acc:.4f}"
        )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model,
    loader,
):

    model.eval()

    probs = []
    labels_all = []
    videos_all = []
    paths_all = []

    with torch.inference_mode():

        for (
            images,
            labels,
            videos,
            paths,
        ) in loader:

            logits = model(
                images
            )

            p = torch.softmax(
                logits,
                dim=1,
            )[:, 1]

            probs.extend(
                p.cpu()
                .numpy()
                .tolist()
            )

            labels_all.extend(
                labels.cpu()
                .numpy()
                .tolist()
            )

            videos_all.extend(
                list(videos)
            )

            paths_all.extend(
                list(paths)
            )

    return (
        np.asarray(
            probs,
            dtype=np.float64,
        ),
        np.asarray(
            labels_all,
            dtype=np.int64,
        ),
        videos_all,
        paths_all,
    )


# ============================================================
# LOAD MANIFEST
# ============================================================

def load_manifest():

    actual_sha = sha256(
        MANIFEST
    )

    print(
        "Manifest SHA:",
        actual_sha,
    )

    if (
        actual_sha
        != EXPECTED_MANIFEST_SHA
    ):

        raise RuntimeError(
            "STEP232E1 manifest SHA mismatch"
        )

    rows = []

    with MANIFEST.open(
        encoding="utf-8",
    ) as f:

        reader = csv.DictReader(
            f
        )

        for row in reader:

            label_id = (
                0
                if row["label"] == "SAFE"
                else 1
            )

            row[
                "label_id"
            ] = label_id

            rows.append(
                row
            )

    return rows


# ============================================================
# MAIN
# ============================================================

def main():

    seed_all(
        SEED
    )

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
        "STEP232E2 - MOBILENETV3-SMALL "
        "VIDEO-GROUP CROSS VALIDATION"
    )
    print("=" * 100)

    print(
        "Input      : exact Baby V4 bbox"
    )

    print(
        "Image      : direct resize 224x224"
    )

    print(
        "Stage 1    : head only, 4 epochs"
    )

    print(
        "Stage 2    : last 3 blocks, 8 epochs"
    )

    print(
        "Threshold  : 0.5"
    )

    print(
        "Validation : 4-fold StratifiedGroupKFold"
    )

    print(
        "FRESH test2: UNTOUCHED"
    )

    print()

    rows = load_manifest()

    y = np.asarray(
        [
            r["label_id"]
            for r in rows
        ],
        dtype=np.int64,
    )

    groups = np.asarray(
        [
            r["video"]
            for r in rows
        ],
    )

    print(
        "Samples:",
        len(
            rows
        ),
    )

    print(
        "SAFE   :",
        int(
            np.sum(
                y == 0
            )
        ),
    )

    print(
        "PRONE  :",
        int(
            np.sum(
                y == 1
            )
        ),
    )

    print(
        "Videos :",
        len(
            np.unique(
                groups
            )
        ),
    )

    print()

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    oof_prob = np.zeros(
        len(rows),
        dtype=np.float64,
    )

    oof_pred = np.zeros(
        len(rows),
        dtype=np.int64,
    )

    oof_seen = np.zeros(
        len(rows),
        dtype=bool,
    )

    fold_info = []

    # ========================================================
    # 4-FOLD GROUP CV
    # ========================================================

    for fold, (
        train_idx,
        val_idx,
    ) in enumerate(
        splitter.split(
            np.zeros(
                len(rows)
            ),
            y,
            groups,
        ),
        start=1,
    ):

        seed_all(
            SEED + fold
        )

        print("=" * 100)
        print(
            f"FOLD {fold}/{N_SPLITS}"
        )
        print("=" * 100)

        train_videos = sorted(
            set(
                groups[
                    train_idx
                ]
            )
        )

        val_videos = sorted(
            set(
                groups[
                    val_idx
                ]
            )
        )

        print(
            "TRAIN VIDEOS:",
            train_videos,
        )

        print(
            "VAL VIDEOS  :",
            val_videos,
        )

        train_rows = [
            rows[i]
            for i in train_idx
        ]

        val_rows = [
            rows[i]
            for i in val_idx
        ]

        train_ds = PostureDataset(
            train_rows,
            train_transform,
        )

        val_ds = PostureDataset(
            val_rows,
            eval_transform,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            drop_last=False,
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            drop_last=False,
        )

        model = build_model()

        # ---------------- STAGE 1 ----------------

        set_stage1(
            model
        )

        train_labels = y[
            train_idx
        ]

        n_safe = max(
            1,
            int(
                np.sum(
                    train_labels == 0
                )
            ),
        )

        n_prone = max(
            1,
            int(
                np.sum(
                    train_labels == 1
                )
            ),
        )

        n_total = (
            n_safe
            + n_prone
        )

        class_weights = torch.tensor(
            [
                n_total
                / (
                    2.0
                    * n_safe
                ),

                n_total
                / (
                    2.0
                    * n_prone
                ),
            ],
            dtype=torch.float32,
        )

        criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )

        optimizer = torch.optim.AdamW(
            filter(
                lambda p:
                    p.requires_grad,
                model.parameters(),
            ),
            lr=LR_STAGE1,
            weight_decay=WEIGHT_DECAY,
        )

        train_epochs(
            model,
            train_loader,
            criterion,
            optimizer,
            STAGE1_EPOCHS,
            "HEAD",
        )

        # ---------------- STAGE 2 ----------------

        set_stage2(
            model
        )

        optimizer = torch.optim.AdamW(
            filter(
                lambda p:
                    p.requires_grad,
                model.parameters(),
            ),
            lr=LR_STAGE2,
            weight_decay=WEIGHT_DECAY,
        )

        train_epochs(
            model,
            train_loader,
            criterion,
            optimizer,
            STAGE2_EPOCHS,
            "FT",
        )

        # ---------------- VAL ----------------

        (
            prob,
            gt,
            val_video_names,
            val_paths,
        ) = evaluate(
            model,
            val_loader,
        )

        pred = (
            prob
            >= THRESHOLD
        ).astype(
            np.int64
        )

        oof_prob[
            val_idx
        ] = prob

        oof_pred[
            val_idx
        ] = pred

        oof_seen[
            val_idx
        ] = True

        fold_ba = (
            balanced_accuracy_score(
                gt,
                pred,
            )
        )

        print()
        print(
            f"FOLD {fold} BA="
            f"{fold_ba:.4f}"
        )

        fold_info.append({
            "fold":
                fold,

            "train_videos":
                train_videos,

            "val_videos":
                val_videos,

            "balanced_accuracy":
                float(
                    fold_ba
                ),
        })

        del model

    if not np.all(
        oof_seen
    ):
        raise RuntimeError(
            "OOF coverage incomplete"
        )

    # ========================================================
    # GLOBAL OOF METRICS
    # ========================================================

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
        tp
        / (
            tp + fn
        )
    )

    specificity = (
        tn
        / (
            tn + fp
        )
    )

    ba = balanced_accuracy_score(
        y,
        oof_pred,
    )

    # ========================================================
    # PER VIDEO
    # ========================================================

    per_video = {}

    for video in sorted(
        np.unique(
            groups
        )
    ):

        mask = (
            groups == video
        )

        gt_video = int(
            y[
                mask
            ][0]
        )

        acc = float(
            np.mean(
                oof_pred[
                    mask
                ]
                ==
                y[
                    mask
                ]
            )
        )

        mean_p = float(
            np.mean(
                oof_prob[
                    mask
                ]
            )
        )

        per_video[
            str(
                video
            )
        ] = {
            "ground_truth":
                (
                    "PRONE"
                    if gt_video
                    else "SAFE"
                ),

            "n":
                int(
                    np.sum(
                        mask
                    )
                ),

            "accuracy":
                acc,

            "mean_p_prone":
                mean_p,
        }

    worst = min(
        x[
            "accuracy"
        ]
        for x in per_video.values()
    )

    print()
    print("=" * 100)
    print(
        "STEP232E2 PER-VIDEO OOF"
    )
    print("=" * 100)

    for video, r in (
        per_video.items()
    ):

        print(
            f"{video:22s}"
            f" GT={r['ground_truth']:5s}"
            f" N={r['n']:2d}"
            f" Acc={r['accuracy']:.4f}"
            f" meanP={r['mean_p_prone']:.4f}"
        )

    status = (
        "PASS"
        if (
            ba >= GATE_BA
            and
            worst >= GATE_WORST
        )
        else "REVIEW"
    )

    print()
    print("=" * 100)
    print(
        "STEP232E2 SUMMARY"
    )
    print("=" * 100)

    print(
        "Balanced accuracy :",
        f"{ba:.4f}",
    )

    print(
        "Sensitivity       :",
        f"{sensitivity:.4f}",
    )

    print(
        "Specificity       :",
        f"{specificity:.4f}",
    )

    print(
        "Worst video       :",
        f"{worst:.4f}",
    )

    print(
        "STATUS            :",
        status,
    )

    print(
        "FRESH test2       : UNTOUCHED"
    )

    summary = {
        "step":
            "STEP232E2",

        "status":
            status,

        "manifest_sha256":
            EXPECTED_MANIFEST_SHA,

        "architecture":
            "MobileNetV3-Small",

        "input":
            "EXACT_BABY_V4_BBOX",

        "image_size":
            224,

        "threshold":
            THRESHOLD,

        "cv":
            "4-fold StratifiedGroupKFold by source video",

        "fixed_recipe": {
            "stage1_epochs":
                STAGE1_EPOCHS,

            "stage2_epochs":
                STAGE2_EPOCHS,

            "lr_stage1":
                LR_STAGE1,

            "lr_stage2":
                LR_STAGE2,

            "batch_size":
                BATCH_SIZE,

            "bn_frozen":
                True,

            "quarter_turn":
                True,

            "horizontal_flip":
                True,

            "color_jitter":
                True,

            "random_erasing":
                True,
        },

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

        "per_video":
            per_video,

        "folds":
            fold_info,

        "fresh_test2_used":
            False,
    }

    summary_path = (
        RESULT_DIR
        / "step232e2_summary.json"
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
    # REFIT ONLY IF CV GATE PASSES
    # ========================================================

    if status != "PASS":

        print()
        print(
            "NO FINAL MODEL CREATED."
        )

        return

    print()
    print("=" * 100)
    print(
        "REFIT FULL DEVELOPMENT SET"
    )
    print("=" * 100)

    seed_all(
        SEED + 100
    )

    full_ds = PostureDataset(
        rows,
        train_transform,
    )

    full_loader = DataLoader(
        full_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    model = build_model()

    # Full class weights.
    n_safe = max(
        1,
        int(
            np.sum(
                y == 0
            )
        ),
    )

    n_prone = max(
        1,
        int(
            np.sum(
                y == 1
            )
        ),
    )

    n_total = (
        n_safe
        + n_prone
    )

    class_weights = torch.tensor(
        [
            n_total
            / (
                2.0
                * n_safe
            ),

            n_total
            / (
                2.0
                * n_prone
            ),
        ],
        dtype=torch.float32,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Stage 1
    set_stage1(
        model
    )

    optimizer = torch.optim.AdamW(
        filter(
            lambda p:
                p.requires_grad,
            model.parameters(),
        ),
        lr=LR_STAGE1,
        weight_decay=WEIGHT_DECAY,
    )

    train_epochs(
        model,
        full_loader,
        criterion,
        optimizer,
        STAGE1_EPOCHS,
        "FULL_HEAD",
    )

    # Stage 2
    set_stage2(
        model
    )

    optimizer = torch.optim.AdamW(
        filter(
            lambda p:
                p.requires_grad,
            model.parameters(),
        ),
        lr=LR_STAGE2,
        weight_decay=WEIGHT_DECAY,
    )

    train_epochs(
        model,
        full_loader,
        criterion,
        optimizer,
        STAGE2_EPOCHS,
        "FULL_FT",
    )

    model_path = (
        MODEL_DIR
        / "real_infant_posture_v4.pt"
    )

    torch.save(
        model.state_dict(),
        model_path,
    )

    model_sha = sha256(
        model_path
    )

    lock = {
        "step":
            "STEP232E2_LOCK",

        "status":
            "LOCKED_BEFORE_FRESH_TEST",

        "model":
            str(
                model_path
            ),

        "sha256":
            model_sha,

        "architecture":
            "MobileNetV3-Small",

        "input":
            "EXACT_BABY_V4_BBOX",

        "image_size":
            224,

        "threshold":
            0.5,

        "temporal": {
            "confirm_prone":
                3,

            "clear_safe":
                3,
        },

        "development_ba":
            float(
                ba
            ),

        "development_worst_video":
            float(
                worst
            ),

        "fresh_test2_used":
            False,

        "no_retune_after_test":
            True,
    }

    lock_path = (
        LOCK_DIR
        / "STEP232E2_REAL_INFANT_POSTURE_V4_LOCK.json"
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
    print("=" * 100)
    print(
        "STEP232E2 FINAL CANDIDATE"
    )
    print("=" * 100)

    print(
        "MODEL :",
        model_path,
    )

    print(
        "SHA256:",
        model_sha,
    )

    print(
        "LOCK  :",
        lock_path,
    )

    print(
        "FRESH test2: STILL UNTOUCHED"
    )


if __name__ == "__main__":
    main()
