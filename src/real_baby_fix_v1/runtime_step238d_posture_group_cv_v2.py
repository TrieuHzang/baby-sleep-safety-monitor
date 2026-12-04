#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import copy
import csv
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
    MobileNet_V3_Small_Weights,
)

from torchvision import transforms

from sklearn.model_selection import (
    StratifiedGroupKFold,
)

from sklearn.metrics import (
    balanced_accuracy_score,
    recall_score,
    confusion_matrix,
    accuracy_score,
)


# ============================================================
# CONFIG
# ============================================================

SEED = 20261004

ROOT = Path(
    "/home/pi4/real_baby_fix_v1"
)

DATA_ROOT = (
    ROOT
    / "data"
    / "real_infant_posture_canonical_v1"
    / "data"
)

OUT = (
    ROOT
    / "results"
    / "step238d_posture_group_cv_v2"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

N_SPLITS = 4

BATCH_SIZE = 16

STAGE1_EPOCHS = 5
STAGE2_EPOCHS = 15

LR_STAGE1 = 1e-3
LR_STAGE2 = 1e-4

WEIGHT_DECAY = 1e-4

PATIENCE = 5

DEVICE = torch.device(
    "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(
    max(
        1,
        min(
            4,
            torch.get_num_threads(),
        ),
    )
)


# ============================================================
# TRANSFORMS
# ============================================================

weights = (
    MobileNet_V3_Small_Weights
    .IMAGENET1K_V1
)

mean = (
    weights
    .transforms()
    .mean
)

std = (
    weights
    .transforms()
    .std
)

train_transform = transforms.Compose([
    transforms.Resize(
        (224, 224)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.ColorJitter(
        brightness=0.18,
        contrast=0.18,
        saturation=0.12,
        hue=0.02,
    ),

    transforms.RandomGrayscale(
        p=0.10
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=mean,
        std=std,
    ),

    transforms.RandomErasing(
        p=0.15,
        scale=(
            0.02,
            0.08,
        ),
        ratio=(
            0.5,
            2.0,
        ),
        value="random",
    ),
])

val_transform = transforms.Compose([
    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=mean,
        std=std,
    ),
])


# ============================================================
# DATASET
# ============================================================

class PostureDataset(Dataset):

    def __init__(
        self,
        records,
        transform,
    ):

        self.records = records
        self.transform = transform

    def __len__(self):

        return len(
            self.records
        )

    def __getitem__(
        self,
        idx,
    ):

        record = (
            self.records[idx]
        )

        image = (
            Image
            .open(
                record["path"]
            )
            .convert("RGB")
        )

        image = self.transform(
            image
        )

        return (
            image,
            int(
                record["label"]
            ),
            int(
                record["index"]
            ),
        )


# ============================================================
# MODEL
# ============================================================

def build_model():

    model = (
        mobilenet_v3_small(
            weights=weights
        )
    )

    in_features = (
        model
        .classifier[3]
        .in_features
    )

    model.classifier[3] = (
        nn.Linear(
            in_features,
            2,
        )
    )

    return model


def freeze_backbone(
    model,
):

    for p in model.parameters():
        p.requires_grad = False

    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_last_blocks(
    model,
):

    for p in model.parameters():
        p.requires_grad = False

    for p in model.classifier.parameters():
        p.requires_grad = True

    blocks = list(
        model.features.children()
    )

    for block in blocks[-3:]:

        for p in block.parameters():
            p.requires_grad = True


# ============================================================
# TRAIN / EVAL
# ============================================================

def class_weights(
    records,
):

    counts = np.bincount(
        [
            r["label"]
            for r in records
        ],
        minlength=2,
    )

    total = counts.sum()

    w = (
        total
        /
        (
            2.0
            * counts
        )
    )

    return torch.tensor(
        w,
        dtype=torch.float32,
        device=DEVICE,
    )


def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
):

    training = (
        optimizer
        is not None
    )

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    y_true = []
    y_pred = []
    y_prob = []
    indices = []

    context = (
        torch.enable_grad()
        if training
        else torch.no_grad()
    )

    with context:

        for (
            images,
            labels,
            batch_indices,
        ) in loader:

            images = images.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            logits = model(
                images
            )

            loss = criterion(
                logits,
                labels,
            )

            if training:

                loss.backward()

                optimizer.step()

            probs = (
                torch.softmax(
                    logits,
                    dim=1,
                )[:, 1]
            )

            preds = (
                logits.argmax(
                    dim=1
                )
            )

            total_loss += (
                float(
                    loss.item()
                )
                * images.size(0)
            )

            y_true.extend(
                labels
                .cpu()
                .numpy()
                .tolist()
            )

            y_pred.extend(
                preds
                .cpu()
                .numpy()
                .tolist()
            )

            y_prob.extend(
                probs
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

            indices.extend(
                batch_indices
                .numpy()
                .tolist()
            )

    mean_loss = (
        total_loss
        / len(loader.dataset)
    )

    ba = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    return {
        "loss":
            mean_loss,

        "ba":
            float(ba),

        "y_true":
            y_true,

        "y_pred":
            y_pred,

        "y_prob":
            y_prob,

        "indices":
            indices,
    }


def fit_stage(
    *,
    model,
    train_loader,
    val_loader,
    criterion,
    lr,
    epochs,
    stage_name,
):

    optimizer = torch.optim.AdamW(
        [
            p
            for p in model.parameters()
            if p.requires_grad
        ],
        lr=lr,
        weight_decay=WEIGHT_DECAY,
    )

    best_state = copy.deepcopy(
        model.state_dict()
    )

    best_ba = -1.0
    bad_epochs = 0

    history = []

    for epoch in range(
        1,
        epochs + 1,
    ):

        train_result = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_result = run_epoch(
            model,
            val_loader,
            criterion,
            None,
        )

        print(
            f"{stage_name} "
            f"epoch={epoch:02d} "
            f"train_loss="
            f"{train_result['loss']:.4f} "
            f"train_BA="
            f"{train_result['ba']:.4f} "
            f"val_loss="
            f"{val_result['loss']:.4f} "
            f"val_BA="
            f"{val_result['ba']:.4f}"
        )

        history.append({
            "stage":
                stage_name,

            "epoch":
                epoch,

            "train_loss":
                train_result[
                    "loss"
                ],

            "train_ba":
                train_result[
                    "ba"
                ],

            "val_loss":
                val_result[
                    "loss"
                ],

            "val_ba":
                val_result[
                    "ba"
                ],
        })

        if (
            val_result["ba"]
            >
            best_ba + 1e-6
        ):

            best_ba = (
                val_result["ba"]
            )

            best_state = copy.deepcopy(
                model.state_dict()
            )

            bad_epochs = 0

        else:

            bad_epochs += 1

        if (
            bad_epochs
            >= PATIENCE
        ):

            print(
                f"{stage_name}: "
                "early stopping"
            )

            break

    model.load_state_dict(
        best_state
    )

    return (
        model,
        history,
    )


# ============================================================
# LOAD RECORDS
# ============================================================

def load_records():

    records = []

    index = 0

    for (
        label_name,
        label,
    ) in [
        (
            "safe",
            0,
        ),
        (
            "prone",
            1,
        ),
    ]:

        for session_dir in sorted(
            (
                DATA_ROOT
                / label_name
            ).iterdir()
        ):

            if not session_dir.is_dir():
                continue

            session = (
                session_dir.name
            )

            for path in sorted(
                session_dir.glob(
                    "*.jpg"
                )
            ):

                records.append({
                    "index":
                        index,

                    "path":
                        str(path),

                    "label":
                        label,

                    "label_name":
                        label_name,

                    "session":
                        session,
                })

                index += 1

    return records


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "STEP238D-B - REAL INFANT POSTURE "
        "MOBILENETV3 GROUPED CV"
    )
    print("=" * 100)

    records = load_records()

    print(
        "Images:",
        len(records),
    )

    y = np.asarray(
        [
            r["label"]
            for r in records
        ],
        dtype=np.int64,
    )

    groups = np.asarray(
        [
            r["session"]
            for r in records
        ]
    )

    X = np.arange(
        len(records)
    )

    print(
        "SAFE :",
        int(
            np.sum(
                y == 0
            )
        ),
    )

    print(
        "PRONE:",
        int(
            np.sum(
                y == 1
            )
        ),
    )

    print(
        "Sessions:",
        len(
            np.unique(
                groups
            )
        ),
    )

    splitter = (
        StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=SEED,
        )
    )

    oof_rows = []

    fold_summaries = []

    all_histories = []

    for fold, (
        train_idx,
        val_idx,
    ) in enumerate(
        splitter.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):

        print()
        print("=" * 100)
        print(
            f"FOLD {fold}/{N_SPLITS}"
        )
        print("=" * 100)

        train_records = [
            records[i]
            for i in train_idx
        ]

        val_records = [
            records[i]
            for i in val_idx
        ]

        train_sessions = sorted(
            set(
                r["session"]
                for r in train_records
            )
        )

        val_sessions = sorted(
            set(
                r["session"]
                for r in val_records
            )
        )

        print(
            "TRAIN SESSIONS:",
            train_sessions,
        )

        print(
            "VAL SESSIONS  :",
            val_sessions,
        )

        train_dataset = (
            PostureDataset(
                train_records,
                train_transform,
            )
        )

        val_dataset = (
            PostureDataset(
                val_records,
                val_transform,
            )
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        model = build_model().to(
            DEVICE
        )

        weights_tensor = (
            class_weights(
                train_records
            )
        )

        criterion = (
            nn.CrossEntropyLoss(
                weight=weights_tensor
            )
        )

        # ----------------------------------------------------
        # Stage 1: classifier only
        # ----------------------------------------------------

        freeze_backbone(
            model
        )

        (
            model,
            hist1,
        ) = fit_stage(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            lr=LR_STAGE1,
            epochs=STAGE1_EPOCHS,
            stage_name="HEAD",
        )

        # Save the actual best Stage-1 candidate.
        stage1_state = copy.deepcopy(
            model.state_dict()
        )

        stage1_result = run_epoch(
            model,
            val_loader,
            criterion,
            None,
        )

        stage1_ba = float(
            stage1_result["ba"]
        )

        print(
            "BEST HEAD BA:",
            f"{stage1_ba:.4f}",
        )

        # ----------------------------------------------------
        # Stage 2:
        # classifier + last 3 feature blocks
        # ----------------------------------------------------

        unfreeze_last_blocks(
            model
        )

        (
            model,
            hist2,
        ) = fit_stage(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            lr=LR_STAGE2,
            epochs=STAGE2_EPOCHS,
            stage_name="FINETUNE",
        )

        stage2_result = run_epoch(
            model,
            val_loader,
            criterion,
            None,
        )

        stage2_ba = float(
            stage2_result["ba"]
        )

        print(
            "BEST FINETUNE BA:",
            f"{stage2_ba:.4f}",
        )

        # ----------------------------------------------------
        # Select the best candidate ACROSS BOTH stages.
        #
        # If fine-tuning does not strictly improve grouped
        # validation BA, keep the simpler Stage-1 model.
        # ----------------------------------------------------

        if (
            stage2_ba
            <=
            stage1_ba + 1e-6
        ):

            model.load_state_dict(
                stage1_state
            )

            selected_stage = (
                "HEAD"
            )

            selected_ba = (
                stage1_ba
            )

        else:

            selected_stage = (
                "FINETUNE"
            )

            selected_ba = (
                stage2_ba
            )

        print(
            "SELECTED STAGE:",
            selected_stage,
        )

        print(
            "SELECTED BA   :",
            f"{selected_ba:.4f}",
        )

        history = (
            hist1
            + hist2
        )

        for row in history:

            row["fold"] = fold

        all_histories.extend(
            history
        )

        # ----------------------------------------------------
        # Final validation for this fold
        # ----------------------------------------------------

        val_result = run_epoch(
            model,
            val_loader,
            criterion,
            None,
        )

        val_true = np.asarray(
            val_result[
                "y_true"
            ]
        )

        val_pred = np.asarray(
            val_result[
                "y_pred"
            ]
        )

        val_prob = np.asarray(
            val_result[
                "y_prob"
            ]
        )

        cm = confusion_matrix(
            val_true,
            val_pred,
            labels=[
                0,
                1,
            ],
        )

        tn, fp, fn, tp = (
            cm.ravel()
        )

        safe_recall = (
            tn
            /
            max(
                1,
                tn + fp,
            )
        )

        prone_recall = (
            tp
            /
            max(
                1,
                tp + fn,
            )
        )

        print()
        print(
            f"FOLD {fold} RESULT"
        )

        print(
            "BA           :",
            f"{val_result['ba']:.4f}",
        )

        print(
            "SAFE recall  :",
            f"{safe_recall:.4f}",
        )

        print(
            "PRONE recall :",
            f"{prone_recall:.4f}",
        )

        print(
            "CM           :",
            cm.tolist(),
        )

        # ----------------------------------------------------
        # Per-session performance
        # ----------------------------------------------------

        session_metrics = {}

        for session in val_sessions:

            positions = [
                j
                for j, original_idx
                in enumerate(
                    val_result[
                        "indices"
                    ]
                )
                if (
                    records[
                        original_idx
                    ][
                        "session"
                    ]
                    == session
                )
            ]

            st = val_true[
                positions
            ]

            sp = val_pred[
                positions
            ]

            acc = accuracy_score(
                st,
                sp,
            )

            session_metrics[
                session
            ] = float(
                acc
            )

            print(
                f"  session "
                f"{session:24s} "
                f"acc={acc:.4f} "
                f"n={len(positions)}"
            )

        fold_summaries.append({
            "fold":
                fold,

            "ba":
                float(
                    val_result[
                        "ba"
                    ]
                ),

            "safe_recall":
                float(
                    safe_recall
                ),

            "prone_recall":
                float(
                    prone_recall
                ),

            "val_sessions":
                val_sessions,

            "session_accuracy":
                session_metrics,
        })

        # ----------------------------------------------------
        # OOF predictions
        # ----------------------------------------------------

        for (
            original_idx,
            true_label,
            pred_label,
            p_prone,
        ) in zip(
            val_result[
                "indices"
            ],
            val_result[
                "y_true"
            ],
            val_result[
                "y_pred"
            ],
            val_result[
                "y_prob"
            ],
        ):

            record = records[
                original_idx
            ]

            oof_rows.append({
                "fold":
                    fold,

                "path":
                    record["path"],

                "session":
                    record["session"],

                "label":
                    true_label,

                "pred":
                    pred_label,

                "p_prone":
                    p_prone,
            })

        # Save fold checkpoint only for reproducibility.
        torch.save(
            model.state_dict(),
            OUT
            / f"fold_{fold}_best.pt",
        )

    # ========================================================
    # GLOBAL OOF
    # ========================================================

    oof_rows = sorted(
        oof_rows,
        key=lambda r:
            r["path"],
    )

    true = np.asarray(
        [
            r["label"]
            for r in oof_rows
        ]
    )

    pred = np.asarray(
        [
            r["pred"]
            for r in oof_rows
        ]
    )

    cm = confusion_matrix(
        true,
        pred,
        labels=[
            0,
            1,
        ],
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    ba = balanced_accuracy_score(
        true,
        pred,
    )

    safe_recall = (
        tn
        /
        max(
            1,
            tn + fp,
        )
    )

    prone_recall = (
        tp
        /
        max(
            1,
            tp + fn,
        )
    )

    per_session = {}

    for session in sorted(
        set(
            r["session"]
            for r in oof_rows
        )
    ):

        rows = [
            r
            for r in oof_rows
            if r[
                "session"
            ] == session
        ]

        acc = accuracy_score(
            [
                r["label"]
                for r in rows
            ],
            [
                r["pred"]
                for r in rows
            ],
        )

        per_session[
            session
        ] = float(
            acc
        )

    worst_session = min(
        per_session.items(),
        key=lambda x:
            x[1],
    )

    print()
    print("=" * 100)
    print(
        "STEP238D-B GLOBAL OOF RESULT"
    )
    print("=" * 100)

    print(
        "OOF Balanced Accuracy:",
        f"{ba:.4f}",
    )

    print(
        "SAFE recall          :",
        f"{safe_recall:.4f}",
    )

    print(
        "PRONE recall         :",
        f"{prone_recall:.4f}",
    )

    print(
        "Confusion matrix     :",
        cm.tolist(),
    )

    print()
    print(
        "PER-SESSION ACCURACY"
    )

    for (
        session,
        acc,
    ) in sorted(
        per_session.items()
    ):

        print(
            f"{session:24s} "
            f"{acc:.4f}"
        )

    print()
    print(
        "Worst session:",
        worst_session,
    )

    # ========================================================
    # ACCEPTANCE
    # ========================================================

    accepted = (
        ba >= 0.85
        and
        safe_recall >= 0.80
        and
        prone_recall >= 0.80
        and
        worst_session[1]
        >= 0.70
    )

    print()
    print(
        "DEVELOPMENT GATE:",
        (
            "PASS"
            if accepted
            else "REJECT"
        ),
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    with (
        OUT
        / "oof_predictions.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "fold",
                "path",
                "session",
                "label",
                "pred",
                "p_prone",
            ],
        )

        writer.writeheader()

        writer.writerows(
            oof_rows
        )

    with (
        OUT
        / "training_history.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "stage",
                "epoch",
                "train_loss",
                "train_ba",
                "val_loss",
                "val_ba",
                "fold",
            ],
        )

        writer.writeheader()

        writer.writerows(
            all_histories
        )

    summary = {
        "balanced_accuracy":
            float(ba),

        "safe_recall":
            float(
                safe_recall
            ),

        "prone_recall":
            float(
                prone_recall
            ),

        "confusion_matrix":
            cm.tolist(),

        "per_session_accuracy":
            per_session,

        "worst_session":
            {
                "name":
                    worst_session[0],

                "accuracy":
                    worst_session[1],
            },

        "folds":
            fold_summaries,

        "gate":
            (
                "PASS"
                if accepted
                else "REJECT"
            ),
    }

    (
        OUT
        / "step238d_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "Summary:",
        OUT
        / "step238d_summary.json",
    )


if __name__ == "__main__":
    main()
