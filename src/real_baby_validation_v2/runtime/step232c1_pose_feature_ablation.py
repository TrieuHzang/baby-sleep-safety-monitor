from pathlib import Path

import numpy as np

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

NPZ = (
    ROOT
    / "results"
    / "step232c"
    / "step232c_features.npz"
)

d = np.load(NPZ)

X = d["X"]
y = d["y"]
groups = d["groups"]

features = {
    "FULL187":
        X,

    "SCORE17":
        X[:, 0:17],

    "XY34":
        X[:, 17:51],

    "DIST136":
        X[:, 51:187],

    "SCORE_DIST153":
        np.concatenate(
            [
                X[:, 0:17],
                X[:, 51:187],
            ],
            axis=1,
        ),
}

Cs = [
    0.01,
    0.1,
    1.0,
]

results = []


for feat_name, F in features.items():

    for C in Cs:

        oof = np.zeros(
            len(y),
            dtype=np.int64,
        )

        per_group = []

        for g in sorted(
            np.unique(groups)
        ):

            train = groups != g
            test = groups == g

            model = Pipeline([
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=C,
                        max_iter=5000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ])

            model.fit(
                F[train],
                y[train],
            )

            p = model.predict_proba(
                F[test]
            )[:, 1]

            pred = (
                p >= 0.5
            ).astype(
                np.int64
            )

            oof[test] = pred

            acc = float(
                np.mean(
                    pred == y[test]
                )
            )

            per_group.append(
                acc
            )

        tn, fp, fn, tp = (
            confusion_matrix(
                y,
                oof,
                labels=[0, 1],
            ).ravel()
        )

        sens = (
            tp / (tp + fn)
            if tp + fn
            else 0.0
        )

        spec = (
            tn / (tn + fp)
            if tn + fp
            else 0.0
        )

        ba = balanced_accuracy_score(
            y,
            oof,
        )

        worst = min(
            per_group
        )

        results.append(
            (
                ba,
                worst,
                feat_name,
                C,
                sens,
                spec,
            )
        )


results.sort(
    reverse=True
)

print("=" * 96)
print("STEP232C1 - POSE FEATURE ABLATION")
print("=" * 96)

print(
    f"{'FEATURE':18s}"
    f"{'C':>8s}"
    f"{'BA':>10s}"
    f"{'SENS':>10s}"
    f"{'SPEC':>10s}"
    f"{'WORST':>10s}"
)

print("-" * 96)

for (
    ba,
    worst,
    name,
    C,
    sens,
    spec,
) in results:

    print(
        f"{name:18s}"
        f"{C:8.2g}"
        f"{ba:10.4f}"
        f"{sens:10.4f}"
        f"{spec:10.4f}"
        f"{worst:10.4f}"
    )

print()
print("=" * 96)

best = results[0]

print(
    "BEST:",
    best[2],
    "C=",
    best[3],
)

print(
    "BA:",
    f"{best[0]:.4f}",
)

print(
    "WORST:",
    f"{best[1]:.4f}",
)

print()
print("FRESH TEST2: UNTOUCHED")
