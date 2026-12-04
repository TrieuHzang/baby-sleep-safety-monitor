from pathlib import Path
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


ROOT = Path("/home/pi4/real_baby_validation_v2")

d = np.load(
    ROOT / "results/step232c/step232c_features.npz"
)

X187 = d["X"]
y = d["y"]
groups = d["groups"]

NAMES = [
    "real_baby_safe_01",
    "real_baby_safe_02",
    "real_baby_prone_01",
    "real_baby_prone_02",
    "prone_tummy_01",
]

# ---------------------------------------------------------
# Recover score + normalized x/y
#
# feature:
# 0:17   = score
# 17:51  = [x*s, y*s] x 17
# ---------------------------------------------------------

scores = X187[:, 0:17]

weighted = X187[:, 17:51].reshape(
    -1, 17, 2
)

eps = 1e-6

xy = np.zeros_like(weighted)

valid = scores > eps

xy[:, :, 0] = (
    weighted[:, :, 0]
    / np.maximum(scores, eps)
)

xy[:, :, 1] = (
    weighted[:, :, 1]
    / np.maximum(scores, eps)
)

# clamp numerical oddities
xy = np.clip(xy, 0.0, 1.0)


def raw_xy():
    return weighted.reshape(
        len(y), 34
    )


def mirror_weighted(w, s):
    z = w.copy()

    # x' = 1 - x
    # x'*s = s - x*s
    z[:, :, 0] = (
        s - z[:, :, 0]
    )

    return z


def centered_xy():
    # body joints:
    # shoulders 5,6
    # hips 11,12
    # knees 13,14
    # ankles 15,16

    body = [
        5, 6,
        11, 12,
        13, 14,
        15, 16,
    ]

    out = []

    for n in range(len(y)):

        p = xy[n].copy()
        s = scores[n]

        w = np.maximum(
            s[body],
            0.05,
        )

        center = np.average(
            p[body],
            axis=0,
            weights=w,
        )

        q = p - center

        # scale using body RMS distance
        dist = np.sqrt(
            np.sum(
                q[body] ** 2,
                axis=1,
            )
        )

        scale = float(
            np.sqrt(
                np.mean(
                    dist ** 2
                )
            )
        )

        scale = max(
            scale,
            0.05,
        )

        q = q / scale

        # confidence-weight coordinates
        q = q * s[:, None]

        out.append(
            q.reshape(-1)
        )

    return np.asarray(
        out,
        dtype=np.float32,
    )


RAW = raw_xy()

MIRROR = mirror_weighted(
    weighted,
    scores,
).reshape(
    len(y), 34
)

CENTER = centered_xy()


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


def evaluate(mode):

    pred_all = np.zeros(
        len(y),
        dtype=np.int64,
    )

    prob_all = np.zeros(
        len(y),
        dtype=np.float64,
    )

    per_video = []

    for g in sorted(
        np.unique(groups)
    ):

        train = groups != g
        test = groups == g

        if mode == "RAW":

            Ftrain = RAW[train]

            model = make_model()

            model.fit(
                Ftrain,
                y[train],
            )

            p = model.predict_proba(
                RAW[test]
            )[:, 1]

        elif mode == "MIRROR_AUG_TTA":

            # Training includes both original
            # and horizontal mirror.
            Ftrain = np.concatenate(
                [
                    RAW[train],
                    MIRROR[train],
                ],
                axis=0,
            )

            Ytrain = np.concatenate(
                [
                    y[train],
                    y[train],
                ],
                axis=0,
            )

            model = make_model()

            model.fit(
                Ftrain,
                Ytrain,
            )

            p1 = model.predict_proba(
                RAW[test]
            )[:, 1]

            p2 = model.predict_proba(
                MIRROR[test]
            )[:, 1]

            # test-time mirror average
            p = (
                p1 + p2
            ) / 2.0

        elif mode == "CENTERED":

            model = make_model()

            model.fit(
                CENTER[train],
                y[train],
            )

            p = model.predict_proba(
                CENTER[test]
            )[:, 1]

        else:
            raise ValueError(mode)

        pred = (
            p >= 0.5
        ).astype(
            np.int64
        )

        pred_all[test] = pred
        prob_all[test] = p

        gt = int(
            y[test][0]
        )

        acc = float(
            np.mean(
                pred == y[test]
            )
        )

        per_video.append(
            acc
        )

        print(
            f"{NAMES[int(g)]:24s}"
            f" GT={'PRONE' if gt else 'SAFE':5s}"
            f" Acc={acc:.4f}"
            f" meanP={np.mean(p):.4f}"
            f" minP={np.min(p):.4f}"
            f" maxP={np.max(p):.4f}"
        )

    tn, fp, fn, tp = (
        confusion_matrix(
            y,
            pred_all,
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
        pred_all,
    )

    return (
        ba,
        sens,
        spec,
        min(per_video),
    )


print("=" * 100)
print("STEP232C2 - XY34 ROBUSTNESS")
print("=" * 100)

results = {}

for mode in [
    "RAW",
    "MIRROR_AUG_TTA",
    "CENTERED",
]:

    print()
    print("-" * 100)
    print(mode)
    print("-" * 100)

    results[mode] = evaluate(
        mode
    )

print()
print("=" * 100)
print("STEP232C2 SUMMARY")
print("=" * 100)

for mode, (
    ba,
    sens,
    spec,
    worst,
) in results.items():

    print(
        f"{mode:18s}"
        f" BA={ba:.4f}"
        f" Sens={sens:.4f}"
        f" Spec={spec:.4f}"
        f" Worst={worst:.4f}"
    )

print()
print("FRESH TEST2: UNTOUCHED")
