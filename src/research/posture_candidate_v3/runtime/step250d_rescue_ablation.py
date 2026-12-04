#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import csv
import json

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


V3 = Path("/home/pi4/posture_candidate_v3")

ROOT = (
    V3
    / "evidence"
    / "step250c_candidate_v3_1"
)

COMBINED = (
    ROOT
    / "combined_development_v3_v4_features.npz"
)

D4 = (
    ROOT
    / "development_v4_candidate_v3_features.npz"
)

OUT = (
    V3
    / "evidence"
    / "step250d_rescue_ablation"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

THRESHOLD = 0.5

RANDOM_STATE = 20261004


# These were visually ambiguous in Development V4.
# Do NOT delete them. Some recipes merely down-weight
# or exclude them for a development ablation.
AMBIGUOUS_D4_SEGMENTS = {
    "infact_train_075_safe",
    "infact_train_089_prone",
    "infact_train_113_safe",
    "infact_train_116_safe",
}


RECIPES = [
    {
        "name": "R0_CURRENT_FULL_GROUP_C1",
        "variant": "FULL",
        "weighting": "GROUP_EQUAL",
        "C": 1.0,
        "ambiguous_multiplier": 1.0,
    },

    {
        "name": "R1_D3_ONLY_GROUP_C1",
        "variant": "D3_ONLY",
        "weighting": "GROUP_EQUAL",
        "C": 1.0,
        "ambiguous_multiplier": 1.0,
    },

    {
        "name": "R2_FULL_RAW_C1",
        "variant": "FULL",
        "weighting": "RAW",
        "C": 1.0,
        "ambiguous_multiplier": 1.0,
    },

    {
        "name": "R3_FULL_D4SHARE20_C1",
        "variant": "FULL",
        "weighting": "D4_SHARE_20",
        "C": 1.0,
        "ambiguous_multiplier": 1.0,
    },

    {
        "name": "R4_FULL_D4SHARE20_C01",
        "variant": "FULL",
        "weighting": "D4_SHARE_20",
        "C": 0.1,
        "ambiguous_multiplier": 1.0,
    },

    {
        "name": "R5_FULL_D4SHARE15_C01",
        "variant": "FULL",
        "weighting": "D4_SHARE_15",
        "C": 0.1,
        "ambiguous_multiplier": 1.0,
    },

    {
        "name": "R6_SOFT_AMBIG_D4SHARE20_C01",
        "variant": "FULL",
        "weighting": "D4_SHARE_20",
        "C": 0.1,
        "ambiguous_multiplier": 0.25,
    },

    {
        "name": "R7_CLEAN_D4_D4SHARE20_C01",
        "variant": "CLEAN_D4",
        "weighting": "D4_SHARE_20",
        "C": 0.1,
        "ambiguous_multiplier": 1.0,
    },

    {
        "name": "R8_CLEAN_D4_D4SHARE20_C03",
        "variant": "CLEAN_D4",
        "weighting": "D4_SHARE_20",
        "C": 0.3,
        "ambiguous_multiplier": 1.0,
    },

    {
        "name": "R9_CLEAN_D4_RAW_C01",
        "variant": "CLEAN_D4",
        "weighting": "RAW",
        "C": 0.1,
        "ambiguous_multiplier": 1.0,
    },
]


def recall_class(
    y_true,
    y_pred,
    klass
):

    mask = (
        y_true
        ==
        klass
    )

    if not np.any(mask):
        return float("nan")

    return float(
        np.mean(
            y_pred[mask]
            ==
            klass
        )
    )


def group_equal_weights(
    groups
):

    counts = Counter(
        groups.tolist()
    )

    w = np.asarray(
        [
            1.0 / counts[g]
            for g in groups
        ],
        dtype=np.float64
    )

    w /= np.mean(w)

    return w


def domain_share_weights(
    groups,
    domains,
    d4_share
):

    groups = np.asarray(groups)
    domains = np.asarray(domains)

    w = np.zeros(
        len(groups),
        dtype=np.float64
    )

    d3_groups = np.unique(
        groups[
            domains == "D3_LOCAL"
        ]
    )

    d4_groups = np.unique(
        groups[
            domains == "D4_INFACT_TRAIN"
        ]
    )

    if len(d3_groups) == 0:
        d3_share = 0.0
        d4_share = 1.0

    elif len(d4_groups) == 0:
        d3_share = 1.0
        d4_share = 0.0

    else:
        d3_share = (
            1.0
            -
            d4_share
        )

    for g in d3_groups:

        mask = (
            groups == g
        )

        group_total = (
            d3_share
            /
            len(d3_groups)
        )

        w[mask] = (
            group_total
            /
            np.sum(mask)
        )

    for g in d4_groups:

        mask = (
            groups == g
        )

        group_total = (
            d4_share
            /
            len(d4_groups)
        )

        w[mask] = (
            group_total
            /
            np.sum(mask)
        )

    if np.mean(w) > 0:
        w /= np.mean(w)

    return w


def make_weights(
    recipe,
    groups,
    domains,
    segments
):

    mode = recipe[
        "weighting"
    ]

    if mode == "RAW":

        w = np.ones(
            len(groups),
            dtype=np.float64
        )

    elif mode == "GROUP_EQUAL":

        w = group_equal_weights(
            groups
        )

    elif mode == "D4_SHARE_20":

        w = domain_share_weights(
            groups,
            domains,
            0.20
        )

    elif mode == "D4_SHARE_15":

        w = domain_share_weights(
            groups,
            domains,
            0.15
        )

    else:

        raise RuntimeError(
            mode
        )

    multiplier = float(
        recipe[
            "ambiguous_multiplier"
        ]
    )

    if multiplier < 1.0:

        for i in range(
            len(w)
        ):

            if (
                domains[i]
                ==
                "D4_INFACT_TRAIN"
                and
                segments[i]
                in
                AMBIGUOUS_D4_SEGMENTS
            ):

                w[i] *= multiplier

    if np.mean(w) > 0:
        w /= np.mean(w)

    return w


def make_model(C):

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "clf",
            LogisticRegression(
                C=C,
                class_weight="balanced",
                solver="liblinear",
                max_iter=4000,
                random_state=RANDOM_STATE,
            )
        ),
    ])


def run_recipe(
    recipe,
    X_all,
    y_all,
    groups_all,
    domains_all,
    segments_all,
):

    if (
        recipe[
            "variant"
        ]
        ==
        "D3_ONLY"
    ):

        mask = (
            domains_all
            ==
            "D3_LOCAL"
        )

    elif (
        recipe[
            "variant"
        ]
        ==
        "CLEAN_D4"
    ):

        mask = np.ones(
            len(y_all),
            dtype=bool
        )

        for i in range(
            len(mask)
        ):

            if (
                domains_all[i]
                ==
                "D4_INFACT_TRAIN"
                and
                segments_all[i]
                in
                AMBIGUOUS_D4_SEGMENTS
            ):

                mask[i] = False

    else:

        mask = np.ones(
            len(y_all),
            dtype=bool
        )

    X = X_all[mask]
    y = y_all[mask]

    groups = groups_all[mask]
    domains = domains_all[mask]
    segments = segments_all[mask]

    pred = np.full(
        len(y),
        -1,
        dtype=np.int64
    )

    prob = np.full(
        len(y),
        np.nan,
        dtype=np.float64
    )

    logo = LeaveOneGroupOut()

    for train_idx, test_idx in (
        logo.split(
            X,
            y,
            groups
        )
    ):

        model = make_model(
            recipe[
                "C"
            ]
        )

        weights = make_weights(
            recipe,
            groups[
                train_idx
            ],
            domains[
                train_idx
            ],
            segments[
                train_idx
            ],
        )

        model.fit(
            X[
                train_idx
            ],
            y[
                train_idx
            ],
            clf__sample_weight=weights,
        )

        p = model.predict_proba(
            X[
                test_idx
            ]
        )[:, 1]

        pr = (
            p
            >=
            THRESHOLD
        ).astype(
            np.int64
        )

        prob[
            test_idx
        ] = p

        pred[
            test_idx
        ] = pr

    if np.any(
        pred < 0
    ):

        raise RuntimeError(
            "Incomplete OOF prediction"
        )

    ba = float(
        balanced_accuracy_score(
            y,
            pred
        )
    )

    safe = recall_class(
        y,
        pred,
        0
    )

    prone = recall_class(
        y,
        pred,
        1
    )

    cm = confusion_matrix(
        y,
        pred,
        labels=[
            0,
            1
        ]
    )

    group_rows = []

    for g in sorted(
        np.unique(
            groups
        )
    ):

        gm = (
            groups == g
        )

        acc = float(
            np.mean(
                pred[gm]
                ==
                y[gm]
            )
        )

        group_rows.append({
            "group":
                str(g),

            "domain":
                str(
                    domains[gm][0]
                ),

            "n":
                int(
                    np.sum(gm)
                ),

            "accuracy":
                acc,
        })

    worst = min(
        group_rows,
        key=lambda x:
            x[
                "accuracy"
            ]
    )

    domain_metrics = {}

    for name in [
        "D3_LOCAL",
        "D4_INFACT_TRAIN",
    ]:

        dm = (
            domains
            ==
            name
        )

        if not np.any(dm):
            continue

        domain_metrics[
            name
        ] = {
            "n":
                int(
                    np.sum(dm)
                ),

            "balanced_accuracy":
                float(
                    balanced_accuracy_score(
                        y[dm],
                        pred[dm]
                    )
                ),

            "safe_recall":
                recall_class(
                    y[dm],
                    pred[dm],
                    0
                ),

            "prone_recall":
                recall_class(
                    y[dm],
                    pred[dm],
                    1
                ),
        }

    passed = (
        ba >= 0.85
        and
        safe >= 0.80
        and
        prone >= 0.80
        and
        worst[
            "accuracy"
        ] >= 0.70
    )

    return {
        "recipe":
            recipe[
                "name"
            ],

        "variant":
            recipe[
                "variant"
            ],

        "weighting":
            recipe[
                "weighting"
            ],

        "C":
            recipe[
                "C"
            ],

        "ambiguous_multiplier":
            recipe[
                "ambiguous_multiplier"
            ],

        "n":
            len(y),

        "groups":
            len(
                np.unique(
                    groups
                )
            ),

        "balanced_accuracy":
            ba,

        "safe_recall":
            safe,

        "prone_recall":
            prone,

        "confusion_matrix":
            cm.tolist(),

        "worst_group":
            worst,

        "domain_metrics":
            domain_metrics,

        "gate_pass":
            passed,
    }


def main():

    print("=" * 115)

    print(
        "STEP250D - POSTURE V3 RESCUE ABLATION"
    )

    print("=" * 115)

    print(
        "NO NEW VISION INFERENCE"
    )

    print(
        "NO TEST2"
    )

    print(
        "NO TEST3 RERUN"
    )

    print(
        "NO INFACT TEST"
    )

    print(
        "NO INFACT REST"
    )

    print(
        "NO MODEL WILL BE SAVED"
    )

    combined = np.load(
        COMBINED,
        allow_pickle=True
    )

    d4 = np.load(
        D4,
        allow_pickle=True
    )

    X = np.asarray(
        combined[
            "X"
        ],
        dtype=np.float64
    )

    y = np.asarray(
        combined[
            "y"
        ],
        dtype=np.int64
    )

    groups = np.asarray(
        combined[
            "groups"
        ]
    ).astype(str)

    domains = np.asarray(
        combined[
            "domain"
        ]
    ).astype(str)

    d4_segments = np.asarray(
        d4[
            "segment_ids"
        ]
    ).astype(str)

    d4_mask = (
        domains
        ==
        "D4_INFACT_TRAIN"
    )

    if (
        np.sum(
            d4_mask
        )
        !=
        len(
            d4_segments
        )
    ):

        raise RuntimeError(
            "D4 sequence mapping mismatch."
        )

    segments = np.asarray(
        [
            ""
            for _ in range(
                len(y)
            )
        ],
        dtype=object
    )

    segments[
        d4_mask
    ] = d4_segments

    print()
    print(
        "Combined:",
        X.shape
    )

    print(
        "D3:",
        int(
            np.sum(
                domains
                ==
                "D3_LOCAL"
            )
        )
    )

    print(
        "D4:",
        int(
            np.sum(
                d4_mask
            )
        )
    )

    ambiguous_count = sum(
        (
            domains[i]
            ==
            "D4_INFACT_TRAIN"
            and
            segments[i]
            in
            AMBIGUOUS_D4_SEGMENTS
        )
        for i in range(
            len(y)
        )
    )

    print(
        "D4 ambiguous sequences:",
        ambiguous_count
    )

    print()
    print("=" * 115)

    results = []

    for recipe in RECIPES:

        result = run_recipe(
            recipe,
            X,
            y,
            groups,
            domains,
            segments,
        )

        results.append(
            result
        )

        d3 = (
            result[
                "domain_metrics"
            ].get(
                "D3_LOCAL",
                {}
            )
        )

        d4m = (
            result[
                "domain_metrics"
            ].get(
                "D4_INFACT_TRAIN",
                {}
            )
        )

        print()
        print(
            result[
                "recipe"
            ]
        )

        print(
            f"  BA          = "
            f"{result['balanced_accuracy']:.4f}"
        )

        print(
            f"  SAFE        = "
            f"{result['safe_recall']:.4f}"
        )

        print(
            f"  PRONE       = "
            f"{result['prone_recall']:.4f}"
        )

        print(
            f"  D3 BA       = "
            f"{d3.get('balanced_accuracy', float('nan')):.4f}"
        )

        if d4m:

            print(
                f"  D4 BA       = "
                f"{d4m['balanced_accuracy']:.4f}"
            )

        else:

            print(
                "  D4 BA       = N/A"
            )

        print(
            f"  worst group = "
            f"{result['worst_group']['group']} "
            f"{result['worst_group']['accuracy']:.4f}"
        )

        print(
            "  gate        =",
            "PASS"
            if result[
                "gate_pass"
            ]
            else
            "FAIL"
        )

    # Rank only for diagnosis.
    ranked = sorted(
        results,
        key=lambda x:
            (
                x[
                    "gate_pass"
                ],
                x[
                    "balanced_accuracy"
                ],
                x[
                    "worst_group"
                ][
                    "accuracy"
                ],
            ),
        reverse=True
    )

    print()
    print("=" * 115)

    print(
        "RANKING"
    )

    print("=" * 115)

    for i, r in enumerate(
        ranked,
        start=1
    ):

        print(
            f"{i:2d}. "
            f"{r['recipe']:32s} "
            f"BA={r['balanced_accuracy']:.4f} "
            f"SAFE={r['safe_recall']:.4f} "
            f"PRONE={r['prone_recall']:.4f} "
            f"WORST={r['worst_group']['accuracy']:.4f} "
            f"GATE={'PASS' if r['gate_pass'] else 'FAIL'}"
        )

    result_path = (
        OUT
        /
        "STEP250D_RESULT.json"
    )

    result_path.write_text(
        json.dumps(
            {
                "step":
                    "STEP250D",

                "status":
                    "RESCUE_ABLATION_COMPLETE",

                "ambiguous_d4_segments":
                    sorted(
                        AMBIGUOUS_D4_SEGMENTS
                    ),

                "results":
                    results,

                "ranking":
                    [
                        x[
                            "recipe"
                        ]
                        for x in ranked
                    ],

                "no_new_inference":
                    True,

                "fresh_test2_used":
                    False,

                "fresh_test3_rerun":
                    False,

                "infact_test_used":
                    False,

                "infact_rest_used":
                    False,

                "model_saved":
                    False,
            },
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "RESULT:",
        result_path
    )


if __name__ == "__main__":
    main()
