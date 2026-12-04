#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import json

import joblib


ROOT = Path(
    "/home/pi4/real_baby_unified_v31"
)

V31 = Path(
    "/home/pi4/posture_candidate_v3"
)

MODEL = (
    V31
    / "models"
    / "frozen"
    / "posture_direct_temporal_body8_candidate_v3_1.joblib"
)

SOURCE_250B = (
    V31
    / "runtime"
    / "step250b_evaluate_full_pipeline.py"
)

SOURCE_250C = (
    V31
    / "runtime"
    / "step250c_retrain_candidate_v3_1.py"
)

SOURCE_250E = (
    V31
    / "runtime"
    / "step250e_freeze_candidate_v3_1.py"
)

OUT = (
    ROOT
    / "evidence"
    / "step257a"
)

EXPECTED_SHA = (
    "91d1f1907c7636405dad04f12b1e8356"
    "629441a21ffabb46c9629ddec4aae828"
)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            b = f.read(
                1024 * 1024
            )

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def describe_object(
    obj,
    depth=0,
    max_depth=4,
):

    result = {
        "type":
            (
                type(obj).__module__
                +
                "."
                +
                type(obj).__name__
            ),
    }

    for attr in [
        "n_features_in_",
        "classes_",
        "coef_",
        "intercept_",
        "mean_",
        "scale_",
    ]:

        if not hasattr(
            obj,
            attr
        ):
            continue

        value = getattr(
            obj,
            attr
        )

        if hasattr(
            value,
            "shape"
        ):

            result[
                attr
            ] = {
                "shape":
                    list(
                        value.shape
                    ),
            }

            if attr in {
                "n_features_in_",
            }:

                try:
                    result[
                        attr
                    ] = int(
                        value
                    )
                except Exception:
                    pass

        else:

            try:

                if attr == "classes_":

                    result[
                        attr
                    ] = [
                        str(x)
                        for x in value
                    ]

                else:

                    result[
                        attr
                    ] = value

            except Exception:

                result[
                    attr
                ] = str(
                    value
                )

    if isinstance(
        obj,
        dict
    ):

        result[
            "keys"
        ] = [
            str(k)
            for k in obj.keys()
        ]

        if depth < max_depth:

            result[
                "children"
            ] = {}

            for key, value in obj.items():

                if isinstance(
                    value,
                    (
                        str,
                        int,
                        float,
                        bool,
                        type(None),
                    )
                ):

                    result[
                        "children"
                    ][
                        str(key)
                    ] = {
                        "type":
                            type(
                                value
                            ).__name__,

                        "value":
                            value,
                    }

                else:

                    result[
                        "children"
                    ][
                        str(key)
                    ] = describe_object(
                        value,
                        depth + 1,
                        max_depth
                    )

    elif isinstance(
        obj,
        (
            list,
            tuple
        )
    ):

        result[
            "length"
        ] = len(
            obj
        )

        if (
            depth < max_depth
            and
            len(obj)
            <= 20
        ):

            result[
                "children"
            ] = [
                describe_object(
                    x,
                    depth + 1,
                    max_depth
                )
                if not isinstance(
                    x,
                    (
                        str,
                        int,
                        float,
                        bool,
                        type(None),
                    )
                )
                else {
                    "type":
                        type(
                            x
                        ).__name__,

                    "value":
                        x,
                }
                for x in obj
            ]

    if hasattr(
        obj,
        "steps"
    ):

        result[
            "pipeline_steps"
        ] = [
            {
                "name":
                    name,

                "type":
                    (
                        type(
                            step
                        ).__module__
                        +
                        "."
                        +
                        type(
                            step
                        ).__name__
                    ),

                "n_features_in":
                    (
                        int(
                            step.n_features_in_
                        )
                        if hasattr(
                            step,
                            "n_features_in_"
                        )
                        else None
                    ),
            }
            for name, step
            in obj.steps
        ]

    return result


def extract_functions(
    path,
    wanted,
):

    text = path.read_text(
        encoding="utf-8"
    )

    lines = text.splitlines()

    tree = ast.parse(
        text,
        filename=str(path)
    )

    found = {}

    for node in tree.body:

        if (
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                )
            )
            and
            node.name
            in wanted
        ):

            found[
                node.name
            ] = {
                "start_line":
                    node.lineno,

                "end_line":
                    node.end_lineno,

                "source":
                    "\n".join(
                        lines[
                            node.lineno - 1:
                            node.end_lineno
                        ]
                    ),
            }

    return found


def find_lines(
    path,
    terms,
):

    text = path.read_text(
        encoding="utf-8"
    )

    rows = []

    for number, line in enumerate(
        text.splitlines(),
        start=1
    ):

        lower = line.lower()

        if any(
            term.lower()
            in
            lower
            for term in terms
        ):

            rows.append({
                "line":
                    number,

                "text":
                    line,
            })

    return rows


def main():

    print("=" * 120)

    print(
        "STEP257A-1B - INSPECT EXACT "
        "V3.1 PAYLOAD + FEATURE CONTRACT"
    )

    print("=" * 120)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    for path in [
        MODEL,
        SOURCE_250B,
        SOURCE_250C,
        SOURCE_250E,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    model_sha = sha256(
        MODEL
    )

    if model_sha != EXPECTED_SHA:

        raise RuntimeError(
            "V3.1 SHA mismatch."
        )

    artifact = joblib.load(
        MODEL
    )

    structure = describe_object(
        artifact
    )

    functions = extract_functions(
        SOURCE_250B,
        {
            "body8_feature",
            "extract_feature_c",
        }
    )

    if (
        "body8_feature"
        not in functions
        or
        "extract_feature_c"
        not in functions
    ):

        raise RuntimeError(
            "Exact V3.1 functions not found."
        )

    freeze_references = {
        "step250c":
            find_lines(
                SOURCE_250C,
                [
                    "joblib.dump",
                    "classifier",
                    "scaler",
                    "threshold",
                    "feature",
                    "120",
                ]
            ),

        "step250e":
            find_lines(
                SOURCE_250E,
                [
                    "joblib.load",
                    "joblib.dump",
                    "classifier",
                    "scaler",
                    "threshold",
                    "candidate_v3_1",
                ]
            ),
    }

    payload_path = (
        OUT
        / "STEP257A1B_V31_PAYLOAD.json"
    )

    payload_path.write_text(
        json.dumps(
            structure,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

    body_path = (
        OUT
        / "EXACT_body8_feature.py.txt"
    )

    body_path.write_text(
        functions[
            "body8_feature"
        ][
            "source"
        ]
        +
        "\n",
        encoding="utf-8"
    )

    extract_path = (
        OUT
        / "EXACT_extract_feature_c.py.txt"
    )

    extract_path.write_text(
        functions[
            "extract_feature_c"
        ][
            "source"
        ]
        +
        "\n",
        encoding="utf-8"
    )

    refs_path = (
        OUT
        / "STEP257A1B_FREEZE_REFERENCES.json"
    )

    refs_path.write_text(
        json.dumps(
            freeze_references,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "V3.1 SHA256:",
        model_sha
    )

    print()
    print(
        "TOP-LEVEL TYPE:",
        structure[
            "type"
        ]
    )

    print(
        "TOP-LEVEL KEYS:",
        structure.get(
            "keys"
        )
    )

    print()
    print("=" * 120)
    print("PAYLOAD STRUCTURE")
    print("=" * 120)

    print(
        json.dumps(
            structure,
            indent=2,
            ensure_ascii=False,
            default=str
        )
    )

    print()
    print("=" * 120)
    print("EXACT FUNCTION LOCATIONS")
    print("=" * 120)

    for name in [
        "body8_feature",
        "extract_feature_c",
    ]:

        info = functions[
            name
        ]

        print(
            f"{name}: "
            f"L{info['start_line']}-"
            f"L{info['end_line']}"
        )

    print()
    print("=" * 120)
    print("STEP250C / STEP250E RELEVANT REFERENCES")
    print("=" * 120)

    for source_name, rows in (
        freeze_references.items()
    ):

        print()
        print(
            source_name.upper()
        )

        for row in rows:

            print(
                f"{row['line']:04d}: "
                f"{row['text']}"
            )

    print()
    print("=" * 120)
    print("STEP257A-1B RESULT")
    print("=" * 120)

    print(
        "STATUS: EXACT_V31_PAYLOAD_INSPECTED"
    )

    print(
        "MODEL MUTATED: FALSE"
    )

    print(
        "INFERENCE PERFORMED: FALSE"
    )

    print(
        "FRESH TEST USED: FALSE"
    )

    print(
        "ALERT SENT: FALSE"
    )

    print()

    print(
        "PAYLOAD:",
        payload_path
    )

    print(
        "BODY8:",
        body_path
    )

    print(
        "LOCALIZER C:",
        extract_path
    )

    print(
        "FREEZE REFS:",
        refs_path
    )

    print()

    print(
        "NEXT ACTION: "
        "STEP257A_2_BUILD_EXACT_UNIFIED_RUNTIME"
    )


if __name__ == "__main__":
    main()
