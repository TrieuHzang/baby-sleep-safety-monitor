from pathlib import Path
import cv2
import hashlib
from collections import Counter, defaultdict


BASE = Path(
    "/home/pi4/camera_final_live/face_v2_capture"
)

SPLITS = [
    "train",
    "valid",
    "test",
]

CLASSES = [
    "clear",
    "covered",
]


print("=" * 90)
print("FACE V2 DATASET OFFLINE AUDIT")
print("=" * 90)


all_records = []

bad_images = []

hash_to_files = defaultdict(list)


# ============================================================
# TRAIN / VALID / TEST
# ============================================================

for split in SPLITS:

    print()
    print("=" * 90)
    print(split.upper())
    print("=" * 90)

    for label in CLASSES:

        root = BASE / split / label

        images = sorted(
            root.glob("*/head/*.jpg")
        )

        shapes = Counter()

        print()
        print(
            f"{label:<10}:",
            len(images)
        )

        for path in images:

            img = cv2.imread(
                str(path),
                cv2.IMREAD_COLOR
            )

            if img is None:

                bad_images.append(
                    path
                )

                continue

            h, w = img.shape[:2]

            shapes[
                f"{w}x{h}"
            ] += 1


            digest = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            hash_to_files[
                digest
            ].append(
                path
            )


            all_records.append({
                "split":
                    split,

                "label":
                    label,

                "path":
                    path,

                "sha256":
                    digest,

                "width":
                    w,

                "height":
                    h,
            })


        print(
            "  readable :",
            len(images)
            - sum(
                1
                for p in bad_images
                if root in p.parents
            )
        )

        print(
            "  shapes   :"
        )

        for shape, n in sorted(
            shapes.items()
        ):

            print(
                f"    {shape:<12} {n}"
            )


# ============================================================
# EXACT DUPLICATE CHECK
# ============================================================

duplicate_groups = []

cross_split_duplicates = []

for digest, paths in hash_to_files.items():

    if len(paths) <= 1:
        continue

    duplicate_groups.append(
        paths
    )

    splits = {
        p.relative_to(BASE).parts[0]
        for p in paths
    }

    if len(splits) > 1:

        cross_split_duplicates.append(
            paths
        )


# ============================================================
# SESSION COUNTS
# ============================================================

print()
print("=" * 90)
print("SESSION COUNTS")
print("=" * 90)

for split in SPLITS:

    for label in CLASSES:

        root = BASE / split / label

        if not root.exists():
            continue

        for session in sorted(
            p
            for p in root.iterdir()
            if p.is_dir()
        ):

            n = len(
                list(
                    (
                        session /
                        "head"
                    ).glob(
                        "*.jpg"
                    )
                )
            )

            print(
                f"{split:<6} "
                f"{label:<8} "
                f"{session.name:<22} "
                f"{n:>4}"
            )


# ============================================================
# FINAL HOLDOUT CHECK
# ============================================================

print()
print("=" * 90)
print("FINAL HOLDOUT")
print("=" * 90)

final_root = BASE / "final"

for scenario_dir in sorted(
    p
    for p in final_root.iterdir()
    if p.is_dir()
):

    for session in sorted(
        p
        for p in scenario_dir.iterdir()
        if p.is_dir()
    ):

        raw_n = len(
            list(
                (
                    session /
                    "raw"
                ).glob(
                    "*.jpg"
                )
            )
        )

        head_n = len(
            list(
                (
                    session /
                    "head"
                ).glob(
                    "*.jpg"
                )
            )
        )

        print(
            f"{scenario_dir.name:<10} "
            f"{session.name:<22} "
            f"raw={raw_n:<4} "
            f"head={head_n:<4}"
        )


# ============================================================
# REJECTED CHECK
# ============================================================

rejected_n = len(
    list(
        (
            BASE /
            "rejected"
        ).rglob(
            "*.jpg"
        )
    )
)

print()
print(
    "Rejected JPG files:",
    rejected_n
)


# ============================================================
# SUMMARY
# ============================================================

counts = Counter(
    (
        r["split"],
        r["label"],
    )
    for r in all_records
)


print()
print("=" * 90)
print("AUDIT SUMMARY")
print("=" * 90)

for split in SPLITS:

    for label in CLASSES:

        print(
            f"{split:<6} "
            f"{label:<8}: "
            f"{counts[(split, label)]}"
        )


print()
print(
    "Unreadable images:",
    len(bad_images)
)

print(
    "Exact duplicate groups:",
    len(duplicate_groups)
)

print(
    "Cross-split exact duplicates:",
    len(cross_split_duplicates)
)


if bad_images:

    print()
    print("BAD IMAGES:")

    for path in bad_images:

        print(path)


if cross_split_duplicates:

    print()
    print("CROSS-SPLIT DUPLICATES:")

    for group in cross_split_duplicates:

        print("-" * 50)

        for path in group:

            print(
                path.relative_to(BASE)
            )


audit_pass = (
    len(bad_images) == 0
    and
    len(cross_split_duplicates) == 0
    and
    counts[
        ("train", "clear")
    ] > 0
    and
    counts[
        ("train", "covered")
    ] > 0
    and
    counts[
        ("valid", "clear")
    ] > 0
    and
    counts[
        ("valid", "covered")
    ] > 0
    and
    counts[
        ("test", "clear")
    ] > 0
    and
    counts[
        ("test", "covered")
    ] > 0
)


print()
print(
    "FACE V2 DATASET AUDIT:",
    "PASS"
    if audit_pass
    else "REVIEW"
)
