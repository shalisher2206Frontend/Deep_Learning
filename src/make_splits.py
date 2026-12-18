"""Make the split files: splits/train.csv, splits/val.csv, splits/test.csv.

- data/train_raw/<class>/  -> split into train (80%) and val (20%)
- data/test/<class>/       -> test (your own phone photos, never used for training)

GROUP RULE (to avoid leakage): the part of the file name before the first "_"
is the group. Example: noteA_01.jpg, noteA_02.jpg are the SAME physical banknote,
group "noteA". A whole group always goes to the same split, so the model never
sees one photo of a banknote in train and another photo of it in val.

Usage:  python src/make_splits.py
"""
import argparse
import random

import pandas as pd

from common import CLASSES, ROOT, list_images


def group_of(path):
    name = path.stem
    return name.split("_")[0] if "_" in name else name


def collect(folder):
    rows = []
    for label in CLASSES:
        class_dir = folder / label
        if not class_dir.exists():
            raise SystemExit(f"Missing folder: {class_dir}")
        for p in list_images(class_dir):
            rows.append({"path": p.relative_to(ROOT).as_posix(),
                         "label": label,
                         "group": f"{label}/{group_of(p)}"})
    return pd.DataFrame(rows, columns=["path", "label", "group"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)  # fixed: the split never changes between runs
    args = ap.parse_args()

    raw = collect(ROOT / "data" / "train_raw")
    test = collect(ROOT / "data" / "test")

    # Pick validation GROUPS (not single photos) inside each class.
    rng = random.Random(args.seed)
    val_groups = set()
    for label in CLASSES:
        groups = sorted(raw.loc[raw.label == label, "group"].unique())
        rng.shuffle(groups)
        n_val = max(1, round(len(groups) * args.val_fraction)) if len(groups) > 1 else 0
        val_groups.update(groups[:n_val])

    is_val = raw.group.isin(val_groups)
    train, val = raw[~is_val], raw[is_val]

    out = ROOT / "splits"
    out.mkdir(exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    val.to_csv(out / "val.csv", index=False)
    test.to_csv(out / "test.csv", index=False)

    # Safety check: no group in two splits.
    assert not set(train.group) & set(val.group), "a group is in both train and val!"

    table = pd.DataFrame({
        "train": train.label.value_counts(),
        "val": val.label.value_counts(),
        "test": test.label.value_counts(),
    }).reindex(CLASSES).fillna(0).astype(int)
    table.loc["TOTAL"] = table.sum()
    print(table.to_string())
    table.to_csv(out / "split_counts.csv")
    print(f"\nSaved splits to {out}")


if __name__ == "__main__":
    main()
