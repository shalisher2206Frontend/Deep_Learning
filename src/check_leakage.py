"""Find duplicate or near-duplicate photos inside and across splits.

How it works: every photo is shrunk to 9x8 grey pixels and turned into a
64-bit "fingerprint" (difference hash). Two photos with almost the same
fingerprint (distance <= threshold) look almost the same.

Run AFTER make_splits.py. Delete or move the duplicates it reports, then run
make_splits.py again. Pairs between test and train/val are LEAKAGE and must go.

Usage:  python src/check_leakage.py            (writes results/near_duplicates.csv)
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from common import ROOT, load_image


def dhash(path, size=8):
    img = load_image(path).convert("L").resize((size + 1, size))
    px = np.asarray(img, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()   # is each pixel brighter than its left neighbour?
    return bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=int, default=5, help="max different bits out of 64")
    args = ap.parse_args()

    frames = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(ROOT / "splits" / f"{split}.csv", dtype=str)
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    hashes = [dhash(ROOT / p) for p in df.path]

    pairs = []
    for i, j in combinations(range(len(df)), 2):
        d = int((hashes[i] != hashes[j]).sum())
        if d <= args.threshold:
            pairs.append({"path_a": df.path[i], "split_a": df.split[i],
                          "path_b": df.path[j], "split_b": df.split[j], "distance": d})

    out = pd.DataFrame(pairs, columns=["path_a", "split_a", "path_b", "split_b", "distance"])
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / "near_duplicates.csv", index=False)

    cross = out[out.split_a != out.split_b]
    test_leak = cross[(cross.split_a == "test") | (cross.split_b == "test")]
    print(f"Checked {len(df)} photos.")
    print(f"Near-duplicate pairs: {len(out)} (same split: {len(out) - len(cross)}, across splits: {len(cross)})")
    print(f"Pairs between TEST and train/val: {len(test_leak)}  <- must be 0")
    if len(cross):
        print(cross.to_string(index=False))


if __name__ == "__main__":
    main()
