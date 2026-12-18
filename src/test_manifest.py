"""Fingerprint the test set so anyone can check it never changed.

  python src/test_manifest.py --write    # ONCE, before any training. Then commit + push.
  python src/test_manifest.py --check    # any time later: says OK or lists changed files

It stores the SHA-256 hash of every test photo in data/test_manifest.csv.
Changing even one pixel of a photo changes its hash.
"""
import argparse
import hashlib

import pandas as pd

from common import CLASSES, ROOT, list_images

MANIFEST = ROOT / "data" / "test_manifest.csv"


def current():
    rows = []
    for label in CLASSES:
        for p in list_images(ROOT / "data" / "test" / label):
            rows.append({"path": p.relative_to(ROOT).as_posix(), "label": label,
                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    return pd.DataFrame(rows, columns=["path", "label", "sha256"])


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args()

    now = current()
    if args.write:
        if MANIFEST.exists():
            raise SystemExit("Manifest already exists. The test set is frozen; do not rewrite it.")
        now.to_csv(MANIFEST, index=False)
        print(f"Wrote {len(now)} test photos to {MANIFEST}")
        print(now.label.value_counts().reindex(CLASSES).to_string())
        return

    saved = pd.read_csv(MANIFEST, dtype=str)
    merged = saved.merge(now, on="path", how="outer", suffixes=("_saved", "_now"), indicator=True)
    changed = merged[(merged._merge != "both") | (merged.sha256_saved != merged.sha256_now)]
    if changed.empty:
        print(f"OK: all {len(saved)} test photos are unchanged.")
    else:
        print("CHANGED test files:")
        print(changed[["path", "_merge"]].to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
