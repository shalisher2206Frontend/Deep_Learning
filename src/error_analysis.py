"""Look at the mistakes.

Step 1:  python src/error_analysis.py results/predictions/finetune_aug_seed0_test.csv
         -> results/errors/<name>_errors.csv  (one row per wrong photo, "cause" column empty)
         -> results/errors/<name>_errors.png  (a grid of the wrong photos)

Step 2:  open the CSV, look at every photo, write ONE cause per row:
         light, angle, background, look-alike, label-error   (or "other: ...")

Step 3:  python src/error_analysis.py results/predictions/finetune_aug_seed0_test.csv --count
         -> counts how many errors each cause has
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT, load_image

CAUSES = ["light", "angle", "background", "look-alike", "label-error"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions_csv")
    ap.add_argument("--max-images", type=int, default=24)
    ap.add_argument("--count", action="store_true", help="count causes after you filled them in")
    args = ap.parse_args()

    name = Path(args.predictions_csv).stem
    out_dir = ROOT / "results" / "errors"
    out_dir.mkdir(parents=True, exist_ok=True)
    err_csv = out_dir / f"{name}_errors.csv"

    if args.count:
        err = pd.read_csv(err_csv, dtype=str).fillna("")
        print(f"{len(err)} errors. Causes:")
        print(err.cause.replace("", "(not filled yet)").value_counts().to_string())
        print("\nMost common confusions (true -> predicted):")
        print((err.label + " -> " + err.pred).value_counts().head(10).to_string())
        return

    df = pd.read_csv(args.predictions_csv, dtype={"label": str, "pred": str})
    err = df[df.label != df.pred].sort_values("confidence", ascending=False)
    if err_csv.exists():
        raise SystemExit(f"{err_csv} exists already (it may hold your causes). Delete it to redo.")
    err[["path", "label", "pred", "confidence"]].assign(cause="", note="").to_csv(err_csv, index=False)
    print(f"{len(err)} errors out of {len(df)} photos -> {err_csv}")
    if len(err) < 10:
        print("Fewer than 10 errors here: also run this on another model's predictions "
              "to reach at least 10 errors for the report.")

    show = err.head(args.max_images)
    if show.empty:
        return
    cols = 6
    rows = math.ceil(len(show) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, show.iterrows()):
        ax.imshow(load_image(ROOT / r.path).resize((224, 224)))
        ax.set_title(f"true {r.label}\npred {r.pred} ({r.confidence:.0%})\n{Path(r.path).name}",
                     fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_errors.png", dpi=130)
    print(f"grid of wrong photos -> {out_dir / (name + '_errors.png')}")


if __name__ == "__main__":
    main()
