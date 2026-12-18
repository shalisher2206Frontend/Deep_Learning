"""Evaluate one trained run and SAVE every prediction.

  python src/evaluate.py --run finetune_aug_seed0              (test set, the final check)
  python src/evaluate.py --run finetune_aug_seed0 --split val  (validation set)

Writes:
  results/predictions/<run>_<split>.csv   one row per photo: true label, prediction, probabilities
  results/confusion/<run>_<split>.png     confusion matrix picture
  results/test_metrics.csv                one row per evaluated run (test split only)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import CLASSES, ROOT
from metrics import compute_metrics, print_metrics
from predict import load_model, predict_probs


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder name inside runs/")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(ROOT / "runs" / args.run / "best.pt", device)
    split_df = pd.read_csv(ROOT / "splits" / f"{args.split}.csv", dtype=str)

    rows = []
    for _, r in split_df.iterrows():
        probs = predict_probs(model, classes, ROOT / r["path"], device)
        pred = max(probs, key=probs.get)
        rows.append({"path": r["path"], "label": r["label"], "pred": pred,
                     "confidence": round(probs[pred], 4), "correct": pred == r["label"],
                     **{f"prob_{c}": round(p, 4) for c, p in probs.items()}})
    pred_df = pd.DataFrame(rows)

    for sub in ["predictions", "confusion"]:
        (ROOT / "results" / sub).mkdir(parents=True, exist_ok=True)
    name = f"{args.run}_{args.split}"
    pred_df.to_csv(ROOT / "results" / "predictions" / f"{name}.csv", index=False)

    m = compute_metrics(pred_df.label, pred_df.pred)
    print(f"{name}: {len(pred_df)} photos")
    print_metrics(m)
    plot_confusion(m["confusion"], f"{args.run} ({args.split})",
                   ROOT / "results" / "confusion" / f"{name}.png")

    if args.split == "test":
        out = ROOT / "results" / "test_metrics.csv"
        old = pd.read_csv(out) if out.exists() else pd.DataFrame()
        if not old.empty:
            old = old[old.run_name != args.run]       # one row per run
        new = pd.DataFrame([{"run_name": args.run, "n_photos": len(pred_df),
                             "accuracy": round(m["accuracy"], 4),
                             "macro_f1": round(m["macro_f1"], 4)}])
        pd.concat([old, new], ignore_index=True).to_csv(out, index=False)

        log_path = ROOT / "experiments" / "log.csv"
        if log_path.exists():                          # fill the test columns in the log
            log = pd.read_csv(log_path, dtype=str)
            mask = (log.run_name == args.run) & (log.status == "finished")
            log.loc[mask, "test_accuracy"] = f"{m['accuracy']:.4f}"
            log.loc[mask, "test_macro_f1"] = f"{m['macro_f1']:.4f}"
            log.to_csv(log_path, index=False)


if __name__ == "__main__":
    main()
