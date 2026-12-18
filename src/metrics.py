"""Compute accuracy, macro-F1 and the confusion matrix from a predictions CSV.

The SAME function is used by evaluate.py, so you can always recompute any
number in the report from the saved file, without running the model:

  python src/metrics.py results/predictions/finetune_aug_seed0_test.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import CLASSES


def compute_metrics(labels, preds):
    labels = [str(x) for x in labels]
    preds = [str(x) for x in preds]
    return {
        # accuracy = correct photos / all photos
        "accuracy": accuracy_score(labels, preds),
        # macro-F1 = F1 of each class, then the plain average of the 6 numbers.
        # Every class counts the same, even if it has fewer photos.
        "macro_f1": f1_score(labels, preds, labels=CLASSES, average="macro", zero_division=0),
        "per_class_f1": dict(zip(CLASSES, f1_score(labels, preds, labels=CLASSES,
                                                   average=None, zero_division=0))),
        # rows = true class, columns = predicted class
        "confusion": confusion_matrix(labels, preds, labels=CLASSES),
    }


def print_metrics(m):
    print(f"accuracy : {m['accuracy']:.4f}")
    print(f"macro-F1 : {m['macro_f1']:.4f}")
    print("per-class F1:")
    for c, v in m["per_class_f1"].items():
        print(f"  {c:>6}: {v:.4f}")
    print("confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(m["confusion"], index=CLASSES, columns=CLASSES).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions_csv")
    args = ap.parse_args()
    df = pd.read_csv(args.predictions_csv, dtype={"label": str, "pred": str})
    print(f"{len(df)} predictions in {args.predictions_csv}")
    print_metrics(compute_metrics(df.label, df.pred))


if __name__ == "__main__":
    main()
