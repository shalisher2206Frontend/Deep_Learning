"""Recompute every number from the SAVED predictions (no model needed).

python src/evaluate.py results/predictions/bert_len128_seed0.csv   # one run
python src/evaluate.py --summary                                   # table + plots for the report
"""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

LABELS = ["positive", "quality", "wrong_item", "delivery_service"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def score(df):
    return accuracy_score(df.label, df.pred), f1_score(df.label, df.pred, labels=LABELS, average="macro", zero_division=0)


def one(path):
    df = pd.read_csv(path)
    acc, f1 = score(df)
    print(f"{os.path.basename(path)}: n={len(df)} accuracy={acc:.4f} macro_F1={f1:.4f}")
    for lang, g in df.groupby("lang"):
        a, f = score(g)
        flag = "" if len(g) >= 20 else "  (fewer than 20: look at examples, do not quote a score)"
        print(f"   {lang:6s} n={len(g):3d} accuracy={a:.3f} macro_F1={f:.3f}{flag}")
    print(pd.DataFrame(confusion_matrix(df.label, df.pred, labels=LABELS), index=["true " + l for l in LABELS], columns=LABELS))
    return df


def summary():
    os.makedirs(f"{ROOT}/results/figures", exist_ok=True)
    rows = []
    for p in sorted(glob.glob(f"{ROOT}/results/predictions/*.csv")):
        df = pd.read_csv(p); acc, f1 = score(df)
        name = os.path.basename(p)[:-4]
        rows.append({"run": name, "config": name.rsplit("_seed", 1)[0], "accuracy": acc, "macro_f1": f1})
    t = pd.DataFrame(rows)
    agg = t.groupby("config").agg(n_seeds=("run", "count"), macro_f1_mean=("macro_f1", "mean"),
                                  macro_f1_std=("macro_f1", "std"), accuracy_mean=("accuracy", "mean")).round(4)
    print(agg); agg.to_csv(f"{ROOT}/results/summary.csv")
    # confusion matrices and loss curves for the seed-0 main models
    for cfg in ["lstm_len128", "bert_len128"]:
        p = f"{ROOT}/results/predictions/{cfg}_seed0.csv"
        if os.path.exists(p):
            df = pd.read_csv(p)
            ConfusionMatrixDisplay(confusion_matrix(df.label, df.pred, labels=LABELS), display_labels=["pos", "quality", "wrong", "deliv/serv"]).plot(colorbar=False)
            plt.title(cfg + " seed 0 (test)"); plt.tight_layout(); plt.savefig(f"{ROOT}/results/figures/cm_{cfg}.png", dpi=150); plt.close()
        h = f"{ROOT}/results/{cfg}_seed0_history.json"
        if os.path.exists(h):
            hist = pd.DataFrame(json.load(open(h)))
            plt.figure(figsize=(4, 3)); plt.plot(hist.epoch, hist.train_loss, "o-", label="train")
            plt.plot(hist.epoch, hist.val_loss, "o-", label="validation"); plt.xlabel("epoch"); plt.ylabel("loss")
            plt.title(cfg + " seed 0"); plt.legend(); plt.tight_layout(); plt.savefig(f"{ROOT}/results/figures/loss_{cfg}.png", dpi=150); plt.close()


if __name__ == "__main__":
    summary() if sys.argv[1:] == ["--summary"] else one(sys.argv[1])
