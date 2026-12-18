"""Small helpers shared by both models."""
import json, os, random, re
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

LABELS = ["positive", "quality", "wrong_item", "delivery_service"]
L2I = {l: i for i, l in enumerate(LABELS)}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed):
    """Same seed -> same random numbers -> same result."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_split(name):
    """name = train / val (weak labels) or test (hand labels)."""
    if name == "test":
        df = pd.read_csv(f"{ROOT}/data/test/test_set.csv")
        df = df.rename(columns={"label_final": "label"})
    else:
        df = pd.read_csv(f"{ROOT}/data/{name}.csv")
    df = df[df.label.isin(LABELS)].reset_index(drop=True)
    return df.text.astype(str).tolist(), [L2I[l] for l in df.label], df


def metrics(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(len(LABELS)), zero_division=0)}


def save_predictions(df, preds, path):
    """Save one row per review: what is true and what the model said."""
    out = df.copy()
    out["pred"] = [LABELS[p] for p in preds]
    out.to_csv(path, index=False)


def log_run(row, path=f"{ROOT}/results/experiments.csv"):
    """Add one line to the experiment log (every run, also failed ones)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
