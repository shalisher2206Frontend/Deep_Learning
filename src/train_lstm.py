"""Baseline: an LSTM that learns from zero (no pretraining).

python src/train_lstm.py --seed 0
"""
import argparse, collections, json, re, time, os
import torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *

def tokenize(text):
    """Cut text into lowercase words (works for Kazakh and Russian letters)."""
    return re.findall(r"\w+|[!?]", text.lower())

class Vocab:
    def __init__(self, texts, min_freq=2):
        c = collections.Counter(w for t in texts for w in tokenize(t))
        self.itos = ["<pad>", "<unk>"] + [w for w, n in c.most_common() if n >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
    def encode(self, text, max_len):
        ids = [self.stoi.get(w, 1) for w in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb=128, hidden=128, n_classes=4, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)   # word -> vector
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, n_classes)               # vector -> 4 scores
    def forward(self, x):
        mask = (x != 0).unsqueeze(-1)                     # 1 for real words, 0 for padding
        h, _ = self.lstm(self.emb(x))                     # (batch, words, 2*hidden)
        h = h.masked_fill(~mask, -1e9).max(dim=1).values  # max over words
        return self.out(self.drop(h))

def run(texts, labels, model, vocab, max_len, opt=None, bs=64):
    """One pass over the data. Trains if opt is given. Returns loss and predictions."""
    model.train(opt is not None)
    loss_fn = nn.CrossEntropyLoss()
    total, preds = 0.0, []
    for i in range(0, len(texts), bs):
        x = torch.tensor([vocab.encode(t, max_len) for t in texts[i:i+bs]])
        y = torch.tensor(labels[i:i+bs])
        with torch.set_grad_enabled(opt is not None):
            logits = model(x)
            loss = loss_fn(logits, y)
            if opt:
                opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * len(y); preds += logits.argmax(1).tolist()
    return total / len(texts), preds

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    a = p.parse_args()
    set_seed(a.seed)
    name = f"lstm_len{a.max_len}_seed{a.seed}"
    tr_x, tr_y, _ = load_split("train"); va_x, va_y, _ = load_split("val")
    vocab = Vocab(tr_x)
    model = LSTMClassifier(len(vocab.itos))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    hist, best, t0 = [], -1, time.time()
    os.makedirs(f"{ROOT}/models", exist_ok=True)
    for ep in range(a.epochs):
        order = torch.randperm(len(tr_x)).tolist()
        tl, _ = run([tr_x[i] for i in order], [tr_y[i] for i in order], model, vocab, a.max_len, opt)
        vl, vp = run(va_x, va_y, model, vocab, a.max_len)
        f1 = metrics(va_y, vp)["macro_f1"]
        hist.append({"epoch": ep + 1, "train_loss": tl, "val_loss": vl, "val_macro_f1": f1})
        print(hist[-1])
        if f1 > best:  # keep the epoch that is best on VALIDATION (never test)
            best = f1
            torch.save({"state": model.state_dict(), "itos": vocab.itos, "max_len": a.max_len}, f"{ROOT}/models/{name}.pt")
    # evaluate the best checkpoint on the test set, once
    ck = torch.load(f"{ROOT}/models/{name}.pt"); model.load_state_dict(ck["state"])
    te_x, te_y, te_df = load_split("test")
    _, tp = run(te_x, te_y, model, vocab, a.max_len)
    _, vp = run(va_x, va_y, model, vocab, a.max_len)
    os.makedirs(f"{ROOT}/results/predictions", exist_ok=True)
    save_predictions(te_df, tp, f"{ROOT}/results/predictions/{name}.csv")
    json.dump(hist, open(f"{ROOT}/results/{name}_history.json", "w"), indent=1)
    m, vm = metrics(te_y, tp), metrics(va_y, vp)
    log_run({"run": name, "model": "lstm", "seed": a.seed, "max_len": a.max_len, "epochs": a.epochs, "lr": a.lr,
             "val_macro_f1": round(vm["macro_f1"], 4), "test_accuracy": round(m["accuracy"], 4),
             "test_macro_f1": round(m["macro_f1"], 4), "minutes": round((time.time() - t0) / 60, 1), "note": ""})
    print(name, "TEST", m)

if __name__ == "__main__":
    main()
