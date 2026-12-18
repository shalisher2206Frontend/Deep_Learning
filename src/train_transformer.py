"""Better model: a pretrained multilingual Transformer, fine-tuned on our data.

python src/train_transformer.py --seed 0
python src/train_transformer.py --seed 0 --max_len 32      # the tested choice
"""
import argparse, json, time, os
import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from common import *

MODEL = "distilbert-base-multilingual-cased"   # knows 104 languages incl. Kazakh and Russian

def run(texts, labels, model, tok, max_len, opt=None, bs=16):
    model.train(opt is not None)
    total, preds = 0.0, []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        y = torch.tensor(labels[i:i+bs])
        with torch.set_grad_enabled(opt is not None):
            out = model(**enc, labels=y)          # loss = cross-entropy inside the model
            if opt:
                opt.zero_grad(); out.loss.backward(); opt.step()
        total += out.loss.item() * len(y); preds += out.logits.argmax(1).tolist()
    return total / len(texts), preds

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--freeze", action="store_true", help="train only the last layer")
    a = p.parse_args()
    set_seed(a.seed); torch.set_num_threads(os.cpu_count())
    name = f"bert_len{a.max_len}{'_frozen' if a.freeze else ''}_seed{a.seed}"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(LABELS))
    if a.freeze:
        for n, prm in model.named_parameters():
            prm.requires_grad = n.startswith(("pre_classifier", "classifier"))
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr)
    tr_x, tr_y, _ = load_split("train"); va_x, va_y, _ = load_split("val")
    hist, best, t0 = [], -1, time.time()
    for ep in range(a.epochs):
        order = torch.randperm(len(tr_x)).tolist()
        tl, _ = run([tr_x[i] for i in order], [tr_y[i] for i in order], model, tok, a.max_len, opt)
        vl, vp = run(va_x, va_y, model, tok, a.max_len)
        f1 = metrics(va_y, vp)["macro_f1"]
        hist.append({"epoch": ep + 1, "train_loss": tl, "val_loss": vl, "val_macro_f1": f1}); print(hist[-1], flush=True)
        if f1 > best:
            best = f1; model.save_pretrained(f"{ROOT}/models/{name}"); tok.save_pretrained(f"{ROOT}/models/{name}")
    model = AutoModelForSequenceClassification.from_pretrained(f"{ROOT}/models/{name}")
    te_x, te_y, te_df = load_split("test")
    _, tp = run(te_x, te_y, model, tok, a.max_len)
    _, vp = run(va_x, va_y, model, tok, a.max_len)
    os.makedirs(f"{ROOT}/results/predictions", exist_ok=True)
    save_predictions(te_df, tp, f"{ROOT}/results/predictions/{name}.csv")
    json.dump(hist, open(f"{ROOT}/results/{name}_history.json", "w"), indent=1)
    m, vm = metrics(te_y, tp), metrics(va_y, vp)
    log_run({"run": name, "model": "bert" + ("_frozen" if a.freeze else ""), "seed": a.seed, "max_len": a.max_len,
             "epochs": a.epochs, "lr": a.lr, "val_macro_f1": round(vm["macro_f1"], 4),
             "test_accuracy": round(m["accuracy"], 4), "test_macro_f1": round(m["macro_f1"], 4),
             "minutes": round((time.time() - t0) / 60, 1), "note": ""})
    print(name, "TEST", m)

if __name__ == "__main__":
    main()
