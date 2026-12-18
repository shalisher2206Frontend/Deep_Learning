"""Train one model with one seed.

Examples:
  python src/train.py --model scratch  --seed 0
  python src/train.py --model finetune --seed 0
  python src/train.py --model frozen   --seed 0
  python src/train.py --model scratch  --seed 0 --no-augment

What happens, in order:
  1. read splits/train.csv and splits/val.csv
  2. build the model
  3. for each epoch: learn on train, then measure on val
  4. keep the epoch with the best val macro-F1 (the test set is NOT used here)
  5. save weights, loss history and settings in runs/<run_name>/
  6. add one row to experiments/log.csv
"""
import argparse
import json
import platform
import sys
import time
from datetime import datetime

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import CLASSES, ROOT, BanknoteDataset, get_transforms, set_seed
from metrics import compute_metrics
from models import build_model, count_trainable

DEFAULTS = {  # chosen on validation data, see the README
    "scratch":  {"epochs": 40, "lr": 1e-3},
    "finetune": {"epochs": 15, "lr": 1e-4},
    "frozen":   {"epochs": 15, "lr": 1e-3},
}


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the data. If optimizer is given we learn, otherwise we only measure."""
    training = optimizer is not None
    model.train(training)          # train mode: dropout on, batch norm updates
    total_loss, labels, preds = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)                  # forward pass: photo -> 6 scores
            loss = loss_fn(logits, y)          # how wrong are the scores?
            if training:
                optimizer.zero_grad()          # forget old gradients
                loss.backward()                # backpropagation: who is to blame?
                optimizer.step()               # change the weights a little
            total_loss += loss.item() * len(y)
            labels += [CLASSES[i] for i in y.tolist()]
            preds += [CLASSES[i] for i in logits.argmax(1).tolist()]
    m = compute_metrics(labels, preds)
    return total_loss / len(loader.dataset), m["accuracy"], m["macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["scratch", "finetune", "frozen"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="only for quick tests offline")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    epochs = args.epochs or DEFAULTS[args.model]["epochs"]
    lr = args.lr or DEFAULTS[args.model]["lr"]
    augment = not args.no_augment
    run_name = f"{args.model}_{'aug' if augment else 'noaug'}_seed{args.seed}"
    run_dir = ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = BanknoteDataset(ROOT / "splits" / "train.csv", get_transforms(True, augment))
    val_ds = BanknoteDataset(ROOT / "splits" / "val.csv", get_transforms(False, False))
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, generator=g)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers)

    model = build_model(args.model, len(CLASSES), pretrained=not args.no_pretrained).to(device)
    # Cross-entropy: small when the model gives a high probability to the right class.
    loss_fn = nn.CrossEntropyLoss()
    # Adam: gradient descent that adapts the step size for every weight.
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=lr, weight_decay=1e-4)

    print(f"run {run_name} | device {device} | train {len(train_ds)} | val {len(val_ds)} "
          f"| trainable params {count_trainable(model):,}")

    history, best_f1, best_epoch = [], -1.0, -1
    start = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_dl, loss_fn, device, optimizer)
        va_loss, va_acc, va_f1 = run_epoch(model, val_dl, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "val_macro_f1": va_f1})
        flag = ""
        if va_f1 > best_f1:            # keep the best epoch, judged on VALIDATION only
            best_f1, best_epoch = va_f1, epoch
            torch.save({"model": args.model, "classes": CLASSES,
                        "state_dict": model.state_dict()}, run_dir / "best.pt")
            flag = "  <- best so far, saved"
        print(f"epoch {epoch:3d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.3f} F1 {va_f1:.3f}{flag}")

    minutes = (time.time() - start) / 60
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    config = {
        "run_name": run_name, "model": args.model, "seed": args.seed, "epochs": epochs,
        "lr": lr, "batch_size": args.batch_size, "augment": augment,
        "pretrained": not args.no_pretrained, "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1, "minutes": round(minutes, 2),
        "torch": torch.__version__, "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "command": "python src/train.py " + " ".join(sys.argv[1:]),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    # Experiment log: one row per run. Add failed runs by hand with status=failed.
    log = ROOT / "experiments" / "log.csv"
    row = pd.DataFrame([{
        "date": config["finished_at"], "run_name": run_name, "model": args.model,
        "augment": augment, "seed": args.seed, "epochs": epochs, "lr": lr,
        "best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": "", "test_macro_f1": "", "gpu": config["gpu"],
        "minutes": config["minutes"], "status": "finished", "command": config["command"],
        "notes": args.notes,
    }])
    row.to_csv(log, mode="a", header=not log.exists(), index=False)
    print(f"done in {minutes:.1f} min. best epoch {best_epoch}, val macro-F1 {best_f1:.4f}")


if __name__ == "__main__":
    main()
