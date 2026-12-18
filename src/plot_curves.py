"""Plot train and validation loss for every run.

  python src/plot_curves.py    -> results/curves/<experiment>.png (all seeds in one picture)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT


def main():
    runs = sorted(p for p in (ROOT / "runs").iterdir() if (p / "history.csv").exists())
    experiments = {}
    for r in runs:
        exp = r.name.rsplit("_seed", 1)[0]
        experiments.setdefault(exp, []).append(r)

    out_dir = ROOT / "results" / "curves"
    out_dir.mkdir(parents=True, exist_ok=True)
    for exp, exp_runs in experiments.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, r in enumerate(exp_runs):
            h = pd.read_csv(r / "history.csv")
            seed = r.name.rsplit("_seed", 1)[1]
            ax.plot(h.epoch, h.train_loss, color=f"C{i}", label=f"train, seed {seed}")
            ax.plot(h.epoch, h.val_loss, color=f"C{i}", linestyle="--", label=f"val, seed {seed}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title(f"{exp}: solid = train, dashed = validation")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"{exp}.png", dpi=150)
        plt.close(fig)
        print(f"saved {out_dir / (exp + '.png')}")


if __name__ == "__main__":
    main()
