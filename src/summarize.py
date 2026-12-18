"""Mean and standard deviation over seeds for every experiment.

  python src/summarize.py      -> prints a table and writes results/summary.csv

An experiment = model + augmentation setting. Its seeds are averaged.
std uses ddof=1 (sample standard deviation), the pandas default.
"""
import pandas as pd

from common import ROOT


def main():
    df = pd.read_csv(ROOT / "results" / "test_metrics.csv")
    df["experiment"] = df.run_name.str.replace(r"_seed\d+$", "", regex=True)
    summary = df.groupby("experiment").agg(
        seeds=("run_name", "count"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
    ).round(4)
    summary.to_csv(ROOT / "results" / "summary.csv")
    print(summary.to_string())
    print("\n(std is empty for experiments with one seed)")


if __name__ == "__main__":
    main()
