"""
Plot first Paper 2 figures from the unified CSV.
"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/pilot_expanded_results.csv")
    parser.add_argument("--outdir", default="figures")
    return parser.parse_args()


def plot_accuracy_vs_tc(df: pd.DataFrame, outdir: Path):
    trained = df[(df["control"] == "normal") & (df["epoch"] > 0)]

    plt.figure(figsize=(8, 6))
    for (dataset, architecture), g in trained.groupby(["dataset", "architecture"]):
        plt.scatter(g["tc_sum"], g["accuracy"], alpha=0.6, label=f"{dataset}-{architecture}")

    plt.xlabel("Total Correlation (TC)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Total Correlation Across Tasks and Architectures")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outdir / "figure_1_accuracy_vs_tc.png", dpi=300)
    plt.close()


def plot_tc_decay(df: pd.DataFrame, outdir: Path):
    trained = df[(df["control"] == "normal") & (df["epoch"] > 0)]

    grouped = trained.groupby(["dataset", "architecture", "epoch"])["tc_sum"].agg(["mean", "std"]).reset_index()

    plt.figure(figsize=(9, 6))
    for (dataset, architecture), g in grouped.groupby(["dataset", "architecture"]):
        label = f"{dataset}-{architecture}"
        plt.plot(g["epoch"], g["mean"], label=label)
        plt.fill_between(
            g["epoch"],
            g["mean"] - g["std"].fillna(0),
            g["mean"] + g["std"].fillna(0),
            alpha=0.15,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Mean TC ± STD")
    plt.title("TC Decay Curves Across Tasks and Architectures")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outdir / "figure_2_tc_decay_mean_std.png", dpi=300)
    plt.close()


def plot_controls(df: pd.DataFrame, outdir: Path):
    final_epoch = df["epoch"].max()
    sub = df[df["epoch"].isin([0, final_epoch]) | (df["control"] != "untrained")]

    final_rows = sub.sort_values("epoch").groupby(["dataset", "architecture", "control", "seed"]).tail(1)

    summary = final_rows.groupby(["control"])["tc_sum"].agg(["mean", "std"]).reset_index()

    plt.figure(figsize=(7, 5))
    plt.bar(summary["control"], summary["mean"], yerr=summary["std"].fillna(0), capsize=4)
    plt.ylabel("Final TC")
    plt.title("Control Comparison: Final Statistical Integration")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(outdir / "figure_3_controls_final_tc.png", dpi=300)
    plt.close()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)

    plot_accuracy_vs_tc(df, outdir)
    plot_tc_decay(df, outdir)
    plot_controls(df, outdir)

    print(f"Figures saved to {outdir}")


if __name__ == "__main__":
    main()
