"""
Add paper-ready summary table and final heatmaps to the analysis pipeline.

Inputs expected:
- results/descriptive_summary.csv
- results/correlation_summary.csv

Outputs:
- results/paper_ready_summary.csv
- reports/paper_ready_summary.md
- figures/heatmap_pearson_r.png
- figures/heatmap_tc_drop_pct.png
- figures/figure_summary_heatmaps.png
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def make_heatmap(df, value_col, title, filename, dataset_order, arch_order, fmt=".2f"):
    pivot = df.pivot(index="Dataset", columns="Architecture", values=value_col)
    pivot = pivot.loc[
        [d for d in dataset_order if d in pivot.index],
        [a for a in arch_order if a in pivot.columns]
    ]

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(pivot.values, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticklabels(pivot.index)
    ax.set_title(title)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            text = "nan" if pd.isna(val) else format(val, fmt)
            ax.text(j, i, text, ha="center", va="center")

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.set_ylabel(value_col)
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptive", default="results/descriptive_summary.csv")
    parser.add_argument("--correlation", default="results/correlation_summary.csv")
    parser.add_argument("--out_results", default="results")
    parser.add_argument("--out_figures", default="figures")
    parser.add_argument("--out_reports", default="reports")
    args = parser.parse_args()

    out_results = Path(args.out_results)
    out_figures = Path(args.out_figures)
    out_reports = Path(args.out_reports)

    out_results.mkdir(exist_ok=True)
    out_figures.mkdir(exist_ok=True)
    out_reports.mkdir(exist_ok=True)

    desc = pd.read_csv(args.descriptive)
    corr = pd.read_csv(args.correlation)

    desc_n = desc[desc["control"] == "normal"].copy()
    corr_n = corr[corr["control"] == "normal"].copy()

    paper = pd.merge(
        corr_n[["dataset", "architecture", "pearson_r", "pearson_p", "spearman_r", "spearman_p"]],
        desc_n[[
            "dataset", "architecture",
            "initial_tc_mean", "initial_tc_std",
            "final_tc_mean", "final_tc_std",
            "tc_drop_pct_mean", "tc_drop_pct_std",
            "final_accuracy_mean", "final_accuracy_std"
        ]],
        on=["dataset", "architecture"],
        how="inner"
    )

    paper = paper.rename(columns={
        "dataset": "Dataset",
        "architecture": "Architecture",
        "pearson_r": "Pearson r",
        "pearson_p": "p-value",
        "spearman_r": "Spearman rho",
        "spearman_p": "Spearman p-value",
        "initial_tc_mean": "Initial TC",
        "initial_tc_std": "Initial TC SD",
        "final_tc_mean": "Final TC",
        "final_tc_std": "Final TC SD",
        "tc_drop_pct_mean": "TC Drop %",
        "tc_drop_pct_std": "TC Drop % SD",
        "final_accuracy_mean": "Final Accuracy",
        "final_accuracy_std": "Final Accuracy SD"
    })

    paper["Dataset"] = paper["Dataset"].str.upper()
    paper["Architecture"] = paper["Architecture"].str.upper()

    dataset_order = ["XOR", "MOONS", "SPIRAL"]
    arch_order = ["MLP", "RNN"]
    paper["Dataset"] = pd.Categorical(paper["Dataset"], categories=dataset_order, ordered=True)
    paper["Architecture"] = pd.Categorical(paper["Architecture"], categories=arch_order, ordered=True)
    paper = paper.sort_values(["Dataset", "Architecture"]).reset_index(drop=True)

    paper.to_csv(out_results / "paper_ready_summary.csv", index=False)
    (out_reports / "paper_ready_summary.md").write_text(paper.to_markdown(index=False), encoding="utf-8")

    make_heatmap(
        paper, "Pearson r",
        "Pearson Correlation: Accuracy vs Total Correlation",
        out_figures / "heatmap_pearson_r.png",
        dataset_order, arch_order, ".2f"
    )

    make_heatmap(
        paper, "TC Drop %",
        "Total Correlation Drop Percentage",
        out_figures / "heatmap_tc_drop_pct.png",
        dataset_order, arch_order, ".1f"
    )

    pivot_r = paper.pivot(index="Dataset", columns="Architecture", values="Pearson r").loc[dataset_order, arch_order]
    pivot_drop = paper.pivot(index="Dataset", columns="Architecture", values="TC Drop %").loc[dataset_order, arch_order]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, pivot, title, label, fmt in [
        (axes[0], pivot_r, "Accuracy–TC Pearson r", "Pearson r", ".2f"),
        (axes[1], pivot_drop, "TC Drop (%)", "TC Drop %", ".1f"),
    ]:
        im = ax.imshow(pivot.values, aspect="auto")
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticklabels(pivot.index)
        ax.set_title(title)

        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                text = "nan" if pd.isna(val) else format(val, fmt)
                ax.text(j, i, text, ha="center", va="center")

        cbar = fig.colorbar(im, ax=ax)
        cbar.ax.set_ylabel(label)

    fig.suptitle("Summary of Statistical Integration Dynamics Across Tasks and Architectures")
    fig.tight_layout()
    fig.savefig(out_figures / "figure_summary_heatmaps.png", dpi=300)
    plt.close(fig)

    print("Done.")
    print(f"Saved: {out_results / 'paper_ready_summary.csv'}")
    print(f"Saved: {out_reports / 'paper_ready_summary.md'}")
    print(f"Saved: {out_figures / 'figure_summary_heatmaps.png'}")


if __name__ == "__main__":
    main()
