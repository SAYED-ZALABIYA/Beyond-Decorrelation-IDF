
"""
Control analysis for Paper 2 integration dynamics.

Run:
python code/control_analysis.py --csv results/pilot_expanded_results.csv

Outputs:
- results/control_final_rows.csv
- results/control_final_summary.csv
- results/control_pairwise_tests.csv
- results/control_corrected_pvalues.csv
- figures/control_comparison_per_task.png
- reports/control_analysis_report.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def ensure_dirs() -> None:
    for d in ["results", "figures", "reports"]:
        Path(d).mkdir(exist_ok=True)


def final_rows(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values("epoch")
        .groupby(["dataset", "architecture", "control", "seed"], as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]

    if len(a) < 2 or len(b) < 2:
        return np.nan

    pooled_var = ((len(a)-1) * np.var(a, ddof=1) + (len(b)-1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2)

    if pooled_var <= 0:
        return np.nan

    return float((np.mean(a) - np.mean(b)) / np.sqrt(pooled_var))


def bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    return [np.nan if np.isnan(p) else float(min(p * m, 1.0)) for p in pvals]


def benjamini_hochberg(pvals: List[float]) -> List[float]:
    pvals = np.asarray(pvals, dtype=float)
    corrected = np.full_like(pvals, np.nan, dtype=float)

    valid = ~np.isnan(pvals)
    pv = pvals[valid]
    m = len(pv)

    if m == 0:
        return corrected.tolist()

    order = np.argsort(pv)
    ranked = pv[order]

    adj = np.empty(m, dtype=float)
    prev = 1.0

    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * m / rank
        prev = min(prev, val)
        adj[i] = min(prev, 1.0)

    restored = np.empty(m, dtype=float)
    restored[order] = adj
    corrected[valid] = restored

    return corrected.tolist()


def summarize_controls(final_df: pd.DataFrame) -> pd.DataFrame:
    return (
        final_df.groupby(["dataset", "architecture", "control"])
        .agg(
            n=("seed", "count"),
            final_tc_mean=("tc_sum", "mean"),
            final_tc_std=("tc_sum", "std"),
            final_accuracy_mean=("accuracy", "mean"),
            final_accuracy_std=("accuracy", "std"),
            final_loss_mean=("loss", "mean"),
            final_loss_std=("loss", "std"),
        )
        .reset_index()
        .sort_values(["dataset", "architecture", "control"])
    )


def pairwise_tests(final_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    comparisons = ["random_labels", "untrained", "frozen_features"]

    for (dataset, architecture), g in final_df.groupby(["dataset", "architecture"]):
        normal = g[g["control"] == "normal"]["tc_sum"].to_numpy(dtype=float)

        for control in comparisons:
            other = g[g["control"] == control]["tc_sum"].to_numpy(dtype=float)

            if len(normal) >= 2 and len(other) >= 2:
                t_stat, p_val = stats.ttest_ind(normal, other, equal_var=False, nan_policy="omit")
                u_stat, mw_p = stats.mannwhitneyu(normal, other, alternative="two-sided")
            else:
                t_stat = p_val = u_stat = mw_p = np.nan

            rows.append({
                "dataset": dataset,
                "architecture": architecture,
                "comparison": f"normal_vs_{control}",
                "normal_n": len(normal),
                "control_n": len(other),
                "normal_mean_tc": float(np.mean(normal)) if len(normal) else np.nan,
                "control_mean_tc": float(np.mean(other)) if len(other) else np.nan,
                "mean_difference_normal_minus_control": float(np.mean(normal) - np.mean(other)) if len(normal) and len(other) else np.nan,
                "cohen_d": cohen_d(normal, other),
                "welch_t": float(t_stat) if not np.isnan(t_stat) else np.nan,
                "welch_p_raw": float(p_val) if not np.isnan(p_val) else np.nan,
                "mannwhitney_u": float(u_stat) if not np.isnan(u_stat) else np.nan,
                "mannwhitney_p_raw": float(mw_p) if not np.isnan(mw_p) else np.nan,
            })

    out = pd.DataFrame(rows)
    out["welch_p_bonferroni"] = bonferroni(out["welch_p_raw"].tolist())
    out["welch_p_fdr_bh"] = benjamini_hochberg(out["welch_p_raw"].tolist())
    out["mannwhitney_p_bonferroni"] = bonferroni(out["mannwhitney_p_raw"].tolist())
    out["mannwhitney_p_fdr_bh"] = benjamini_hochberg(out["mannwhitney_p_raw"].tolist())
    out["welch_significant_fdr_0.05"] = out["welch_p_fdr_bh"] < 0.05
    out["mannwhitney_significant_fdr_0.05"] = out["mannwhitney_p_fdr_bh"] < 0.05
    return out


def plot_controls(summary: pd.DataFrame, output: str = "figures/control_comparison_per_task.png") -> None:
    datasets = sorted(summary["dataset"].unique())
    archs = sorted(summary["architecture"].unique())
    nrows = len(datasets)
    ncols = len(archs)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
    desired_order = ["normal", "random_labels", "untrained", "frozen_features"]

    for i, dataset in enumerate(datasets):
        for j, arch in enumerate(archs):
            ax = axes[i][j]
            sub = summary[(summary["dataset"] == dataset) & (summary["architecture"] == arch)].copy()
            sub["control"] = pd.Categorical(sub["control"], categories=desired_order, ordered=True)
            sub = sub.sort_values("control")

            ax.bar(
                sub["control"].astype(str),
                sub["final_tc_mean"],
                yerr=sub["final_tc_std"].fillna(0),
                capsize=4,
            )
            ax.set_title(f"{dataset.upper()} / {arch.upper()}")
            ax.set_ylabel("Final Total Correlation")
            ax.tick_params(axis="x", rotation=30)
            ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Control Comparison of Final Total Correlation by Task and Architecture", fontsize=14)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(summary: pd.DataFrame, tests: pd.DataFrame) -> None:
    lines = []
    lines.append("# Control Analysis Report\n")
    lines.append("## Purpose\n")
    lines.append("This analysis tests whether final Total Correlation under normal training differs from control conditions within each dataset and architecture.\n")
    lines.append("## Control Summary\n")
    lines.append(summary.to_string(index=False))
    lines.append("\n## Pairwise Tests\n")
    lines.append(tests.to_string(index=False))
    lines.append("\n## Interpretation Guide\n")
    lines.append("- Use FDR-corrected p-values as the primary multiple-comparison correction.")
    lines.append("- Bonferroni is more conservative and is also provided.")
    lines.append("- Large error bars or non-significant tests indicate that more seeds may be required.")
    lines.append("- Interpret controls per task and architecture, not as one aggregate plot.")
    Path("reports/control_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    args = parser.parse_args()

    ensure_dirs()
    df = pd.read_csv(args.csv)

    required = {"dataset", "architecture", "control", "seed", "epoch", "accuracy", "loss", "tc_sum"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    final_df = final_rows(df)
    summary = summarize_controls(final_df)
    tests = pairwise_tests(final_df)

    final_df.to_csv("results/control_final_rows.csv", index=False)
    summary.to_csv("results/control_final_summary.csv", index=False)
    tests.to_csv("results/control_pairwise_tests.csv", index=False)
    tests.to_csv("results/control_corrected_pvalues.csv", index=False)

    plot_controls(summary)
    write_report(summary, tests)

    print("Control analysis completed.")
    print("Saved: results/control_final_summary.csv")
    print("Saved: results/control_pairwise_tests.csv")
    print("Saved: results/control_corrected_pvalues.csv")
    print("Saved: figures/control_comparison_per_task.png")
    print("Saved: reports/control_analysis_report.md")


if __name__ == "__main__":
    main()
