
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def ensure_dirs():
    for d in ["results", "figures", "reports"]:
        Path(d).mkdir(exist_ok=True)

def smooth(values, window=3):
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) < window:
        return values
    return pd.Series(values).rolling(window=window, center=True, min_periods=1).mean().to_numpy()

def classify_curve(epochs, tc, stable_threshold=0.05, monotonic_fraction=0.70, smoothing_window=3):
    order = np.argsort(epochs)
    tc = smooth(np.asarray(tc, dtype=float)[order], smoothing_window)
    initial, final = float(tc[0]), float(tc[-1])
    rel = 0.0 if abs(initial) < 1e-12 else (final - initial) / abs(initial)
    diffs = np.diff(tc)

    if len(diffs) == 0:
        pos_frac = neg_frac = 0.0
        turning_points = 0
    else:
        pos_frac = float(np.mean(diffs > 0))
        neg_frac = float(np.mean(diffs < 0))
        signs = np.sign(diffs[np.abs(diffs) > 1e-8])
        turning_points = int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0

    if abs(rel) < stable_threshold:
        pattern = "Stable"
    elif rel < 0 and neg_frac >= monotonic_fraction:
        pattern = "Monotonic Decay"
    elif rel > 0 and pos_frac >= monotonic_fraction:
        pattern = "Monotonic Growth"
    else:
        pattern = "Non-monotonic"

    return pattern, {
        "initial_tc": initial,
        "final_tc": final,
        "delta_tc": final - initial,
        "tc_change_pct": 100.0 * rel,
        "positive_fraction": pos_frac,
        "negative_fraction": neg_frac,
        "turning_points": turning_points,
        "tc_min": float(np.min(tc)),
        "tc_max": float(np.max(tc)),
        "tc_range": float(np.max(tc) - np.min(tc)),
    }

def analyze(df, control="normal", stable_threshold=0.05, monotonic_fraction=0.70, smoothing_window=3):
    df = df[df["control"] == control].copy()
    seed_rows = []
    for (dataset, arch, ctrl, seed), g in df.groupby(["dataset", "architecture", "control", "seed"]):
        pattern, stats = classify_curve(g["epoch"], g["tc_sum"], stable_threshold, monotonic_fraction, smoothing_window)
        final = g.sort_values("epoch").tail(1).iloc[0]
        seed_rows.append({
            "dataset": dataset, "architecture": arch, "control": ctrl, "seed": seed,
            "trajectory_type": "seed", "pattern": pattern,
            "final_accuracy": final["accuracy"], "final_loss": final["loss"], **stats
        })

    mean_rows = []
    mean_df = df.groupby(["dataset", "architecture", "control", "epoch"]).agg(
        tc_sum=("tc_sum", "mean"),
        tc_std=("tc_sum", "std"),
        accuracy=("accuracy", "mean"),
        loss=("loss", "mean")
    ).reset_index()

    for (dataset, arch, ctrl), g in mean_df.groupby(["dataset", "architecture", "control"]):
        pattern, stats = classify_curve(g["epoch"], g["tc_sum"], stable_threshold, monotonic_fraction, smoothing_window)
        final = g.sort_values("epoch").tail(1).iloc[0]
        mean_rows.append({
            "dataset": dataset, "architecture": arch, "control": ctrl,
            "trajectory_type": "mean", "pattern": pattern,
            "final_accuracy": final["accuracy"], "final_loss": final["loss"], **stats
        })

    return pd.DataFrame(seed_rows), pd.DataFrame(mean_rows), mean_df

def plot_mean_patterns(mean_df, mean_patterns):
    groups = list(mean_df.groupby(["dataset", "architecture"]))
    ncols, nrows = 2, int(np.ceil(len(groups) / 2))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4*nrows), squeeze=False)

    for ax, ((dataset, arch), g) in zip(axes.flatten(), groups):
        g = g.sort_values("epoch")
        ax.plot(g["epoch"], g["tc_sum"], linewidth=2)
        ax.fill_between(g["epoch"], g["tc_sum"] - g["tc_std"].fillna(0), g["tc_sum"] + g["tc_std"].fillna(0), alpha=0.20)
        match = mean_patterns[(mean_patterns["dataset"] == dataset) & (mean_patterns["architecture"] == arch)]
        pattern = match["pattern"].iloc[0]
        change = match["tc_change_pct"].iloc[0]
        ax.set_title(f"{dataset.upper()} / {arch.upper()} — {pattern} ({change:.1f}%)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Total Correlation")
        ax.grid(alpha=0.25)

    for ax in axes.flatten()[len(groups):]:
        ax.axis("off")

    fig.suptitle("Observed TC Dynamics Patterns Across Tasks and Architectures")
    fig.tight_layout()
    fig.savefig("figures/observed_tc_patterns.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_pattern_counts(seed_patterns):
    counts = seed_patterns.groupby("pattern").size().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values)
    plt.ylabel("Number of seed-level trajectories")
    plt.title("Frequency of Observed TC Dynamics Patterns")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("figures/pattern_frequency.png", dpi=300, bbox_inches="tight")
    plt.close()

def df_to_md(df):
    return df.to_string(index=False)

def write_report(seed_patterns, mean_patterns, counts):
    lines = []
    lines.append("# TC Dynamics Pattern Analysis\n")
    lines.append("## Goal\n")
    lines.append("Classify Total Correlation trajectories into observed integration dynamics patterns.\n")
    lines.append("## Pattern Definitions\n")
    lines.append("- Monotonic Decay: TC decreases across training with mostly negative local changes.")
    lines.append("- Monotonic Growth: TC increases across training with mostly positive local changes.")
    lines.append("- Stable: initial-to-final TC change is small.")
    lines.append("- Non-monotonic: TC changes substantially but direction is mixed.\n")
    lines.append("## Mean Trajectory Patterns\n")
    lines.append(df_to_md(mean_patterns))
    lines.append("\n## Seed-Level Pattern Counts\n")
    lines.append(df_to_md(counts))
    lines.append("\n## Interpretation\n")
    lines.append("These categories move the project from raw correlation values toward a theory of integration dynamics.")
    lines.append("Next step: connect each pattern to task geometry and architecture.")
    Path("reports/pattern_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--control", default="normal")
    parser.add_argument("--stable_threshold", type=float, default=0.05)
    parser.add_argument("--monotonic_fraction", type=float, default=0.70)
    parser.add_argument("--smoothing_window", type=int, default=3)
    args = parser.parse_args()

    ensure_dirs()
    df = pd.read_csv(args.csv)
    required = {"dataset", "architecture", "control", "seed", "epoch", "accuracy", "loss", "tc_sum"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    seed_patterns, mean_patterns, mean_df = analyze(
        df, args.control, args.stable_threshold, args.monotonic_fraction, args.smoothing_window
    )
    counts = seed_patterns.groupby(["dataset", "architecture", "pattern"]).size().reset_index(name="count")

    seed_patterns.to_csv("results/pattern_classification_by_seed.csv", index=False)
    mean_patterns.to_csv("results/pattern_classification_mean.csv", index=False)
    counts.to_csv("results/pattern_counts.csv", index=False)

    plot_mean_patterns(mean_df, mean_patterns)
    plot_pattern_counts(seed_patterns)
    write_report(seed_patterns, mean_patterns, counts)

    print("Pattern analysis completed.")
    print("Saved outputs in results/, figures/, reports/")

if __name__ == "__main__":
    main()
