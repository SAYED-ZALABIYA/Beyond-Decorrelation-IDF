"""
Run all Paper 2 experiments and write one unified CSV.
"""

import argparse
import csv
from pathlib import Path
from typing import List, Dict, Any

from train import ExperimentConfig, run_experiment


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--datasets", nargs="+", default=["xor", "moons", "spiral"])
    parser.add_argument("--architectures", nargs="+", default=["mlp", "rnn"])
    parser.add_argument("--controls", nargs="+", default=["normal", "random_labels", "untrained", "frozen_features"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--n_samples", type=int, default=1024)
    parser.add_argument("--output", type=str, default="results/pilot_expanded_results.csv")
    parser.add_argument("--quick", type=int, default=0)

    return parser.parse_args()


def write_csv(rows: List[Dict[str, Any]], output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    all_fields = []
    for row in rows:
        for key in row.keys():
            if key not in all_fields:
                all_fields.append(key)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = parse_args()

    if args.quick:
        args.datasets = ["xor", "moons"]
        args.architectures = ["mlp", "rnn"]
        args.controls = ["normal", "random_labels", "untrained"]
        args.seeds = [0, 1]
        args.epochs = 10

    all_rows = []

    total = len(args.datasets) * len(args.architectures) * len(args.controls) * len(args.seeds)
    index = 0

    for dataset in args.datasets:
        for architecture in args.architectures:
            for control in args.controls:
                for seed in args.seeds:
                    index += 1
                    cfg = ExperimentConfig(
                        dataset=dataset,
                        architecture=architecture,
                        control=control,
                        seed=seed,
                        epochs=args.epochs,
                        n_samples=args.n_samples,
                    )

                    print(f"[{index}/{total}] {cfg}")
                    rows = run_experiment(cfg)
                    all_rows.extend(rows)

    write_csv(all_rows, args.output)
    print(f"Done. Wrote {len(all_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
