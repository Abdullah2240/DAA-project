"""Experiment 2 - scalability sweep.

For each algorithm, we vary the *expected* session count by scaling
burst_lambda and baseline_lambda jointly. This produces n in roughly
{200, 500, 1000, 1500, 2000} on average, with 5 seeds per cell.
"""
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DEFAULT_SA, DEFAULT_WORKLOAD, Workload
from harness import bench, write_csv

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
SEEDS = list(range(1, 6))    # 5 seeds per (algo, n) cell

# We dial burst_lambda up and down to sweep n.
SCALE_FACTORS = [0.20, 0.50, 1.00, 1.50, 2.00]


def main():
    rows_all = []
    for sf in tqdm(SCALE_FACTORS, desc="scale factors"):
        w = Workload(
            burst_lambda    = DEFAULT_WORKLOAD.burst_lambda    * sf,
            baseline_lambda = DEFAULT_WORKLOAD.baseline_lambda * sf,
            # tighten capacity proportionally so utilisation stays roughly constant
            capacity        = DEFAULT_WORKLOAD.capacity        * sf,
        )
        for algo in ["RR", "LLF", "SA"]:
            rows = bench(algo, w, seeds=SEEDS, sa=DEFAULT_SA, quiet=True)
            for r in rows:
                # tag the row with the scale factor so the plot can group
                row_dict = r.__dict__.copy()
                row_dict["scale_factor"] = sf
                rows_all.append(row_dict)

    # Custom CSV write so we can include scale_factor
    import csv
    if rows_all:
        path = os.path.join(RESULTS_DIR, "exp2_scalability.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        keys = list(rows_all[0].keys())
        with open(path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows_all)
        print(f"wrote {len(rows_all)} rows to {path}")


if __name__ == "__main__":
    main()
