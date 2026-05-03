"""Experiment 1 - headline comparison RR vs LLF vs SA.

Runs each algorithm on `n_seeds` workload instances at the nominal
calibration. Writes one CSV per algorithm and a combined summary.
The plotting/notebook layer reads these CSVs.
"""
import os
import sys

import numpy as np
from tqdm import tqdm

# Allow running this file directly: python experiments/exp1_headline.py
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DEFAULT_SA, DEFAULT_WORKLOAD
from harness import bench, write_csv

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
N_SEEDS = 10                       # multi-seed bands need >= 5; use 10 for tighter CIs
SEEDS = list(range(1, N_SEEDS + 1))


def main():
    w = DEFAULT_WORKLOAD
    print(f"Workload: m={w.num_servers} p={w.num_slots} C={w.capacity} "
          f"delta={w.delta} burst_lambda={w.burst_lambda}")
    print(f"Seeds: {SEEDS}")

    all_rows = []
    for algo in tqdm(["RR", "LLF", "SA"], desc="algorithms"):
        rows = bench(algo, w, seeds=SEEDS, sa=DEFAULT_SA, quiet=True)
        write_csv(os.path.join(RESULTS_DIR, f"exp1_{algo}.csv"), rows)
        all_rows.extend(rows)

    write_csv(os.path.join(RESULTS_DIR, "exp1_all.csv"), all_rows)

    # Print summary
    print("\nMean ± std across seeds:")
    for algo in ["RR", "LLF", "SA"]:
        sub = [r for r in all_rows if r.algo == algo]
        costs = np.array([r.cost     for r in sub])
        lmax  = np.array([r.L_max    for r in sub])
        sig   = np.array([r.sigma2   for r in sub])
        feas  = np.mean([r.feasible for r in sub])
        print(f"  {algo:>3s}: cost={costs.mean():.4f} ± {costs.std():.4f}   "
              f"Lmax={lmax.mean():.2f} ± {lmax.std():.2f}   "
              f"sigma2={sig.mean():.2f} ± {sig.std():.2f}   "
              f"feasible_frac={feas:.2f}")


if __name__ == "__main__":
    main()
