"""Experiment 4 - parameter sensitivity grid (alpha x T_init x T_min).

The 18-cell variant: alpha in {0.90, 0.95, 0.99}, T_init in {50, 100, 500},
and T_min in {0.001, 0.01}. Each cell is run on 5 workload seeds with
the same SA random seed (so what we measure is workload variation, not
RNG noise).
"""
import csv
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DEFAULT_WORKLOAD, SAParams
from generator import generate
from harness import run_sa_full

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

ALPHAS  = [0.90, 0.95, 0.99]
T_INITS = [50.0, 100.0, 500.0]
T_MINS  = [0.001, 0.01]
WORKLOAD_SEEDS = [1, 2, 3, 4, 5]


def main():
    w = DEFAULT_WORKLOAD
    rows = []
    grid_iter = [(a, t0, tm) for a in ALPHAS for t0 in T_INITS for tm in T_MINS]
    for alpha, T0, T_min in tqdm(grid_iter, desc="grid"):
        sa = SAParams(T_init=T0, T_min=T_min, alpha=alpha, ipt=100)
        for seed in WORKLOAD_SEEDS:
            sessions = generate(w, seed=seed)
            r, _ = run_sa_full(w, sessions, seed=42, sa=sa)
            rows.append({
                "alpha":   alpha,
                "T_init":  T0,
                "T_min":   T_min,
                "wseed":   seed,
                "cost":    r.cost,
                "L_max":   r.L_max,
                "sigma2":  r.sigma2,
                "feasible": r.feasible,
                "runtime_s": r.runtime_s,
                "iterations": r.iterations,
                "accepted":   r.accepted,
            })

    path = os.path.join(RESULTS_DIR, "exp4_sensitivity.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
