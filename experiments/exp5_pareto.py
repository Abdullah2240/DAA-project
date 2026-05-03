"""Experiment 5 - Pareto front sweep over (w1, w2) with w1+w2=1.

Sweeping the cost weights traces an approximation of the L_max vs sigma^2
trade-off front. Saniya 2.3.3 mentions this; we make it real.
"""
import csv
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DEFAULT_SA, DEFAULT_WORKLOAD, Workload
from generator import generate
from harness import run_sa_full

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
W1_GRID = [0.10, 0.30, 0.50, 0.70, 0.90]
SEEDS   = [1, 2, 3]


def main():
    base = DEFAULT_WORKLOAD
    rows = []
    for w1 in tqdm(W1_GRID, desc="w1 sweep"):
        w = Workload(
            slot_seconds=base.slot_seconds, num_slots=base.num_slots,
            num_servers=base.num_servers, capacity=base.capacity,
            delta=base.delta, w1=w1, w2=1.0 - w1,
            burst_lambda=base.burst_lambda,
            baseline_lambda=base.baseline_lambda,
            burst_slots=base.burst_slots,
        )
        for seed in SEEDS:
            sessions = generate(w, seed=seed)
            r, _ = run_sa_full(w, sessions, seed=42, sa=DEFAULT_SA)
            rows.append({
                "w1":     w1,
                "w2":     1.0 - w1,
                "wseed":  seed,
                "L_max":  r.L_max,
                "sigma2": r.sigma2,
                "cost":   r.cost,
            })

    path = os.path.join(RESULTS_DIR, "exp5_pareto.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
