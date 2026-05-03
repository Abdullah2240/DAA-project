"""Experiment 6 - empirical complexity verification.

We measure SA wall-clock time as a function of session count n. By
Anosh 3.8, total time is O((n + I) * m * p) where I = i* * ipt is
fixed by hyperparameters. So with m, p, ipt, alpha, T_init, T_min held
constant, time should grow approximately linearly in n once n becomes
non-negligible relative to I.

We fit a log-log slope to confirm the scaling matches theory.
"""
import csv
import os
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DEFAULT_SA, DEFAULT_WORKLOAD, Workload
from generator import generate
from sa import run as run_sa

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
SCALE_FACTORS = [0.10, 0.30, 1.00, 3.00, 6.00]   # produces n roughly 100 .. 6000
SEEDS = [1, 2, 3, 4, 5]


def main():
    base = DEFAULT_WORKLOAD
    rows = []
    for sf in tqdm(SCALE_FACTORS, desc="n sweep"):
        w = Workload(
            burst_lambda    = base.burst_lambda    * sf,
            baseline_lambda = base.baseline_lambda * sf,
            capacity        = base.capacity        * sf,  # keep utilisation roughly fixed
        )
        for seed in SEEDS:
            sessions = generate(w, seed=seed)
            t0 = time.perf_counter()
            out = run_sa(sessions, w, sa=DEFAULT_SA, seed=42)
            dt = time.perf_counter() - t0
            rows.append({
                "scale_factor": sf,
                "n":            len(sessions),
                "wseed":        seed,
                "runtime_s":    dt,
                "iterations":   out.iterations,
                "accepted":     out.accepted,
            })

    path = os.path.join(RESULTS_DIR, "exp6_complexity.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")

    # Quick log-log slope fit so we can print it for sanity
    ns  = np.array([r["n"]          for r in rows], dtype=float)
    rts = np.array([r["runtime_s"]  for r in rows], dtype=float)
    keep = (ns > 0) & (rts > 0)
    slope, intercept = np.polyfit(np.log(ns[keep]), np.log(rts[keep]), 1)
    print(f"log-log slope (runtime vs n) = {slope:.3f}")
    print("Anosh 3.8 predicts slope ~1 once n is large vs I.")


if __name__ == "__main__":
    main()
