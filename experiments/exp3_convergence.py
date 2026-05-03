"""Experiment 3 - convergence trace for the SA showcase.

Records (current_cost, best_cost) at every iteration for one seed, so the
plot layer can show Metropolis acceptance spikes shrinking as T cools.
We pick a seed where SA visibly improves on the greedy seed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DEFAULT_WORKLOAD, SAParams
from generator import generate
from sa import run as run_sa

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# Demo-only SA params. Higher T_init and more proposals per temperature so
# the convergence plot picks up many Metropolis-driven improvement events
# instead of one big step. The benchmark runs (exp1, exp2, exp4) still use
# the DEFAULT_SA config.
DEMO_SA = SAParams(T_init=1000.0, T_min=0.001, alpha=0.95, ipt=300)


def main():
    w = DEFAULT_WORKLOAD
    # Try several seeds; pick the one with the most acceptances and largest
    # improvement window so the trace plot is genuinely informative.
    best_trace = None
    best_score = -1.0
    for seed in range(1, 11):
        s = generate(w, seed=seed)
        out = run_sa(s, w, sa=DEMO_SA, seed=42, record_trace=True)
        # score = (improvement of best over initial cost) * (acceptance count)
        improvement = max(out.trace_curr[0] - out.best_cost, 1e-9)
        score = improvement * out.accepted
        if score > best_score:
            best_score = score
            best_trace = (seed, out.trace_curr.copy(), out.trace_best.copy(),
                          out.iterations, out.accepted)

    seed, curr, best, iters, accepted = best_trace
    print(f"chose seed={seed}: iterations={iters}  accepted={accepted}  "
          f"start_cost={curr[0]:.4f}  best_cost={best[-1]:.4f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(
        os.path.join(RESULTS_DIR, "exp3_convergence.npz"),
        seed=seed, current=curr, best=best,
        iterations=iters, accepted=accepted,
    )


if __name__ == "__main__":
    main()
