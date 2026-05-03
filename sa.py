"""Simulated Annealing engine.

This is a direct translation of Anosh's pseudocode (section 3.2 GreedySeed,
section 3.3 GenerateNeighbor, section 3.4 SA main loop). Every commit-time mutation of
the Load matrix and the assignment array happens in the main loop only -
GenerateNeighbor mutates Load *temporarily* so it can compute new_cost,
then restores it before returning. This is the contract the loop
invariant in section 3.5 relies on.

The engine optionally records a per-iteration trace of (current_cost,
best_cost) so the convergence plot can be drawn afterwards.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import math
import numpy as np

from baselines import llf_seed
from config import DEFAULT_SA, SAParams, Workload
from generator import Session
from metrics import cost as compute_cost


@dataclass
class SAOutput:
    assignments: List[Optional[Tuple[int, int]]]
    load:        np.ndarray
    best_cost:   float
    iterations:  int          # total proposals attempted (incl. rejected)
    accepted:    int          # commits actually applied
    trace_curr:  Optional[np.ndarray] = None   # per-iteration current cost
    trace_best:  Optional[np.ndarray] = None   # per-iteration best cost


def _generate_neighbor(
    sessions, n, assignments, load, m, p, delta, capacity, w1, w2, curr_cost, rng
):
    """Anosh 3.3.

    Returns either None (no-op or infeasible) or a tuple
        (i, k_new, t_new, k_old, t_old, new_cost, delta_cost)
    Load is mutated and *restored* - caller sees Load unchanged.
    """
    i = int(rng.integers(0, n))
    s = sessions[i]
    k_new = int(rng.integers(0, m))
    t_new = int(rng.integers(0, p))

    k_old, t_old = assignments[i]
    if (k_new, t_new) == (k_old, t_old):
        return None

    # Latency check (O(1)) - discard if outside the window
    if abs(t_new - s.arr) > delta:
        return None

    # Capacity check (O(1)) - Load[k_new][t_new] is in its current state
    # because we have not mutated anything yet, and the no-op case is
    # already excluded above.
    if load[k_new, t_new] + s.d > capacity:
        return None

    # Apply temporarily, compute cost on modified Load, then restore.
    load[k_old, t_old] -= s.d
    load[k_new, t_new] += s.d
    new_cost = compute_cost(load, capacity, w1, w2)
    delta_cost = new_cost - curr_cost
    load[k_old, t_old] += s.d
    load[k_new, t_new] -= s.d

    return (i, k_new, t_new, k_old, t_old, new_cost, delta_cost)


def run(
    sessions: List[Session],
    workload: Workload,
    sa: SAParams = DEFAULT_SA,
    seed: int = 0,
    record_trace: bool = False,
) -> SAOutput:
    """Run SA on a single instance. Deterministic in `seed`."""
    rng = np.random.default_rng(seed)

    m, p, C = workload.num_servers, workload.num_slots, workload.capacity
    delta, w1, w2 = workload.delta, workload.w1, workload.w2

    # ---- Phase 1 - greedy seed -------------------------------------------
    assignments, load_list = llf_seed(sessions, m, p, C, delta)
    load = np.asarray(load_list, dtype=float)

    # The fallback path in baselines.py can leave a None entry if a session
    # has zero candidate slots inside its latency window. Treat such cases
    # as parked at (0, arr); the cost function will simply count them.
    for i, a in enumerate(assignments):
        if a is None:
            t = max(0, min(p - 1, sessions[i].arr))
            assignments[i] = (0, t)
            load[0, t] += sessions[i].d

    curr_cost   = compute_cost(load, C, w1, w2)
    best_cost   = curr_cost
    best_assign = list(assignments)
    best_load   = load.copy()

    # ---- Phase 2 - main SA loop ------------------------------------------
    n = len(sessions)
    i_star = math.ceil(math.log(sa.T_min / sa.T_init) / math.log(sa.alpha))
    total = i_star * sa.ipt

    trace_curr = np.empty(total, dtype=float) if record_trace else None
    trace_best = np.empty(total, dtype=float) if record_trace else None

    iters = 0
    accepted = 0
    temp = sa.T_init

    while temp > sa.T_min:
        for _ in range(sa.ipt):
            move = _generate_neighbor(
                sessions, n, assignments, load, m, p, delta, C, w1, w2, curr_cost, rng
            )
            if move is None:
                if record_trace and iters < total:
                    trace_curr[iters] = curr_cost
                    trace_best[iters] = best_cost
                iters += 1
                continue

            i, k_new, t_new, k_old, t_old, new_cost, delta_cost = move

            accept = (delta_cost < 0) or (rng.random() < math.exp(-delta_cost / temp))
            if accept:
                # First and only persistent update to load and assignments.
                s = sessions[i]
                load[k_old, t_old] -= s.d
                load[k_new, t_new] += s.d
                assignments[i] = (k_new, t_new)
                curr_cost = new_cost
                accepted += 1

                if curr_cost < best_cost:
                    best_cost   = curr_cost
                    best_assign = list(assignments)
                    best_load   = load.copy()

            if record_trace and iters < total:
                trace_curr[iters] = curr_cost
                trace_best[iters] = best_cost
            iters += 1

        temp *= sa.alpha

    return SAOutput(
        assignments = best_assign,
        load        = best_load,
        best_cost   = best_cost,
        iterations  = iters,
        accepted    = accepted,
        trace_curr  = trace_curr,
        trace_best  = trace_best,
    )


if __name__ == "__main__":
    import time
    from config import DEFAULT_WORKLOAD as W
    from generator import generate
    from metrics import l_max, sigma_sq, feasible

    s = generate(W, seed=1)
    t0 = time.perf_counter()
    out = run(s, W, seed=42, record_trace=True)
    dt = time.perf_counter() - t0
    print(f"SA: L_max={l_max(out.load):.2f}  sigma^2={sigma_sq(out.load):.2f}  "
          f"cost={out.best_cost:.4f}  feasible={feasible(out.load, W.capacity)}  "
          f"iters={out.iterations}  accepted={out.accepted}  time={dt:.2f}s")
