"""Baseline schedulers: Round-Robin and Least-Loaded-First.

Both baselines are also used as building blocks elsewhere - LLF in
particular doubles as the greedy initial seed for SA (Anosh 3.2). The
pseudocode here matches the report's section 4.2 boxes line-for-line.

Each scheduler returns:
    assignments: list whose i-th entry is (k, t) for session i, or None if
                 the session could not be placed feasibly.
    load:        m x p numpy array of resulting load.
"""
from typing import List, Optional, Tuple

import numpy as np

from generator import Session


# Round-Robin ----------------------------------------------------------------
def round_robin(sessions: List[Session], m: int, p: int, capacity: float):
    """Rotate servers, place at the arrival slot. Capacity-blind by design.

    Time:  O(n)
    Space: O(n + m*p)
    """
    load = np.zeros((m, p), dtype=float)
    assignments: List[Optional[Tuple[int, int]]] = []
    for i, s in enumerate(sessions):
        k = i % m
        t = s.arr
        load[k, t] += s.d
        assignments.append((k, t))
    return assignments, load


# Least-Loaded-First ---------------------------------------------------------
def least_loaded_first(
    sessions: List[Session],
    m: int,
    p: int,
    capacity: float,
    delta: int,
    sort_by_demand: bool = False,
):
    """Greedy LLF with explicit feasibility checks.

    For each session we scan candidate (k, t) pairs in the latency window
    [arr - delta, arr + delta] and pick the one with minimum current load
    that still fits. If `sort_by_demand` is True, we process sessions
    heaviest-first - this is the variant Anosh uses as the SA warm start.

    Time:  O(n * m * (2*delta + 1))
    Space: O(n + m*p)
    """
    load = np.zeros((m, p), dtype=float)
    assignments: List[Optional[Tuple[int, int]]] = [None] * len(sessions)

    order = list(range(len(sessions)))
    if sort_by_demand:
        order.sort(key=lambda i: -sessions[i].d)

    for i in order:
        s = sessions[i]
        t_lo = max(0, s.arr - delta)
        t_hi = min(p - 1, s.arr + delta)

        best = None
        best_load = float("inf")
        for k in range(m):
            for t in range(t_lo, t_hi + 1):
                if load[k, t] + s.d > capacity:
                    continue
                if load[k, t] < best_load:
                    best_load = load[k, t]
                    best = (k, t)

        if best is None:
            # No feasible (k, t) inside the latency window. We still need to
            # park the session somewhere for downstream metrics, so we fall
            # back to the lowest-load slot inside the latency window
            # (capacity-violating). This matches Anosh 3.9 fallback policy.
            for k in range(m):
                for t in range(t_lo, t_hi + 1):
                    if load[k, t] < best_load:
                        best_load = load[k, t]
                        best = (k, t)

        if best is not None:
            k, t = best
            load[k, t] += s.d
            assignments[i] = (k, t)
        # else (extremely degenerate): leave assignment as None

    return assignments, load


def llf_seed(sessions: List[Session], m: int, p: int, capacity: float, delta: int):
    """Convenience wrapper used by SA's GreedySeed (Anosh 3.2).

    Returns (assignments, load) with sessions placed heaviest-first.
    """
    return least_loaded_first(sessions, m, p, capacity, delta, sort_by_demand=True)


if __name__ == "__main__":
    from config import DEFAULT_WORKLOAD as W
    from generator import generate
    from metrics import l_max, sigma_sq, feasible

    s = generate(W, seed=1)
    print(f"Generated {len(s)} sessions")

    a_rr, load_rr = round_robin(s, W.num_servers, W.num_slots, W.capacity)
    print(f"  RR  : L_max={l_max(load_rr):.2f}  sigma^2={sigma_sq(load_rr):.2f}  feasible={feasible(load_rr, W.capacity)}")

    a_llf, load_llf = least_loaded_first(s, W.num_servers, W.num_slots, W.capacity, W.delta)
    print(f"  LLF : L_max={l_max(load_llf):.2f}  sigma^2={sigma_sq(load_llf):.2f}  feasible={feasible(load_llf, W.capacity)}")

    a_seed, load_seed = llf_seed(s, W.num_servers, W.num_slots, W.capacity, W.delta)
    print(f"  Seed: L_max={l_max(load_seed):.2f}  sigma^2={sigma_sq(load_seed):.2f}  feasible={feasible(load_seed, W.capacity)}")
