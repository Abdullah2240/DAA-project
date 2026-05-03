"""Run-orchestration helpers.

Wraps a single (algorithm, instance, seed) call and returns a Result
record we can stuff into a CSV. The `bench` helper sweeps multiple seeds
and returns a list of Results.
"""
from dataclasses import dataclass, asdict
from typing import Callable, List, Optional
import csv
import os
import time

import numpy as np

from baselines import round_robin, least_loaded_first
from config import DEFAULT_SA, SAParams, Workload
from generator import Session, generate, total_demand
from metrics import cost as cost_fn, l_max, sigma_sq, feasible
from sa import run as run_sa


@dataclass
class Result:
    algo:      str
    seed:      int
    n:         int
    L_max:     float
    sigma2:    float
    cost:      float
    feasible:  bool
    runtime_s: float
    iterations: int = 0     # only SA fills this
    accepted:   int = 0     # only SA fills this


def _materialise_load(w: Workload, sessions, assignments) -> np.ndarray:
    load = np.zeros((w.num_servers, w.num_slots), dtype=float)
    for s, slot in zip(sessions, assignments):
        if slot is None:
            continue
        k, t = slot
        load[k, t] += s.d
    return load


def run_rr(w: Workload, sessions: List[Session], seed: int) -> Result:
    t0 = time.perf_counter()
    a, ld = round_robin(sessions, w.num_servers, w.num_slots, w.capacity)
    dt = time.perf_counter() - t0
    return Result("RR", seed, len(sessions),
                  l_max(ld), sigma_sq(ld),
                  cost_fn(ld, w.capacity, w.w1, w.w2),
                  feasible(ld, w.capacity), dt)


def run_llf(w: Workload, sessions: List[Session], seed: int) -> Result:
    t0 = time.perf_counter()
    a, ld = least_loaded_first(sessions, w.num_servers, w.num_slots,
                                w.capacity, w.delta, sort_by_demand=False)
    dt = time.perf_counter() - t0
    return Result("LLF", seed, len(sessions),
                  l_max(ld), sigma_sq(ld),
                  cost_fn(ld, w.capacity, w.w1, w.w2),
                  feasible(ld, w.capacity), dt)


def run_sa_full(
    w: Workload, sessions: List[Session], seed: int,
    sa: SAParams = DEFAULT_SA, record_trace: bool = False,
):
    t0 = time.perf_counter()
    out = run_sa(sessions, w, sa=sa, seed=seed, record_trace=record_trace)
    dt = time.perf_counter() - t0
    res = Result("SA", seed, len(sessions),
                 l_max(out.load), sigma_sq(out.load),
                 out.best_cost, feasible(out.load, w.capacity), dt,
                 iterations=out.iterations, accepted=out.accepted)
    return res, out


def bench(
    algo_name: str, w: Workload, seeds: List[int],
    sa: Optional[SAParams] = None,
    quiet: bool = False,
) -> List[Result]:
    """Run an algorithm across many seeds. Each seed gets its own workload."""
    rows: List[Result] = []
    for seed in seeds:
        sessions = generate(w, seed=seed)
        if algo_name == "RR":
            r = run_rr(w, sessions, seed)
        elif algo_name == "LLF":
            r = run_llf(w, sessions, seed)
        elif algo_name == "SA":
            r, _ = run_sa_full(w, sessions, seed, sa=sa or DEFAULT_SA)
        else:
            raise ValueError(f"unknown algorithm {algo_name!r}")
        rows.append(r)
        if not quiet:
            print(f"  [{algo_name}] seed={seed} n={r.n:5d} cost={r.cost:.4f} "
                  f"feas={r.feasible} t={r.runtime_s:.2f}s")
    return rows


def write_csv(path: str, rows: List[Result]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    keys = list(asdict(rows[0]).keys())
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow(asdict(r))


if __name__ == "__main__":
    from config import DEFAULT_WORKLOAD as W
    rows = bench("SA", W, seeds=[1, 2, 3])
    print("mean cost:", np.mean([r.cost for r in rows]))
