"""Synthetic workload generator.

Implements the non-homogeneous Poisson arrival process from Saniya 2.1: a
high burst rate during the opening exam window, a low baseline the rest of
the time. Per-session demand is drawn class-conditionally, also Poisson.

We expose:
  - Session: a small dataclass for one session
  - generate(workload, seed): returns list[Session]
  - total_demand(sessions): convenience for capacity sanity checks

The generator is deterministic in `seed` (we use numpy.random.default_rng).
"""
from dataclasses import dataclass
from typing import List

import numpy as np

from config import CLASS_LAMBDA, CLASS_MIX, Workload


@dataclass(frozen=True)
class Session:
    sid:  int
    arr:  int      # arrival slot index in [0, p)
    d:    float    # demand in RU (>= 0)
    type: str      # one of CLASS_LAMBDA keys


def _arrival_rate(t: int, w: Workload) -> float:
    """lambda(t) for the non-homogeneous Poisson process."""
    return w.burst_lambda if t < w.burst_slots else w.baseline_lambda


def _draw_class(rng: np.random.Generator) -> str:
    classes = list(CLASS_MIX.keys())
    probs   = np.array([CLASS_MIX[c] for c in classes])
    # numpy needs the probability vector to sum to 1 exactly
    probs = probs / probs.sum()
    return classes[rng.choice(len(classes), p=probs)]


def generate(workload: Workload, seed: int) -> List[Session]:
    """Generate one synthetic instance.

    Returns the sessions in arrival order with sequential sids. The same
    `seed` always returns the same instance, regardless of process or
    machine.
    """
    rng = np.random.default_rng(seed)
    sessions: List[Session] = []
    sid = 0

    for t in range(workload.num_slots):
        n_arr = rng.poisson(_arrival_rate(t, workload))
        for _ in range(int(n_arr)):
            cls = _draw_class(rng)
            # Per-session demand is itself Poisson(lambda_type). We bump
            # zero-draws to 1 so every session does *some* work - a session
            # with d=0 is logically a no-op and skews the metrics for no
            # good reason.
            d = max(1, int(rng.poisson(CLASS_LAMBDA[cls])))
            sessions.append(Session(sid=sid, arr=t, d=float(d), type=cls))
            sid += 1

    return sessions


def total_demand(sessions: List[Session]) -> float:
    return sum(s.d for s in sessions)


if __name__ == "__main__":
    # Quick sanity print when run directly.
    w = Workload()
    s = generate(w, seed=1)
    print(f"n = {len(s)} sessions, total demand = {total_demand(s):.1f} RU")
    by_type = {}
    for x in s:
        by_type[x.type] = by_type.get(x.type, 0) + 1
    print("by type:", by_type)
