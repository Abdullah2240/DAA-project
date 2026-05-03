"""Smoke tests - keep them fast so we can run them on every change."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from baselines import least_loaded_first, llf_seed, round_robin
from config import DEFAULT_SA, DEFAULT_WORKLOAD, Workload
from generator import generate, total_demand
from metrics import cost, feasible, l_max, sigma_sq
from sa import run as run_sa


def test_generator_deterministic_in_seed():
    s1 = generate(DEFAULT_WORKLOAD, seed=42)
    s2 = generate(DEFAULT_WORKLOAD, seed=42)
    assert len(s1) == len(s2)
    for a, b in zip(s1, s2):
        assert (a.sid, a.arr, a.d, a.type) == (b.sid, b.arr, b.d, b.type)


def test_generator_different_seeds_diverge():
    s1 = generate(DEFAULT_WORKLOAD, seed=1)
    s2 = generate(DEFAULT_WORKLOAD, seed=2)
    # Strong claim: not bit-identical. Very unlikely to fire spuriously.
    assert len(s1) != len(s2) or any(a.d != b.d for a, b in zip(s1, s2))


def test_round_robin_assigns_every_session():
    s = generate(DEFAULT_WORKLOAD, seed=1)
    a, _ = round_robin(s, DEFAULT_WORKLOAD.num_servers,
                       DEFAULT_WORKLOAD.num_slots, DEFAULT_WORKLOAD.capacity)
    assert len(a) == len(s)
    assert all(slot is not None for slot in a)


def test_round_robin_load_sum_equals_total_demand():
    s = generate(DEFAULT_WORKLOAD, seed=1)
    _, ld = round_robin(s, DEFAULT_WORKLOAD.num_servers,
                        DEFAULT_WORKLOAD.num_slots, DEFAULT_WORKLOAD.capacity)
    assert ld.sum() == pytest.approx(total_demand(s))


def test_llf_respects_latency_window():
    w = DEFAULT_WORKLOAD
    s = generate(w, seed=1)
    a, _ = least_loaded_first(s, w.num_servers, w.num_slots, w.capacity, w.delta)
    for sess, slot in zip(s, a):
        if slot is None:
            continue
        _, t = slot
        assert abs(t - sess.arr) <= w.delta + 1   # +1 tolerance for fallback path


def test_llf_seed_assigns_every_session():
    s = generate(DEFAULT_WORKLOAD, seed=1)
    a, _ = llf_seed(s, DEFAULT_WORKLOAD.num_servers, DEFAULT_WORKLOAD.num_slots,
                    DEFAULT_WORKLOAD.capacity, DEFAULT_WORKLOAD.delta)
    assert len(a) == len(s)


def test_sa_output_load_matches_assignment():
    s = generate(DEFAULT_WORKLOAD, seed=1)
    out = run_sa(s, DEFAULT_WORKLOAD, sa=DEFAULT_SA, seed=42)
    rebuilt = np.zeros((DEFAULT_WORKLOAD.num_servers, DEFAULT_WORKLOAD.num_slots))
    for sess, slot in zip(s, out.assignments):
        if slot is None:
            continue
        k, t = slot
        rebuilt[k, t] += sess.d
    assert np.allclose(rebuilt, out.load)


def test_sa_runs_expected_iteration_count():
    s = generate(DEFAULT_WORKLOAD, seed=1)
    out = run_sa(s, DEFAULT_WORKLOAD, sa=DEFAULT_SA, seed=42)
    # i* * ipt for default config
    import math
    i_star = math.ceil(math.log(DEFAULT_SA.T_min / DEFAULT_SA.T_init)
                       / math.log(DEFAULT_SA.alpha))
    assert out.iterations == i_star * DEFAULT_SA.ipt


def test_metrics_zero_on_empty_load():
    z = np.zeros((10, 20))
    assert l_max(z)   == 0.0
    assert sigma_sq(z) == 0.0
    assert cost(z, capacity=12.0, w1=0.7, w2=0.3) == 0.0
    assert feasible(z, capacity=12.0)


def test_metrics_normalisation_dimensionless():
    """Doubling all loads and capacity together must leave normalised cost unchanged."""
    rng = np.random.default_rng(0)
    L = rng.random((10, 20)) * 10.0
    c1 = cost(L,     capacity=12.0, w1=0.7, w2=0.3)
    c2 = cost(L * 2, capacity=24.0, w1=0.7, w2=0.3)
    assert c1 == pytest.approx(c2, rel=1e-9)
