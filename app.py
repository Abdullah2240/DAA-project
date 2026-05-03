"""
app.py - Home page for the SA-LMS Scheduler dashboard.

Run with:
    streamlit run app.py
from inside the benchmark/ directory.
"""

import sys
import os
import math

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="SA-LMS Scheduler",
    layout="wide",
    page_icon="📊",
)

RESULTS_PATH = os.path.join(_HERE, "results", "exp1_all.csv")

@st.cache_data
def load_results() -> pd.DataFrame:
    return pd.read_csv(RESULTS_PATH)


# ---------------------------------------------------------------------------
# Title and problem statement
# ---------------------------------------------------------------------------
st.title("Simulated Annealing for LMS Load Scheduling")
st.caption("CS-251 Design and Analysis of Algorithms — Semester Project")

st.markdown("""
Scheduling sessions across servers is a combinatorial optimisation problem.
Given n sessions, m servers, p time slots, and a capacity limit C, we want
an assignment f: sessions -> (server, slot) that satisfies three constraints:

- **Capacity:** load on any (server, slot) cell stays at or below C
- **Assignment:** every session gets exactly one slot
- **Latency:** each session is placed within delta slots of its arrival time

The objective is to minimise a weighted cost of peak load and load variance:

> C(f) = w1 * (L_max / C) + w2 * (sigma^2 / C^2)

This problem is NP-hard by reduction from Bin Packing. Exact methods are
intractable at scale, so we apply Simulated Annealing as a probabilistic
metaheuristic that can find near-optimal feasible schedules efficiently.
""")

# ---------------------------------------------------------------------------
# Algorithm complexity reference
# ---------------------------------------------------------------------------
st.subheader("Algorithm complexity")

col_rr, col_llf, col_sa = st.columns(3)

with col_rr:
    st.markdown("**Round-Robin**")
    st.markdown("""
- Time: `O(n)`
- Space: `O(m * p)`
- One pass, no feasibility check
- Baseline lower bound on effort
    """)

with col_llf:
    st.markdown("**Least-Loaded-First**")
    st.markdown("""
- Time: `O(n * m * (2δ + 1))`
- Space: `O(m * p)`
- Greedy scan of latency window
- Partial feasibility guarantee
    """)

with col_sa:
    st.markdown("**Simulated Annealing**")
    st.markdown("""
- Time: `O(i* * ipt * (m * p + n))`
- Space: `O(m * p + n)`
- i* = ceil(log(T_min / T_init) / log(alpha))
- Full feasibility via warm-start + Metropolis
    """)

st.markdown("""
SA's dominant cost per proposal is the load-matrix cost recompute `O(m * p)`,
done `i* * ipt` times total. With default parameters
(T_init=100, T_min=0.001, alpha=0.95, ipt=100):
""")

i_star_default = math.ceil(math.log(0.001 / 100.0) / math.log(0.95))
total_default  = i_star_default * 100
st.code(
    f"i* = ceil(log(0.001/100) / log(0.95)) = {i_star_default} temperature levels\n"
    f"Total proposals = {i_star_default} x 100 = {total_default:,}",
    language="text",
)

# ---------------------------------------------------------------------------
# Metropolis acceptance criterion
# ---------------------------------------------------------------------------
st.subheader("Metropolis acceptance criterion")

st.markdown("""
SA accepts a worse neighbour with probability:

> P(accept) = exp(-delta_C / T)

where delta_C > 0 is the cost increase and T is the current temperature.
At high T this probability approaches 1 (exploration phase — the algorithm
accepts almost any move). As T cools toward T_min the probability drops
toward 0 (exploitation phase — only improvements are accepted).

This controlled randomness lets SA escape local optima that trap greedy
methods like LLF. The geometric cooling schedule T(i) = T_init * alpha^i
guarantees the temperature reaches T_min in exactly i* steps.
""")

# ---------------------------------------------------------------------------
# Live results summary
# ---------------------------------------------------------------------------
st.subheader("Benchmark results — Experiment 1 (10 seeds, nominal workload)")

try:
    df = load_results()
    sa_rows  = df[df["algo"] == "SA"]
    llf_rows = df[df["algo"] == "LLF"]
    rr_rows  = df[df["algo"] == "RR"]

    sa_lmax   = sa_rows["L_max"].mean()
    llf_lmax  = llf_rows["L_max"].mean()
    rr_lmax   = rr_rows["L_max"].mean()
    sa_feas   = sa_rows["feasible"].mean() * 100
    gap_llf   = (llf_lmax - sa_lmax) / llf_lmax * 100
    sa_rt     = sa_rows["runtime_s"].mean()
    llf_rt    = llf_rows["runtime_s"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SA mean L_max", f"{sa_lmax:.3f} RU")
    c2.metric("SA vs LLF improvement", f"{gap_llf:.1f}%",
              delta=f"-{llf_lmax - sa_lmax:.3f} RU", delta_color="inverse")
    c3.metric("SA feasibility rate", f"{sa_feas:.0f}%")
    c4.metric("SA mean runtime", f"{sa_rt:.3f} s",
              delta=f"+{sa_rt - llf_rt:.3f}s vs LLF", delta_color="off")

except FileNotFoundError:
    st.warning("results/exp1_all.csv not found. Run experiments/exp1_headline.py first.")

# ---------------------------------------------------------------------------
# Navigation guide
# ---------------------------------------------------------------------------
st.subheader("Pages")

st.markdown("""
1. **Comparison**: Run all three algorithms live. Configure workload and SA
   parameters with sliders. Includes a theoretical ops count vs measured
   runtime breakdown for each algorithm.

2. **Convergence**: Animate the SA cost trace iteration by iteration. Shows
   the cooling schedule T(i) = T_init * alpha^i and Metropolis acceptance
   probability P = exp(-delta_C / T) as live charts from the sidebar sliders.

3. **Sensitivity and Pareto**: Interactive heatmap of the hyperparameter grid
   with iteration count i* per cell, and the L_max vs sigma^2 Pareto front
   with an explanation of what Pareto-optimality means algorithmically.
""")
