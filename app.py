"""
app.py - Home page for the SA-LMS Scheduler dashboard.

Run with:
    streamlit run app.py
from inside the benchmark/ directory.
"""

import sys
import os

# Make sure imports from benchmark/ itself resolve correctly when Streamlit
# launches the process from a different working directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pandas as pd
import streamlit as st

# ---- page config must be the first Streamlit call -------------------------
st.set_page_config(
    page_title="SA-LMS Scheduler",
    layout="wide",
    page_icon="📊",
)

# ---- helpers ---------------------------------------------------------------
RESULTS_PATH = os.path.join(_HERE, "results", "exp1_all.csv")


@st.cache_data
def load_results() -> pd.DataFrame:
    return pd.read_csv(RESULTS_PATH)


# ---- title and project description ----------------------------------------
st.title("Simulated Annealing for LMS Load Scheduling")

st.markdown(
    """
University Learning Management Systems handle thousands of concurrent sessions
during peak exam windows. Assigning each session to a server and a time slot
is a combinatorial scheduling problem: we want to keep the peak load per slot
below a capacity limit (feasibility) while also spreading load evenly across
servers and slots (quality). Both objectives matter. An overloaded cell causes
request timeouts, while a badly imbalanced schedule wastes server capacity.

This project applies **Simulated Annealing (SA)** to that scheduling problem.
SA starts from a greedy Least-Loaded-First seed and then explores the
neighbourhood of the current assignment by moving one session at a time to a
new (server, slot) pair. Moves that reduce cost are always accepted; moves that
worsen cost are accepted with a probability that decreases as the temperature
parameter cools. This lets the search escape local optima that trap purely
greedy methods, and in practice it produces schedules with lower peak load and
lower variance than Round-Robin or LLF alone, often achieving full feasibility
where the baselines cannot.
"""
)

# ---- summary metrics from the pre-run experiment ---------------------------
st.subheader("Results at a glance (Experiment 1, seeds 1-10)")

try:
    df = load_results()

    sa_rows  = df[df["algo"] == "SA"]
    llf_rows = df[df["algo"] == "LLF"]

    sa_lmax_mean  = sa_rows["L_max"].mean()
    llf_lmax_mean = llf_rows["L_max"].mean()
    lmax_improvement = 100.0 * (llf_lmax_mean - sa_lmax_mean) / llf_lmax_mean
    sa_feasibility   = 100.0 * sa_rows["feasible"].mean()

    col1, col2, col3 = st.columns(3)
    col1.metric(
        label="SA mean peak load (L_max)",
        value=f"{sa_lmax_mean:.2f} RU",
        help="Average peak (server, slot) load across the 10 seeds.",
    )
    col2.metric(
        label="SA vs LLF: L_max reduction",
        value=f"{lmax_improvement:.1f}%",
        delta=f"-{llf_lmax_mean - sa_lmax_mean:.2f} RU",
        delta_color="inverse",
        help="How much lower SA's mean L_max is compared to Least-Loaded-First.",
    )
    col3.metric(
        label="SA feasibility rate",
        value=f"{sa_feasibility:.0f}%",
        help="Fraction of seeds where SA produced a fully feasible schedule.",
    )

except FileNotFoundError:
    st.warning(
        "results/exp1_all.csv not found. Run the benchmark harness first "
        "(python harness.py) to generate results."
    )

# ---- how to use ------------------------------------------------------------
st.subheader("How to use this dashboard")

st.markdown(
    """
Use the sidebar on the left to navigate between the three pages:

1. **Comparison**: Run all three algorithms (Round-Robin, LLF, SA) on a
   workload you configure with the sidebar sliders. Adjust session volume,
   server capacity, latency window, and SA cooling parameters, then click
   "Run comparison" to see side-by-side metrics and a bar chart.

2. **Convergence**: Watch how SA's cost evolves iteration-by-iteration for
   a chosen seed. This page plots the current-cost and best-cost traces to
   show how the temperature schedule drives exploration early and
   exploitation later.

3. **Sensitivity and Pareto**: Inspect the hyperparameter grid heatmap and
   the L_max vs variance trade-off front from the pre-run experiments.
"""
)
