"""
pages/1_Comparison.py - Algorithm comparison page.

Lets the user configure a workload and SA parameters via sidebar sliders,
then runs Round-Robin, LLF, and SA on the resulting session set. Results
are shown as a grouped bar chart, a summary table, and improvement metrics.
"""

import sys
import os
import time
import math

# Resolve imports from the benchmark/ directory regardless of how Streamlit
# was launched.
_BENCHMARK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BENCHMARK not in sys.path:
    sys.path.insert(0, _BENCHMARK)

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import Workload, SAParams, DEFAULT_SA
from generator import generate
from baselines import round_robin, least_loaded_first
from sa import run as run_sa
from metrics import l_max, sigma_sq, cost as compute_cost, feasible

# ---- page config -----------------------------------------------------------
st.set_page_config(
    page_title="Algorithm Comparison",
    layout="wide",
    page_icon="📊",
)

st.title("Algorithm Comparison")
st.caption(
    "Configure the workload and SA parameters in the sidebar, then click "
    "Run comparison to execute all three algorithms and see the results."
)

# ---- algorithm complexity reference ----------------------------------------
with st.expander("Algorithm complexity reference", expanded=False):
    st.markdown(
        """
| Algorithm | Time Complexity | Space Complexity | Feasibility guarantee |
|-----------|----------------|------------------|-----------------------|
| Round-Robin | O(n) | O(m·p) | No |
| LLF | O(n·m·(2δ+1)) | O(m·p) | Partial (fallback path) |
| SA | O(i\* · ipt · (m·p + n)) | O(m·p + n) | Yes (warm-start + Metropolis) |

where i\* = ceil(log(T\_min / T\_init) / log(alpha))

**Note:** SA's dominant cost is the load-matrix cost recompute O(m·p) done once per proposal across i\* · ipt total proposals.
        """
    )

# ---- sidebar controls ------------------------------------------------------
st.sidebar.header("Workload parameters")

seed = st.sidebar.slider("Workload seed", 1, 20, 7)
scale = st.sidebar.slider(
    "Session scale",
    min_value=0.5,
    max_value=3.0,
    value=1.0,
    step=0.5,
    help="Multiply the burst arrival rate by this factor. 1.0 = default 100 sessions/slot.",
)
capacity = st.sidebar.slider(
    "Capacity (C)",
    min_value=8,
    max_value=20,
    value=12,
    help="Maximum load units a single (server, slot) cell can hold.",
)
delta = st.sidebar.slider(
    "Latency window",
    min_value=1,
    max_value=6,
    value=3,
    help="How many slots before/after arrival a session may be placed.",
)

st.sidebar.header("SA parameters")

alpha = st.sidebar.slider(
    "Cooling rate (alpha)",
    min_value=0.85,
    max_value=0.99,
    value=0.95,
    step=0.01,
    help="Geometric cooling factor. Higher = slower cooling, more iterations.",
)
t_init = st.sidebar.slider(
    "Initial temperature",
    min_value=10,
    max_value=500,
    value=100,
    step=10,
    help="Starting temperature for the acceptance probability.",
)

run_btn = st.button("Run comparison", type="primary")

# ---- run algorithms on button click ----------------------------------------
if run_btn:
    workload = Workload(
        capacity=float(capacity),
        delta=delta,
        burst_lambda=100.0 * scale,
    )
    sa_params = SAParams(
        T_init=float(t_init),
        alpha=alpha,
    )

    with st.spinner("Running algorithms..."):
        sessions = generate(workload, seed=seed)
        n = len(sessions)
        m = workload.num_servers
        p = workload.num_slots

        # Round-Robin
        t0 = time.perf_counter()
        _, load_rr = round_robin(sessions, m, p, float(capacity))
        rt_rr = time.perf_counter() - t0

        # LLF
        t0 = time.perf_counter()
        _, load_llf = least_loaded_first(
            sessions, m, p, float(capacity), delta
        )
        rt_llf = time.perf_counter() - t0

        # SA (warm-starts from llf_seed internally)
        t0 = time.perf_counter()
        sa_out = run_sa(sessions, workload, sa=sa_params, seed=42)
        rt_sa = time.perf_counter() - t0

    # Compute metrics for each algorithm
    def _row(name, load, rt, iters=0, acc=0):
        return {
            "Algorithm": name,
            "L_max":      round(l_max(load), 3),
            "Sigma2":     round(sigma_sq(load), 3),
            "Cost":       round(compute_cost(load, float(capacity), workload.w1, workload.w2), 4),
            "Feasible":   feasible(load, float(capacity)),
            "Runtime (s)": round(rt, 4),
            "Iterations": iters,
            "Accepted":   acc,
        }

    rows = [
        _row("Round-Robin", load_rr,    rt_rr),
        _row("LLF",         load_llf,   rt_llf),
        _row("SA",          sa_out.load, rt_sa,
             iters=sa_out.iterations, acc=sa_out.accepted),
    ]

    st.session_state["cmp_rows"]     = rows
    st.session_state["cmp_n"]        = n
    st.session_state["cmp_seed"]     = seed
    st.session_state["cmp_scale"]    = scale
    st.session_state["cmp_capacity"] = capacity
    st.session_state["cmp_m"]        = m
    st.session_state["cmp_p"]        = p
    st.session_state["cmp_delta"]    = delta
    st.session_state["cmp_alpha"]    = alpha
    st.session_state["cmp_t_init"]   = t_init

# ---- display cached results ------------------------------------------------
if "cmp_rows" not in st.session_state:
    st.info("Set parameters in the sidebar and click **Run comparison** to start.")
    st.stop()

rows     = st.session_state["cmp_rows"]
n        = st.session_state["cmp_n"]
seed_val = st.session_state["cmp_seed"]
_m       = st.session_state.get("cmp_m", 10)
_p       = st.session_state.get("cmp_p", 20)
_delta   = st.session_state.get("cmp_delta", delta)
_alpha   = st.session_state.get("cmp_alpha", alpha)
_t_init  = st.session_state.get("cmp_t_init", t_init)

df = pd.DataFrame(rows)

st.markdown(
    f"**{n} sessions** generated (seed {seed_val})"
)

# ---- grouped bar chart: L_max and sigma2 -----------------------------------
COLOR_MAP = {
    "Round-Robin": "#9aa0a6",
    "LLF":         "#1f77b4",
    "SA":          "#d62728",
}

fig_bar = px.bar(
    df.melt(
        id_vars=["Algorithm"],
        value_vars=["L_max", "Sigma2"],
        var_name="Metric",
        value_name="Value",
    ),
    x="Metric",
    y="Value",
    color="Algorithm",
    barmode="group",
    color_discrete_map=COLOR_MAP,
    labels={"Value": "Value", "Metric": "Metric", "Algorithm": "Algorithm"},
    title="L_max and Sigma^2 by Algorithm",
)
fig_bar.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font_size=13,
    legend_title_text="Algorithm",
    bargap=0.25,
    bargroupgap=0.05,
    yaxis=dict(gridcolor="#e8e8e8"),
)
fig_bar.update_traces(marker_line_width=0)

st.plotly_chart(fig_bar, use_container_width=True)

# ---- summary table ---------------------------------------------------------
st.subheader("Summary table")

display_df = df[["Algorithm", "L_max", "Sigma2", "Cost", "Feasible", "Runtime (s)"]].copy()
display_df["Feasible"] = display_df["Feasible"].map({True: "Yes", False: "No"})

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Algorithm":   st.column_config.TextColumn("Algorithm", width=120),
        "L_max":       st.column_config.NumberColumn("L_max", format="%.3f"),
        "Sigma2":      st.column_config.NumberColumn("Sigma2", format="%.3f"),
        "Cost":        st.column_config.NumberColumn("Cost", format="%.4f"),
        "Feasible":    st.column_config.TextColumn("Feasible", width=80),
        "Runtime (s)": st.column_config.NumberColumn("Runtime (s)", format="%.4f"),
    },
)

# ---- SA improvement metrics ------------------------------------------------
st.subheader("SA improvement over LLF")

llf_row = next(r for r in rows if r["Algorithm"] == "LLF")
sa_row  = next(r for r in rows if r["Algorithm"] == "SA")

def _pct_change(old, new):
    if old == 0:
        return 0.0
    return 100.0 * (old - new) / old

lmax_delta  = llf_row["L_max"]  - sa_row["L_max"]
sigma_delta = llf_row["Sigma2"] - sa_row["Sigma2"]
cost_delta  = llf_row["Cost"]   - sa_row["Cost"]

lmax_pct  = _pct_change(llf_row["L_max"],  sa_row["L_max"])
sigma_pct = _pct_change(llf_row["Sigma2"], sa_row["Sigma2"])
cost_pct  = _pct_change(llf_row["Cost"],   sa_row["Cost"])

mc1, mc2, mc3 = st.columns(3)

mc1.metric(
    label="L_max reduction vs LLF",
    value=f"{lmax_delta:+.3f} RU",
    delta=f"{lmax_pct:.1f}%",
    delta_color="inverse",
    help="Positive = SA has lower peak load than LLF.",
)
mc2.metric(
    label="Sigma2 reduction vs LLF",
    value=f"{sigma_delta:+.3f}",
    delta=f"{sigma_pct:.1f}%",
    delta_color="inverse",
    help="Positive = SA has lower variance than LLF.",
)
mc3.metric(
    label="Cost reduction vs LLF",
    value=f"{cost_delta:+.4f}",
    delta=f"{cost_pct:.1f}%",
    delta_color="inverse",
    help="Positive = SA has lower composite cost than LLF.",
)

# ---- iteration stats -------------------------------------------------------
with st.expander("SA iteration details"):
    sa_d = next(r for r in rows if r["Algorithm"] == "SA")
    st.write(
        f"Total proposals: **{sa_d['Iterations']}** | "
        f"Accepted moves: **{sa_d['Accepted']}** | "
        f"Acceptance rate: **{100.0 * sa_d['Accepted'] / max(1, sa_d['Iterations']):.1f}%**"
    )

# ---- complexity vs measured runtime ----------------------------------------
st.subheader("Complexity vs measured runtime")

# Theoretical operation counts
_ipt    = DEFAULT_SA.ipt
_t_min  = 0.001
_i_star = math.ceil(math.log(_t_min / _t_init) / math.log(_alpha))

rr_ops  = n
llf_ops = n * _m * (2 * _delta + 1)
sa_ops  = _i_star * _ipt * (_m * _p)

algo_labels = ["Round-Robin", "LLF", "SA"]
ops_values  = [rr_ops, llf_ops, sa_ops]
rt_values   = [
    next(r["Runtime (s)"] for r in rows if r["Algorithm"] == "Round-Robin"),
    next(r["Runtime (s)"] for r in rows if r["Algorithm"] == "LLF"),
    next(r["Runtime (s)"] for r in rows if r["Algorithm"] == "SA"),
]
bar_colors = ["#9aa0a6", "#1f77b4", "#d62728"]

col_ops, col_rt = st.columns(2)

with col_ops:
    fig_ops = go.Figure(
        go.Bar(
            x=algo_labels,
            y=ops_values,
            marker_color=bar_colors,
            marker_line_width=0,
        )
    )
    fig_ops.update_layout(
        title="Theoretical operation count",
        yaxis_type="log",
        yaxis_title="Operations (log scale)",
        xaxis_title="Algorithm",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_size=13,
        yaxis=dict(gridcolor="#e8e8e8"),
    )
    st.plotly_chart(fig_ops, use_container_width=True)

with col_rt:
    fig_rt = go.Figure(
        go.Bar(
            x=algo_labels,
            y=rt_values,
            marker_color=bar_colors,
            marker_line_width=0,
        )
    )
    fig_rt.update_layout(
        title="Measured wall-clock runtime",
        yaxis_type="log",
        yaxis_title="Runtime in seconds (log scale)",
        xaxis_title="Algorithm",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_size=13,
        yaxis=dict(gridcolor="#e8e8e8"),
    )
    st.plotly_chart(fig_rt, use_container_width=True)

st.caption(
    "Both axes are log scale. SA's high op count is offset by the constant "
    "factor: each SA proposal is a single-cell load update (O(1)), while LLF "
    "scans 2δ+1 cells per session."
)
