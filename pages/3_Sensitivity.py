import math
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Sensitivity & Pareto", layout="wide")
st.title("Parameter Sensitivity and Pareto Front")
st.caption(
    "Exp 4 sweeps the SA hyperparameter grid (alpha x T_init). "
    "Exp 5 sweeps the cost weights (w1, w2) to trace the L_max vs variance trade-off."
)

# ---------------------------------------------------------------------------
# Theoretical complexity expander
# ---------------------------------------------------------------------------
with st.expander("Why these parameters matter: theoretical analysis", expanded=False):
    st.markdown(
        """
The cooling schedule produces **i\\* = ceil(log(T\\_min / T\\_init) / log(alpha))** temperature levels.

**Total proposals = i\\* x ipt.** Each proposal costs O(m x p) for the cost recompute,
where m is the number of modules and p is the number of processors.

So **total SA work = O(i\\* x ipt x m x p).** The grid below shows how i\\* and total
proposals vary across the hyperparameter space.
        """
    )

    # Build the complexity table
    T_MIN = 0.001
    IPT = 100
    rows = []
    for alpha in [0.90, 0.95, 0.99]:
        for t_init in [50, 100, 500]:
            i_star = math.ceil(math.log(T_MIN / t_init) / math.log(alpha))
            total = i_star * IPT
            total_M = round(total / 1e6, 3)
            rows.append({
                "alpha": alpha,
                "T_init": t_init,
                "i*": int(i_star),
                "Total proposals": total,
                "Total proposals (M)": total_M,
            })

    complexity_df = (
        pd.DataFrame(rows)
        .sort_values(["alpha", "T_init"])
        .reset_index(drop=True)
    )
    st.dataframe(complexity_df, use_container_width=True, hide_index=True)

    st.caption(
        "Higher alpha and higher T_init both increase i*, which increases total work "
        "but gives the algorithm more chances to escape local optima."
    )

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# ---------------------------------------------------------------------------
# Load data (fast CSV/NPZ read, no button needed)
# ---------------------------------------------------------------------------
@st.cache_data
def load_sensitivity():
    path = os.path.join(RESULTS_DIR, "exp4_sensitivity.csv")
    return pd.read_csv(path)


@st.cache_data
def load_pareto():
    path = os.path.join(RESULTS_DIR, "exp5_pareto.csv")
    return pd.read_csv(path)


try:
    df_sens = load_sensitivity()
except FileNotFoundError:
    st.error("exp4_sensitivity.csv not found. Run experiments/exp4_sensitivity.py first.")
    st.stop()

try:
    df_pareto = load_pareto()
except FileNotFoundError:
    st.error("exp5_pareto.csv not found. Run experiments/exp5_pareto.py first.")
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_sens, tab_pareto = st.tabs(["Parameter Sensitivity", "Pareto Front"])


# ===========================================================================
# TAB 1: Sensitivity heatmap
# ===========================================================================
with tab_sens:
    st.subheader("Hyperparameter grid: alpha x T_init")
    st.markdown(
        "Each cell shows the mean value (over all T_min values and workload seeds) "
        "for the chosen metric. Lower cost and L_max are better."
    )

    metric_choice = st.radio(
        "Metric to display",
        options=["Cost", "L_max", "Runtime (s)"],
        horizontal=True,
    )

    metric_col_map = {
        "Cost": "cost",
        "L_max": "L_max",
        "Runtime (s)": "runtime_s",
    }
    metric_col = metric_col_map[metric_choice]

    # Group by alpha and T_init, compute mean of all numeric columns
    grouped = (
        df_sens
        .groupby(["alpha", "T_init"])[["cost", "L_max", "sigma2", "runtime_s"]]
        .mean()
        .reset_index()
    )

    # Pivot for heatmap
    pivot = grouped.pivot(index="alpha", columns="T_init", values=metric_col)

    # Round annotation values for readability
    pivot_rounded = pivot.round(4)

    # Find the minimum cell position
    min_val = float(pivot.values.min())
    min_pos = np.unravel_index(np.argmin(pivot.values), pivot.shape)
    min_alpha  = pivot.index[min_pos[0]]
    min_t_init = pivot.columns[min_pos[1]]

    fig_heat = px.imshow(
        pivot_rounded,
        text_auto=True,
        color_continuous_scale="viridis_r",
        labels={"x": "T_init", "y": "alpha", "color": metric_choice},
        title=f"Mean {metric_choice} by (alpha, T_init)",
        aspect="auto",
    )
    fig_heat.update_layout(height=380, margin=dict(l=60, r=20, t=60, b=60))

    # Star annotation for best cell
    fig_heat.add_annotation(
        x=min_t_init,
        y=min_alpha,
        text="*",
        font=dict(size=24, color="white"),
        showarrow=False,
    )

    st.plotly_chart(fig_heat, use_container_width=True)
    st.caption(
        f"Star (*) marks the best cell: alpha={min_alpha}, T_init={min_t_init}, "
        f"mean {metric_choice}={min_val:.4f}"
    )

    # Full grouped stats table
    st.markdown("#### Grouped stats per (alpha, T_init) cell")
    display_df = grouped.copy()
    display_df.columns = ["alpha", "T_init", "Mean cost", "Mean L_max", "Mean sigma2", "Mean runtime (s)"]
    display_df = display_df.sort_values(["alpha", "T_init"]).reset_index(drop=True)
    for col in ["Mean cost", "Mean L_max", "Mean sigma2", "Mean runtime (s)"]:
        display_df[col] = display_df[col].round(4)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # Iteration count per cell
    # -----------------------------------------------------------------------
    st.markdown("#### Iteration count per cell")

    _T_MIN = 0.001
    _IPT   = 100

    icount_df = grouped.copy()
    icount_df["i*"] = icount_df.apply(
        lambda r: math.ceil(math.log(_T_MIN / r["T_init"]) / math.log(r["alpha"])),
        axis=1,
    ).astype(int)
    icount_df["Total proposals"] = icount_df["i*"] * _IPT

    icount_display = icount_df[["alpha", "T_init", "i*", "Total proposals", "cost"]].copy()
    icount_display = icount_display.rename(columns={"cost": "Mean cost"})
    icount_display["Mean cost"] = icount_display["Mean cost"].round(4)
    icount_display = icount_display.sort_values(["alpha", "T_init"]).reset_index(drop=True)
    st.dataframe(icount_display, use_container_width=True, hide_index=True)

    # Scatter: total proposals vs mean cost, coloured by alpha
    fig_tradeoff = go.Figure()

    alpha_palette = {
        a: c for a, c in zip(
            sorted(icount_df["alpha"].unique()),
            ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"],
        )
    }

    for alpha_val, grp in icount_df.groupby("alpha"):
        color = alpha_palette.get(alpha_val, "#333333")
        x_vals = grp["Total proposals"].tolist()
        y_vals = grp["cost"].tolist()

        fig_tradeoff.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="markers",
            marker=dict(color=color, size=10, line=dict(width=1, color="white")),
            name=f"alpha={alpha_val}",
            hovertemplate=(
                f"alpha={alpha_val}<br>"
                "Total proposals=%{x}<br>"
                "Mean cost=%{y:.4f}<extra></extra>"
            ),
        ))

        # Trendline via polyfit if at least 2 points
        if len(x_vals) >= 2:
            x_arr = np.array(x_vals, dtype=float)
            y_arr = np.array(y_vals, dtype=float)
            coeffs = np.polyfit(x_arr, y_arr, 1)
            x_line = np.linspace(x_arr.min(), x_arr.max(), 60)
            y_line = np.polyval(coeffs, x_line)
            fig_tradeoff.add_trace(go.Scatter(
                x=x_line.tolist(),
                y=y_line.tolist(),
                mode="lines",
                line=dict(color=color, width=1.5, dash="dash"),
                showlegend=False,
                hoverinfo="skip",
            ))

    fig_tradeoff.update_layout(
        title="Cost vs total proposals: quality-compute trade-off",
        xaxis_title="Total proposals (i* x ipt)",
        yaxis_title="Mean cost",
        template="plotly_white",
        height=420,
        margin=dict(l=60, r=20, t=60, b=60),
        legend=dict(orientation="v", x=1.01, y=1.0),
    )
    st.plotly_chart(fig_tradeoff, use_container_width=True)


# ===========================================================================
# TAB 2: Pareto front
# ===========================================================================
with tab_pareto:
    st.subheader("L_max vs variance trade-off (Pareto front)")
    st.markdown(
        "Each point is the mean over workload seeds for a fixed w1. "
        "Moving left reduces peak load; moving down reduces variance. "
        "Neither objective can improve without the other getting worse."
    )

    # Aggregate by w1
    pareto_agg = (
        df_pareto
        .groupby("w1")[["L_max", "sigma2"]]
        .mean()
        .reset_index()
        .sort_values("w1")
        .reset_index(drop=True)
    )

    w1_values = sorted(pareto_agg["w1"].tolist())

    selected_w1 = st.select_slider(
        "Highlight w1 value",
        options=[round(w, 2) for w in w1_values],
        value=0.70,
    )

    # Metric card for selected w1
    sel_row = pareto_agg[np.isclose(pareto_agg["w1"], selected_w1, atol=1e-6)]
    if not sel_row.empty:
        sel_lmax   = float(sel_row["L_max"].iloc[0])
        sel_sigma2 = float(sel_row["sigma2"].iloc[0])
        m1, m2, m3 = st.columns(3)
        m1.metric("Selected w1", f"{selected_w1:.2f}")
        m2.metric("Mean L_max", f"{sel_lmax:.3f}")
        m3.metric("Mean sigma2", f"{sel_sigma2:.3f}")

    # Build the Pareto scatter
    colors = [
        "#d62728" if np.isclose(w, selected_w1, atol=1e-6) else "#1f77b4"
        for w in pareto_agg["w1"]
    ]
    sizes = [
        14 if np.isclose(w, selected_w1, atol=1e-6) else 9
        for w in pareto_agg["w1"]
    ]
    label_texts = [f"w1={w:.2f}" for w in pareto_agg["w1"]]

    fig_pareto = go.Figure()

    # Line connecting all points (draw first so markers sit on top)
    fig_pareto.add_trace(go.Scatter(
        x=pareto_agg["L_max"],
        y=pareto_agg["sigma2"],
        mode="lines",
        line=dict(color="#aec7e8", width=1.5, dash="dot"),
        showlegend=False,
        hoverinfo="skip",
    ))

    # One trace per point so each can have its own color and size
    for i, row in pareto_agg.iterrows():
        is_selected = np.isclose(row["w1"], selected_w1, atol=1e-6)
        is_default  = np.isclose(row["w1"], 0.70, atol=1e-6)
        color = "#d62728" if is_selected else ("#2ca02c" if is_default else "#1f77b4")
        size  = 14 if is_selected else (11 if is_default else 9)
        name  = (
            f"w1={row['w1']:.2f} (selected)"  if is_selected and not is_default else
            f"w1={row['w1']:.2f} (default)"   if is_default  and not is_selected else
            f"w1={row['w1']:.2f}"
        )
        fig_pareto.add_trace(go.Scatter(
            x=[row["L_max"]],
            y=[row["sigma2"]],
            mode="markers+text",
            marker=dict(color=color, size=size, line=dict(width=1, color="white")),
            text=[f"w1={row['w1']:.2f}"],
            textposition="top center",
            textfont=dict(size=10),
            name=name,
            hovertemplate=(
                f"w1={row['w1']:.2f}<br>"
                "L_max=%{x:.3f}<br>"
                "sigma2=%{y:.3f}<extra></extra>"
            ),
        ))

    fig_pareto.update_layout(
        title="Pareto front: L_max vs sigma2",
        xaxis_title="Mean L_max (peak load)",
        yaxis_title="Mean sigma2 (load variance)",
        template="plotly_white",
        height=460,
        margin=dict(l=60, r=20, t=60, b=60),
        showlegend=True,
        legend=dict(orientation="v", x=1.01, y=1.0),
    )

    st.plotly_chart(fig_pareto, use_container_width=True)

    st.markdown("#### What the Pareto front means algorithmically")
    st.markdown(
        "Each point on the front is a different weighting of the two cost terms: "
        "w1 on L\\_max and w2 = 1 - w1 on sigma^2. "
        "SA optimises whichever weighted sum you give it. "
        "No single point dominates all others on both objectives simultaneously "
        "-- that is the definition of a Pareto-optimal set. "
        "Moving along the curve trades peak load reduction for variance reduction."
    )

    st.markdown("#### Pareto data table")
    pt_display = pareto_agg.copy()
    pt_display.columns = ["w1", "Mean L_max", "Mean sigma2"]
    for col in ["Mean L_max", "Mean sigma2"]:
        pt_display[col] = pt_display[col].round(4)
    st.dataframe(pt_display, use_container_width=True, hide_index=True)
