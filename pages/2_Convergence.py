import math
import os
import sys
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DEFAULT_WORKLOAD, SAParams
from generator import generate
from sa import run as run_sa

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="SA Convergence", layout="wide")
st.title("Simulated Annealing - Convergence")
st.caption(
    "Watch how the cost function evolves as the algorithm cools. "
    "The current-cost line shows Metropolis acceptance spikes; "
    "the best-cost line is monotonically non-increasing."
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Controls")

use_precomputed = st.sidebar.checkbox("Use pre-computed trace (faster)", value=False)

st.sidebar.markdown("---")
st.sidebar.subheader("SA parameters")

w_seed  = st.sidebar.slider("Workload seed", 1, 20, 5)
alpha   = st.sidebar.slider("Alpha", 0.85, 0.99, 0.95, step=0.01)
t_init  = st.sidebar.slider("T_init", 50, 1000, 500, step=50)
ipt     = st.sidebar.slider("Proposals per temp", 50, 500, 300, step=50)
speed   = st.sidebar.select_slider(
    "Animation speed", options=["slow", "medium", "fast"], value="medium"
)

SLEEP_MAP = {"slow": 0.05, "medium": 0.02, "fast": 0.005}
frame_sleep = SLEEP_MAP[speed]

# ---------------------------------------------------------------------------
# Sidebar: schedule analysis (computed live from slider values)
# ---------------------------------------------------------------------------
_i_star = math.ceil(math.log(0.001 / t_init) / math.log(alpha))
_total_proposals = _i_star * ipt

with st.sidebar.expander("Schedule analysis", expanded=True):
    st.metric("Temperature levels (i*)", _i_star)
    st.metric("Total proposals", f"{_total_proposals:,}")
    st.metric("Acceptance prob at T_init (dC=0.1)", f"{math.exp(-0.1 / t_init):.3f}")
    st.metric("Acceptance prob at T_min (dC=0.1)", f"{math.exp(-0.1 / 0.001):.2e}")
    st.caption(
        "P(accept worse move) = exp(-dC / T). "
        "At high T this is near 1; at T_min it is effectively 0."
    )

st.sidebar.markdown("---")

# ---------------------------------------------------------------------------
# Helper: build the base figure layout
# ---------------------------------------------------------------------------
def _base_figure(title="SA convergence"):
    fig = go.Figure()
    fig.update_layout(
        title=title,
        xaxis_title="Iteration",
        yaxis_title="Cost",
        template="plotly_white",
        height=420,
        margin=dict(l=50, r=20, t=50, b=50),
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


# ---------------------------------------------------------------------------
# Helper: final annotated chart
# ---------------------------------------------------------------------------
def _final_chart(trace_curr, trace_best, iters):
    n = len(trace_curr)
    x = np.arange(n)

    phase1_end = n // 3
    phase2_start = phase1_end

    # Find biggest single-step drop in best-cost trace
    drops = np.diff(trace_best)
    drop_idx = int(np.argmin(drops)) if len(drops) > 0 else 0

    fig = _base_figure("Full convergence trace with phase annotations")

    # Phase shading
    fig.add_vrect(
        x0=0, x1=phase1_end,
        fillcolor="orange", opacity=0.08,
        line_width=0,
        annotation_text="High-T exploration",
        annotation_position="top left",
        annotation_font_size=11,
    )
    fig.add_vrect(
        x0=phase2_start, x1=n - 1,
        fillcolor="green", opacity=0.06,
        line_width=0,
        annotation_text="Low-T refinement",
        annotation_position="top right",
        annotation_font_size=11,
    )

    # Biggest drop marker
    fig.add_vline(
        x=drop_idx,
        line_dash="dash",
        line_color="#e377c2",
        line_width=1.5,
        annotation_text=f"Biggest drop (iter {drop_idx})",
        annotation_position="top right",
        annotation_font_size=10,
    )

    fig.add_trace(go.Scatter(
        x=x, y=trace_curr,
        mode="lines",
        name="Current cost",
        line=dict(color="rgba(100,100,100,0.5)", width=1),
    ))
    fig.add_trace(go.Scatter(
        x=x, y=trace_best,
        mode="lines",
        name="Best cost",
        line=dict(color="#d62728", width=2.5),
    ))

    fig.update_layout(height=460)
    return fig


# ---------------------------------------------------------------------------
# Helper: temperature schedule and acceptance probability charts
# ---------------------------------------------------------------------------
def _temp_schedule_charts(t_init_val, alpha_val, i_star):
    col_left, col_right = st.columns([1, 1])

    # LEFT: cooling schedule T(i)
    with col_left:
        levels = np.arange(i_star + 1)
        temps  = t_init_val * (alpha_val ** levels)

        fig_left = go.Figure()
        fig_left.add_trace(go.Scatter(
            x=levels, y=temps,
            mode="lines",
            name="T(i)",
            line=dict(color="#1f77b4", width=2),
        ))
        fig_left.add_hline(
            y=0.001,
            line_dash="dash",
            line_color="grey",
            annotation_text="T_min = 0.001",
            annotation_position="bottom right",
            annotation_font_size=10,
        )
        fig_left.update_layout(
            title="Geometric cooling: T(i) = T_init * alpha^i",
            xaxis_title="Temperature level",
            yaxis_title="Temperature T",
            template="plotly_white",
            height=380,
            margin=dict(l=50, r=20, t=50, b=50),
            showlegend=False,
        )
        fig_left.update_yaxes(type="log")
        st.plotly_chart(fig_left, use_container_width=True)

    # RIGHT: Metropolis acceptance probability vs temperature
    with col_right:
        t_range = np.linspace(max(t_init_val, 0.01), 0.01, 100)
        dc_values  = [0.01, 0.05, 0.1]
        dc_colors  = ["#2ca02c", "#ff7f0e", "#d62728"]
        dc_labels  = ["dC=0.01", "dC=0.05", "dC=0.1"]

        fig_right = go.Figure()
        for dc, color, label in zip(dc_values, dc_colors, dc_labels):
            probs = np.exp(-dc / t_range)
            fig_right.add_trace(go.Scatter(
                x=t_range, y=probs,
                mode="lines",
                name=label,
                line=dict(color=color, width=2),
            ))

        fig_right.update_layout(
            title="P(accept) = exp(-dC / T)",
            xaxis_title="Temperature T",
            yaxis_title="Acceptance probability",
            template="plotly_white",
            height=380,
            margin=dict(l=50, r=20, t=50, b=50),
            legend=dict(orientation="h", y=-0.18),
            annotations=[dict(
                x=0.5, y=-0.28,
                xref="paper", yref="paper",
                text=(
                    "Higher T: algorithm accepts worse moves freely (exploration). "
                    "Lower T: only near-zero dC accepted (exploitation)."
                ),
                showarrow=False,
                font=dict(size=11, color="#555"),
                align="center",
            )],
        )
        st.plotly_chart(fig_right, use_container_width=True)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
for _k, _v in [("animating", False), ("current_frame", 0)]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ---------------------------------------------------------------------------
# Button row -- Run SA always visible; Stop/Reset only active while animating
# ---------------------------------------------------------------------------
btn_col1, btn_col2, _ = st.columns([1, 1, 5])

with btn_col1:
    run_btn = st.button("Run SA", type="primary")

with btn_col2:
    stop_btn = st.button(
        "Stop / Reset",
        type="secondary",
        disabled=not st.session_state["animating"],
    )

# Handle stop: clear everything so the user can start fresh
if stop_btn:
    st.session_state["animating"] = False
    st.session_state["current_frame"] = 0
    for _k in ["trace_curr", "trace_best", "total_iters", "accepted", "anim_frames", "anim_bounds"]:
        st.session_state.pop(_k, None)
    st.rerun()

# ---------------------------------------------------------------------------
# Handle a new Run SA press -- compute trace then kick off animation
# ---------------------------------------------------------------------------
if run_btn:
    st.session_state["animating"] = False   # stop any previous run first
    st.session_state["current_frame"] = 0

    if use_precomputed:
        npz_path = os.path.join(RESULTS_DIR, "exp3_convergence.npz")
        if not os.path.exists(npz_path):
            st.error(f"Pre-computed file not found: {npz_path}")
            st.stop()
        data = np.load(npz_path)
        tc = data["current"].astype(float)
        tb = data["best"].astype(float)
        total_iters = int(data["iterations"])
        accepted    = int(data["accepted"])
        st.info(
            f"Pre-computed trace loaded (seed {int(data['seed'])}, "
            f"{len(tc):,} iterations)."
        )
    else:
        sa_params = SAParams(T_init=float(t_init), T_min=0.001, alpha=alpha, ipt=ipt)
        with st.spinner("Running SA -- this takes a couple of seconds..."):
            sessions = generate(DEFAULT_WORKLOAD, seed=w_seed)
            out = run_sa(sessions, DEFAULT_WORKLOAD, sa=sa_params, seed=42, record_trace=True)
        tc          = out.trace_curr.astype(float)
        tb          = out.trace_best.astype(float)
        total_iters = out.iterations
        accepted    = out.accepted

    n    = len(tc)
    step = max(1, n // 150)
    frames = list(range(step, n + 1, step))
    if n not in frames:
        frames.append(n)

    st.session_state["trace_curr"]   = tc
    st.session_state["trace_best"]   = tb
    st.session_state["total_iters"]  = total_iters
    st.session_state["accepted"]     = accepted
    st.session_state["anim_frames"]  = frames
    st.session_state["anim_bounds"]  = (float(tb.min()) * 0.95, float(tc.max()) * 1.05)
    st.session_state["animating"]    = True
    st.rerun()

# ---------------------------------------------------------------------------
# Animation tick -- one frame per Streamlit rerun
# ---------------------------------------------------------------------------
if st.session_state["animating"] and "trace_curr" in st.session_state:
    tc          = st.session_state["trace_curr"]
    tb          = st.session_state["trace_best"]
    frames      = st.session_state["anim_frames"]
    fi          = st.session_state["current_frame"]
    n           = len(tc)
    y_min, y_max = st.session_state["anim_bounds"]
    end         = frames[fi]

    col_chart, col_metrics = st.columns([3, 1])

    with col_metrics:
        initial_cost = float(tc[0])
        current_best = float(tb[end - 1])
        improvement  = (initial_cost - current_best) / initial_cost * 100.0 if initial_cost > 0 else 0.0
        st.metric("Frame", f"{fi + 1} / {len(frames)}")
        st.metric("Current best cost", f"{current_best:.4f}")
        st.metric("Improvement so far", f"{improvement:.2f}%")

    with col_chart:
        fig = _base_figure(f"Animating... iteration {end:,} of {n:,}")
        fig.add_trace(go.Scatter(
            x=np.arange(end), y=tc[:end],
            mode="lines", name="Current cost",
            line=dict(color="rgba(100,100,100,0.6)", width=1),
        ))
        fig.add_trace(go.Scatter(
            x=np.arange(end), y=tb[:end],
            mode="lines", name="Best cost",
            line=dict(color="#d62728", width=2.5),
        ))
        fig.update_xaxes(range=[0, n])
        fig.update_yaxes(range=[y_min, y_max])
        st.plotly_chart(fig, use_container_width=True, key=f"anim_{fi}")

    time.sleep(frame_sleep)

    if fi + 1 >= len(frames):
        st.session_state["animating"] = False
        st.rerun()
    else:
        st.session_state["current_frame"] += 1
        st.rerun()

# ---------------------------------------------------------------------------
# Finished state -- show full annotated chart and metrics
# ---------------------------------------------------------------------------
elif "trace_curr" in st.session_state and not st.session_state["animating"]:
    tc          = st.session_state["trace_curr"]
    tb          = st.session_state["trace_best"]
    total_iters = st.session_state["total_iters"]
    accepted    = st.session_state["accepted"]
    n           = len(tc)

    col_chart, col_metrics = st.columns([3, 1])

    with col_metrics:
        st.subheader("Run summary")
        initial_cost = float(tc[0])
        final_best   = float(tb[-1])
        improvement  = (initial_cost - final_best) / initial_cost * 100.0 if initial_cost > 0 else 0.0
        accept_rate  = accepted / total_iters * 100.0 if total_iters > 0 else 0.0
        st.metric("Total iterations", f"{total_iters:,}")
        st.metric("Accepted moves",   f"{accepted:,}")
        st.metric("Acceptance rate",  f"{accept_rate:.1f}%")
        st.metric("Cost improvement", f"{improvement:.2f}%")
        st.markdown("---")
        st.markdown(f"**Initial cost:** {initial_cost:.4f}")
        st.markdown(f"**Final best:**   {final_best:.4f}")

    with col_chart:
        st.subheader("Full convergence trace")
        fig = _base_figure()
        fig.add_trace(go.Scatter(
            x=np.arange(n), y=tc,
            mode="lines", name="Current cost",
            line=dict(color="rgba(100,100,100,0.6)", width=1),
        ))
        fig.add_trace(go.Scatter(
            x=np.arange(n), y=tb,
            mode="lines", name="Best cost",
            line=dict(color="#d62728", width=2.5),
        ))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Phase annotations")
    st.plotly_chart(_final_chart(tc, tb, total_iters), use_container_width=True)

# ---------------------------------------------------------------------------
# Idle state
# ---------------------------------------------------------------------------
else:
    st.info("Set the parameters in the sidebar and click **Run SA** to start.")

# ---------------------------------------------------------------------------
# Temperature schedule and acceptance probability (always shown, sidebar-driven)
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Temperature schedule and acceptance probability")
_temp_schedule_charts(t_init, alpha, _i_star)
