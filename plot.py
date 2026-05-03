"""All plot helpers.

Each helper takes already-aggregated data (typically a pandas DataFrame
or a dict) and produces a figure. Styling is centralised in `apply_style`.
"""
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------------------------------
# Styling

ALGO_COLOR = {
    "RR":   "#9aa0a6",   # neutral grey
    "LLF":  "#1f77b4",   # blue
    "SA":   "#d62728",   # red
}
ALGO_LABEL = {"RR": "Round-Robin", "LLF": "Least-Loaded-First", "SA": "Simulated Annealing"}


def apply_style():
    plt.rcParams.update({
        "font.size":       10,
        "axes.titlesize":  11,
        "axes.labelsize":  10,
        "legend.fontsize":  9,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.3,
        "figure.dpi":        110,
        "savefig.dpi":       180,
        "savefig.bbox":      "tight",
    })


# --------------------------------------------------------------------------
# Graph 1 - headline grouped bar (L_max + sigma^2 across algorithms)

def headline_bar(
    means: Dict[str, Dict[str, float]],
    stds:  Dict[str, Dict[str, float]],
    capacity: float,
    outfile: str,
):
    """means[algo] = {'L_max': .., 'sigma2': ..}; same shape for stds."""
    apply_style()
    algos = ["RR", "LLF", "SA"]
    x = np.arange(len(algos))
    width = 0.35

    lmax_norm   = [means[a]["L_max"]  / capacity        for a in algos]
    sigma_norm  = [means[a]["sigma2"] / (capacity ** 2) for a in algos]
    lmax_err    = [stds[a]["L_max"]   / capacity        for a in algos]
    sigma_err   = [stds[a]["sigma2"]  / (capacity ** 2) for a in algos]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    b1 = ax.bar(x - width/2, lmax_norm,  width, yerr=lmax_err,
                color=[ALGO_COLOR[a] for a in algos], alpha=0.85,
                capsize=3, label="$L_{max} / C$")
    b2 = ax.bar(x + width/2, sigma_norm, width, yerr=sigma_err,
                color=[ALGO_COLOR[a] for a in algos], alpha=0.45,
                capsize=3, label=r"$\sigma^2 / C^2$")
    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.text(len(algos) - 0.3, 1.02, "capacity", fontsize=8, color="black", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([ALGO_LABEL[a] for a in algos])
    ax.set_ylabel("Normalised metric")
    ax.set_title("Peak load and load variance across algorithms")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


# --------------------------------------------------------------------------
# Graph 2 - scalability (L_max vs n)

def scalability(
    by_algo: Dict[str, List[Dict]],   # by_algo[algo] = list of {n, mean, std}
    outfile: str,
):
    apply_style()
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for algo, points in by_algo.items():
        ns   = [p["n"]    for p in points]
        mean = np.array([p["mean"] for p in points])
        std  = np.array([p["std"]  for p in points])
        ax.plot(ns, mean, marker="o", color=ALGO_COLOR[algo], label=ALGO_LABEL[algo])
        ax.fill_between(ns, mean - std, mean + std,
                        color=ALGO_COLOR[algo], alpha=0.18)
    ax.set_xscale("log")
    ax.set_xlabel("Sessions per instance, $n$ (log scale)")
    ax.set_ylabel("$L_{max}$ (RU)")
    ax.set_title("Scalability of $L_{max}$ vs. session count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


# --------------------------------------------------------------------------
# Graph 3 - convergence (current vs best cost vs iteration)

def convergence(
    trace_curr: np.ndarray,
    trace_best: np.ndarray,
    outfile: str,
    title: str = "SA convergence trace",
):
    """Two-panel convergence figure with phase labelling.

    Left panel: the full trace, with the three SA phases shaded and the
    basin-escape moment marked. The shaded region between current and
    best cost is filled red so the gap between exploration noise and
    best-so-far is unambiguous.
    Right panel: a zoom into the basin-escape window, showing the
    "exploration -> escape -> exploitation" pattern in detail.
    """
    apply_style()

    n = len(trace_curr)
    iters = np.arange(n)

    # Locate the largest single best-cost drop — that is the basin escape
    diffs = np.diff(trace_best)
    if (diffs < 0).any():
        escape_iter = int(np.argmin(diffs))
    else:
        escape_iter = int(np.argmin(trace_best))

    # Estimate the three phases from the best-cost trajectory:
    # exploration: 0 -> escape; escape: at escape_iter; exploitation: after
    explore_end = max(escape_iter, n // 20)
    exploit_start = min(escape_iter + 1, n - 1)

    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.5, 1.0]}
    )

    # ------- LEFT: Full trace ---------------------------------------
    # Shaded phase backgrounds (subtle)
    ax_full.axvspan(0, explore_end,           color="#fde2c2", alpha=0.45, zorder=0)
    ax_full.axvspan(explore_end, exploit_start, color="#ffd6d6", alpha=0.55, zorder=0)
    ax_full.axvspan(exploit_start, n,         color="#dbe9d8", alpha=0.45, zorder=0)

    ax_full.plot(iters, trace_curr, color="#5a5a5a", alpha=0.55,
                 linewidth=0.6, label="Current cost", zorder=2)
    ax_full.plot(iters, trace_best, color=ALGO_COLOR["SA"], linewidth=2.4,
                 label="Best so far", zorder=4)

    # Fill between to show the noise gap
    ax_full.fill_between(iters, trace_best, trace_curr,
                         where=(trace_curr > trace_best),
                         color=ALGO_COLOR["SA"], alpha=0.12, zorder=1)

    # Phase labels
    ymin, ymax = trace_best.min(), trace_curr.max()
    label_y = ymax - 0.08 * (ymax - ymin)
    ax_full.text(explore_end / 2, label_y, "exploration",
                 ha="center", fontsize=9, color="#7a4a00")
    ax_full.text((explore_end + exploit_start) / 2, label_y, "escape",
                 ha="center", fontsize=9, color="#902020")
    ax_full.text((exploit_start + n) / 2, label_y, "exploitation",
                 ha="center", fontsize=9, color="#3a6a30")

    ax_full.axvline(escape_iter, color="black", linestyle="--",
                    linewidth=0.8, alpha=0.5)

    ax_full.set_xlabel("SA iteration")
    ax_full.set_ylabel("Composite cost $C(f)$")
    ax_full.set_title("Full trace")
    ax_full.legend(loc="upper right")

    # ------- RIGHT: Zoom on the basin escape -------------------------
    # window width adapted to total iterations; show ~3% of the run
    half = max(300, n // 60)
    lo = max(0, escape_iter - half)
    hi = min(n, escape_iter + half)
    z = slice(lo, hi)

    ax_zoom.fill_between(iters[z], trace_best[z], trace_curr[z],
                         where=(trace_curr[z] > trace_best[z]),
                         color=ALGO_COLOR["SA"], alpha=0.20, zorder=1)
    ax_zoom.plot(iters[z], trace_curr[z], color="#5a5a5a", alpha=0.85,
                 linewidth=0.8, label="Current cost", zorder=2)
    ax_zoom.plot(iters[z], trace_best[z], color=ALGO_COLOR["SA"], linewidth=2.4,
                 label="Best so far", zorder=4)
    ax_zoom.axvline(escape_iter, color="black", linestyle="--",
                    linewidth=0.9, alpha=0.6)

    # Annotate the escape point
    y_at = trace_best[escape_iter]
    ax_zoom.annotate("basin\nescape", xy=(escape_iter, y_at),
                     xytext=(escape_iter + half * 0.15, y_at + (trace_curr[z].max() - y_at) * 0.4),
                     fontsize=9, ha="left",
                     arrowprops=dict(arrowstyle="->", color="black",
                                     lw=0.9, alpha=0.7))

    ax_zoom.set_xlabel("SA iteration")
    ax_zoom.set_title(f"Zoom on the escape (iter {lo}-{hi})")
    ax_zoom.legend(loc="upper right")

    # Box on the left panel showing what the right panel zooms into
    ax_full.axvspan(lo, hi, color="black", alpha=0.06)

    fig.suptitle(title, y=1.00)
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


# --------------------------------------------------------------------------
# Graph 4 - sensitivity heatmap (alpha x T0)

def sensitivity_heatmap(
    grid: np.ndarray,                # shape (n_alpha, n_T0); values = mean cost
    alphas: Sequence[float],
    T0s: Sequence[float],
    outfile: str,
    metric_label: str = "Mean cost",
):
    apply_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    im = ax.imshow(grid, cmap="viridis_r", aspect="auto", origin="lower")
    ax.set_xticks(range(len(T0s)));    ax.set_xticklabels([str(t) for t in T0s])
    ax.set_yticks(range(len(alphas))); ax.set_yticklabels([str(a) for a in alphas])
    ax.set_xlabel(r"$T_0$")
    ax.set_ylabel(r"$\alpha$")
    # annotate
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                    color="white" if grid[i, j] > grid.mean() else "black",
                    fontsize=9)
    cbar = fig.colorbar(im, ax=ax, label=metric_label)
    ax.set_title(r"Sensitivity of cost to $\alpha$ and $T_0$")
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


# --------------------------------------------------------------------------
# Graph 5 - Pareto front (sigma^2 vs L_max for varying w1)

def pareto_front(
    points: List[Dict],   # [{w1, L_max_mean, sigma2_mean}]
    outfile: str,
):
    apply_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    pts = sorted(points, key=lambda p: p["L_max_mean"])
    xs = [p["L_max_mean"]  for p in pts]
    ys = [p["sigma2_mean"] for p in pts]
    ax.plot(xs, ys, "-o", color=ALGO_COLOR["SA"])
    for p in pts:
        ax.annotate(f"$w_1$={p['w1']}", (p["L_max_mean"], p["sigma2_mean"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("$L_{max}$ (RU)")
    ax.set_ylabel(r"$\sigma^2$ (RU$^2$)")
    ax.set_title(r"SA Pareto front - $L_{max}$ vs. $\sigma^2$ trade-off")
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


# --------------------------------------------------------------------------
# Graph 6 - empirical complexity verification (wall-clock vs n)

def empirical_complexity(
    ns:        Sequence[int],
    means:     Sequence[float],
    stds:      Sequence[float],
    fit_slope: Optional[float],
    outfile: str,
):
    apply_style()
    ns_arr   = np.array(ns)
    mean_arr = np.array(means)
    std_arr  = np.array(stds)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.errorbar(ns_arr, mean_arr, yerr=std_arr, fmt="o-",
                color=ALGO_COLOR["SA"], capsize=3, label="measured")
    if fit_slope is not None:
        ref = mean_arr[0] * (ns_arr / ns_arr[0]) ** fit_slope
        ax.plot(ns_arr, ref, ":", color="black",
                label=fr"$\propto n^{{{fit_slope:.2f}}}$ fit")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$n$ (sessions, log)")
    ax.set_ylabel("Wall-clock time (s, log)")
    ax.set_title("Empirical complexity verification")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)
