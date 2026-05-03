"""Render every figure from the saved experiment CSVs.

Run this AFTER the experiment scripts have populated `results/`. The
notebook calls these same plot helpers, so figures stay consistent.
"""
import os

import numpy as np
import pandas as pd

from plot import (
    convergence,
    empirical_complexity,
    headline_bar,
    pareto_front,
    scalability,
    sensitivity_heatmap,
)

ROOT      = os.path.dirname(os.path.abspath(__file__))
RESULTS   = os.path.join(ROOT, "results")
FIGURES   = os.path.join(ROOT, "figures")
os.makedirs(FIGURES, exist_ok=True)


def fig1_headline():
    df = pd.read_csv(os.path.join(RESULTS, "exp1_all.csv"))
    means = {a: df[df.algo == a][["L_max", "sigma2"]].mean().to_dict()
             for a in ["RR", "LLF", "SA"]}
    stds  = {a: df[df.algo == a][["L_max", "sigma2"]].std().to_dict()
             for a in ["RR", "LLF", "SA"]}
    headline_bar(means, stds, capacity=12.0,
                 outfile=os.path.join(FIGURES, "fig1_headline.png"))
    print("  fig1_headline.png")


def fig2_scalability():
    df = pd.read_csv(os.path.join(RESULTS, "exp2_scalability.csv"))
    by_algo = {}
    for algo in ["RR", "LLF", "SA"]:
        sub = df[df.algo == algo]
        # Group by scale_factor since n varies seed-to-seed
        agg = sub.groupby("scale_factor").agg(
            n=("n", "mean"), mean=("L_max", "mean"), std=("L_max", "std")
        ).reset_index()
        by_algo[algo] = agg.to_dict(orient="records")
    scalability(by_algo, outfile=os.path.join(FIGURES, "fig2_scalability.png"))
    print("  fig2_scalability.png")


def fig3_convergence():
    z = np.load(os.path.join(RESULTS, "exp3_convergence.npz"))
    convergence(z["current"], z["best"],
                outfile=os.path.join(FIGURES, "fig3_convergence.png"),
                title=f"SA convergence (workload seed {int(z['seed'])}; "
                      f"{int(z['accepted'])} accepted moves of {int(z['iterations'])})")
    print("  fig3_convergence.png")


def fig4_sensitivity():
    df = pd.read_csv(os.path.join(RESULTS, "exp4_sensitivity.csv"))
    # Aggregate over T_min (collapse) and across workload seeds (mean)
    agg = df.groupby(["alpha", "T_init"]).agg(cost=("cost", "mean")).reset_index()
    alphas = sorted(agg.alpha.unique())
    T0s    = sorted(agg.T_init.unique())
    grid = np.empty((len(alphas), len(T0s)))
    for i, a in enumerate(alphas):
        for j, t0 in enumerate(T0s):
            grid[i, j] = agg[(agg.alpha == a) & (agg.T_init == t0)].cost.values[0]
    sensitivity_heatmap(grid, alphas, T0s,
                        outfile=os.path.join(FIGURES, "fig4_sensitivity.png"),
                        metric_label="Mean cost (lower is better)")
    print("  fig4_sensitivity.png")


def fig5_pareto():
    df = pd.read_csv(os.path.join(RESULTS, "exp5_pareto.csv"))
    agg = df.groupby("w1").agg(
        L_max_mean=("L_max", "mean"), sigma2_mean=("sigma2", "mean")
    ).reset_index()
    points = agg.to_dict(orient="records")
    pareto_front(points, outfile=os.path.join(FIGURES, "fig5_pareto.png"))
    print("  fig5_pareto.png")


def fig6_complexity():
    df = pd.read_csv(os.path.join(RESULTS, "exp6_complexity.csv"))
    agg = df.groupby("scale_factor").agg(
        n=("n", "mean"), mean_t=("runtime_s", "mean"), std_t=("runtime_s", "std")
    ).reset_index()
    ns    = list(agg.n.values)
    means = list(agg.mean_t.values)
    stds  = list(agg.std_t.values)
    slope, _ = np.polyfit(np.log(ns), np.log(means), 1)
    empirical_complexity(ns, means, stds, fit_slope=slope,
                         outfile=os.path.join(FIGURES, "fig6_complexity.png"))
    print(f"  fig6_complexity.png  (fitted slope: {slope:.3f})")


if __name__ == "__main__":
    print("rendering figures...")
    fig1_headline()
    fig2_scalability()
    fig3_convergence()
    fig4_sensitivity()
    fig5_pareto()
    fig6_complexity()
    print("done.")
