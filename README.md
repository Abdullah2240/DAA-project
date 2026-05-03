# SA-LMS Scheduling - Implementation

Python implementation of the Simulated Annealing scheduler for the LMS
load-scheduling problem, plus the two greedy baselines, the synthetic
workload generator, and every experiment behind the report's figures.

The code mirrors the report sections: workload generator (section 4.1), baselines
(section 4.2), benchmark results (section 4.3), parameter sensitivity (section 4.4), the
extra Pareto and empirical-complexity studies, and the conclusion (section 5).

## Layout

```
benchmark/
  config.py            workload + SA hyperparameters
  generator.py         non-homogeneous Poisson workload, four session classes
  baselines.py         Round-Robin and Least-Loaded-First
  sa.py                Simulated Annealing - direct translation of pseudocode
  metrics.py           L_max, sigma^2, normalised composite cost
  harness.py           one-call runner returning Result records, plus CSV writer
  plot.py              matplotlib helpers, one per figure type
  generate_figures.py  read all CSVs, render every figure into figures/
  experiments/
    exp1_headline.py        RR vs LLF vs SA on the nominal workload
    exp2_scalability.py     L_max vs n at five scale factors
    exp3_convergence.py     per-iteration cost trace for the showcase plot
    exp4_sensitivity.py     18-cell (alpha x T_init x T_min) grid
    exp5_pareto.py          weight sweep tracing the Pareto front
    exp6_complexity.py      wall-clock vs n on log-log
  notebooks/
    results.ipynb           interactive re-creation of every figure
  tests/
    test_basic.py           smoke tests (run before every commit)
  results/                  CSVs and the convergence .npz live here
  figures/                  generated PNGs
```

## Setup

```bash
pip install -r requirements.txt
```

Tested on Python 3.14, numpy 1.26+, matplotlib 3.7+, pandas 2.0+.

## Reproduce all results

```bash
# Run every experiment (about 1 minute total on a modern laptop)
python experiments/exp1_headline.py
python experiments/exp2_scalability.py
python experiments/exp3_convergence.py
python experiments/exp4_sensitivity.py
python experiments/exp5_pareto.py
python experiments/exp6_complexity.py

# Render every figure from the CSVs
python generate_figures.py
```

Or step through the notebook:

```bash
jupyter notebook notebooks/results.ipynb
```

## Interactive Dashboard

A Streamlit web app provides interactive exploration of all results.

```bash
cd benchmark
streamlit run app.py
```

This opens a browser UI with three pages:
- **Algorithm Comparison**: run RR, LLF, and SA live with adjustable workload and SA parameters
- **SA Convergence**: watch the SA cost trace animate in real time, with phase annotations
- **Sensitivity and Pareto**: interactive heatmap of the parameter grid and the L_max vs sigma^2 trade-off front

## Tests

```bash
python -m pytest tests/ -v
```

## What each module does

- **`config.py`** - every tunable parameter in one place. The defaults
  match the calibrated workload used throughout the report (m=10, p=20,
  C=12, delta=3, burst_lambda=100). Per-class lambdas and the class
  mix are top-level dicts so notebook cells can override them without
  editing the file.

- **`generator.py`** - implements the non-homogeneous Poisson process from
  Saniya 2.1: high arrival rate during the burst window, low rate
  off-peak. Per-session demand is drawn class-conditionally
  (`Poisson(lambda_type)`). Deterministic in `seed`.

- **`baselines.py`** - Round-Robin (rotate servers, place at arrival
  slot) and Least-Loaded-First (greedy with feasibility checks). LLF
  with `sort_by_demand=True` doubles as the warm start for SA per
  Anosh 3.2.

- **`sa.py`** - direct translation of Anosh 3.2, 3.3 and 3.4. The
  neighbour generator does its O(1) feasibility checks before the
  O(m*p) cost recompute and restores `Load` before returning, exactly
  as the loop-invariant proof requires. Metropolis criterion is
  applied in the main loop only.

- **`metrics.py`** - `L_max` is `Load.max()`, `sigma^2` is
  `Load.var()` (population variance, dividing by m*p), and `cost(...)`
  is the normalised weighted sum.

- **`harness.py`** - wraps a single (algorithm, instance, seed) call
  and returns a `Result` record suitable for CSV-ing.

- **`plot.py`** - separated from the experiment scripts so that the
  notebook and `generate_figures.py` can both call into the same
  helpers without duplicating styling code.

## Calibration note

The defaults in `config.py` use `burst_lambda = 100` and `delta = 3`
rather than the values literally suggested in Saniya 2.1
(`burst_lambda ~ 150`, `delta = 2`). At the literal values the
problem's feasible region is so narrow that even SA cannot place every
session within capacity - we documented this in section 4.1 of the report as
an empirical calibration finding. The cooling schedule, weights, and
all other parameters are unchanged.

## Output files

After running all experiments:

```
results/
  exp1_RR.csv, exp1_LLF.csv, exp1_SA.csv, exp1_all.csv
  exp2_scalability.csv
  exp3_convergence.npz
  exp4_sensitivity.csv
  exp5_pareto.csv
  exp6_complexity.csv

figures/
  fig1_headline.png         RR vs LLF vs SA - peak load and variance
  fig2_scalability.png      L_max as n grows
  fig3_convergence.png      SA cost trace with Metropolis acceptances
  fig4_sensitivity.png      alpha x T_init heatmap of mean cost
  fig5_pareto.png           L_max vs sigma^2 trade-off front
  fig6_complexity.png       wall-clock vs n with log-log slope fit
```
