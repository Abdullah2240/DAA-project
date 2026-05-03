"""Central configuration for all benchmark runs.

Numbers here mirror Saniya's published Section 2 (problem formalisation) and
Anosh's Section 3.4 (default SA hyperparameters). Anything we tune in the
experiments overrides values here, but these are the nominal defaults.
"""
from dataclasses import dataclass


# Session classes ------------------------------------------------------------
# Four types, per Saniya 2.1. The lambdas here are the per-class Poisson
# parameters for the demand draw d(s) ~ Poisson(lambda_type).
CLASS_LAMBDA = {
    "page_load": 0.5,
    "quiz": 1.2,
    "file_submission": 2.5,
    "video_stream": 4.0,
}

# Class mix is our own defensible split: heavy browse, moderate quiz traffic,
# small assignment-upload tail, rare video.  Documented in section 4.1 of the report.
CLASS_MIX = {
    "page_load": 0.60,
    "quiz": 0.20,
    "file_submission": 0.15,
    "video_stream": 0.05,
}


# Problem instance defaults --------------------------------------------------
@dataclass(frozen=True)
class Workload:
    slot_seconds: int = 30        # Delta_t
    num_slots:    int = 20        # p; window = p * slot_seconds = 600 s
    num_servers:  int = 10        # m
    capacity:     float = 12.0    # C, in RU per (server, slot)
    delta:        int = 3         # latency tolerance, in slots

    # Cost weights (Saniya 2.3.3). Sum to 1; tunable for the Pareto sweep.
    w1: float = 0.7               # weight on L_max
    w2: float = 0.3               # weight on sigma^2

    # Non-homogeneous Poisson arrivals.
    # First `burst_slots` get burst rate, the rest get the off-peak baseline.
    # burst_lambda was 150 in Saniya 2.1; tuned down to 100 in section 4.1 of the
    # report after empirical calibration showed 150 forced even SA into a
    # regime where the latency window (delta=2) gave no feasible cells.
    burst_lambda:    float = 100.0
    baseline_lambda: float =   2.0
    burst_slots:     int   =  10


@dataclass(frozen=True)
class SAParams:
    T_init: float = 100.0
    T_min:  float = 0.001
    alpha:  float = 0.95
    ipt:    int   = 100           # proposals per temperature level


# A single shared instance; experiments construct their own when they need
# to override individual fields.
DEFAULT_WORKLOAD = Workload()
DEFAULT_SA       = SAParams()


def i_star(sa: SAParams = DEFAULT_SA) -> int:
    """Geometric-cooling step count to hit T_min from T_init."""
    import math
    return math.ceil(math.log(sa.T_min / sa.T_init) / math.log(sa.alpha))


def total_iterations(sa: SAParams = DEFAULT_SA) -> int:
    return i_star(sa) * sa.ipt
