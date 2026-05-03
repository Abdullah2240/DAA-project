"""Cost-function components.

We work directly with the m x p Load matrix (numpy float array) for speed.
The L_max / variance definitions are exactly the ones in Saniya 2.3.
"""
import numpy as np


def l_max(load: np.ndarray) -> float:
    """Peak (server, slot) load."""
    if load.size == 0:
        return 0.0
    return float(load.max())


def sigma_sq(load: np.ndarray) -> float:
    """Population variance over all (server, slot) cells."""
    if load.size == 0:
        return 0.0
    return float(load.var())  # numpy's default is the population variance


def cost(load: np.ndarray, capacity: float, w1: float, w2: float) -> float:
    """Composite normalised cost: w1 * (L_max / C) + w2 * (sigma^2 / C^2)."""
    return w1 * (l_max(load) / capacity) + w2 * (sigma_sq(load) / (capacity ** 2))


def feasible(load: np.ndarray, capacity: float, tol: float = 1e-9) -> bool:
    """True iff no (server, slot) exceeds capacity."""
    return bool((load <= capacity + tol).all())
