"""Analytical well-function references for water-flow validation."""

from __future__ import annotations

from math import exp

from scipy.integrate import quad
from scipy.special import exp1


def hantush_jacob_well_function(u: float, beta: float) -> float:
    """Evaluate W(u, beta) by the defining improper integral."""
    if u <= 0 or beta < 0:
        raise ValueError("u must be positive and beta must be nonnegative")
    value, _ = quad(
        lambda s: exp(-s - beta * beta / (4.0 * s)) / s,
        u,
        float("inf"),
        epsabs=1e-12,
        epsrel=1e-12,
        limit=200,
    )
    return float(value)


def theis_well_function(u: float) -> float:
    """Evaluate the Theis well function E1(u)."""
    if u <= 0:
        raise ValueError("u must be positive")
    return float(exp1(u))
