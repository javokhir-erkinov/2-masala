"""Series 14c: the criteria C0, Caud, Cf and the diagnostic variant Df in one place.

Every function takes broadcastable arrays: P (signed), T, R1, Phi1, gamma, sigma. The definitions are
those of configs/t14c_criterion.json, committed before the results; none uses the exact solution.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from aquisalt import column_two_reservoir as W

from .t14b_two_reservoir import advective_supremum, upper_term

COORDINATES = ("P", "T", "R", "Phi", "R1", "Phi1", "gamma", "sigma")


def names(settings: dict[str, Any]) -> list[str]:
    shares = [f"{f:g}" for f in settings["criterion"]["shares_f"]]
    return ["C0", "Caud", *(f"C{f}" for f in shares), *(f"D{f}" for f in shares)]


def excess_share(gamma, sigma):
    """u_s = (sigma - gamma)/(1 - gamma)."""
    return (np.asarray(sigma, dtype=float) - gamma) / (1.0 - np.asarray(gamma, dtype=float))


def lower_share(Pe, T, R1, Phi1, u_s):
    """u_lb(T) = min(1, u_s) - R1 [(1 + Pe') min(T, 1/Phi1) + 1/3]."""
    Phi1, T = np.broadcast_arrays(np.asarray(Phi1, dtype=float), np.asarray(T, dtype=float))
    time = np.where(Phi1 * T > 1.0, 1.0 / np.where(Phi1 > 0.0, Phi1, 1.0), T)
    return np.minimum(1.0, u_s) - R1 * ((1.0 + Pe) * time + 1.0 / 3.0)


def estimates(settings: dict[str, Any], P, T, R1, Phi1, gamma, sigma) -> dict[str, np.ndarray]:
    """Error estimate of every criterion; infinite where the criterion is not applicable."""
    c = settings["criterion"]
    P, T, R1, Phi1, gamma, sigma = (np.asarray(v, dtype=float) for v in (P, T, R1, Phi1, gamma, sigma))
    Pe, us = np.abs(P), excess_share(gamma, sigma)
    storage = float(c["A_storage"]) / T
    flushed = 1.0 / np.maximum(1.0, Phi1 * T)
    late = T >= float(c["T_min"])
    out = {"C0": advective_supremum(Pe, gamma) + storage + upper_term(R1, Pe, T, gamma, Phi1)}
    least = np.minimum(1.0, sigma)
    local = np.where(gamma == 0.0, 0.0, gamma / np.where(least > 0.0, least, 1.0))
    usable = (local < 1.0) & ((least > 0.0) | (gamma == 0.0))
    local = np.where(usable, local, 0.0)
    out["Caud"] = np.where(usable, advective_supremum(Pe, local) + storage + upper_term(R1, Pe, T, local, Phi1), np.inf)
    share = lower_share(Pe, T, R1, Phi1, us)
    safe = np.where(share > 0.0, share, 1.0)
    steady = np.maximum(*W.steady_supremum(P, gamma, us, R1, Phi1))
    x = Pe * gamma / (1.0 - gamma) / safe
    early = np.expm1(Pe) * (1.0 + x) + x
    upper = R1 * flushed / safe
    for f in c["shares_f"]:
        allowed = (share >= float(f)) & (share > 0.0)
        out[f"C{f:g}"] = np.where(allowed, steady + storage + upper, np.inf)
        out[f"D{f:g}"] = np.where(allowed, np.maximum(steady, early) + storage + upper, np.inf)
    return {k: np.where(late, v, np.inf) for k, v in out.items()}


def parts(model: str, P, T, R, Phi, R1, Phi1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, b, c) of u2 = a + u_s b + g c; c = 0 for M0."""
    u = lambda gamma, sigma: W.lower_concentration(model, P, T, R, Phi, R1, Phi1, gamma, sigma)  # noqa: E731
    a = u(0.0, 0.0)
    b = u(0.0, 1.0) - a
    return a, b, np.zeros_like(a) if model == "M0" or not np.any(np.asarray(P) != 0.0) else u(0.5, 0.5) - a


def combine(p, gamma, sigma) -> np.ndarray:
    return p[0] + excess_share(gamma, sigma) * p[1] + gamma / (1.0 - gamma) * p[2]


def direct_errors(settings: dict[str, Any], x: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """u2 of M0 and eps of the models (nan where undefined) at the points x (COORDINATES)."""
    values = [x[k] for k in COORDINATES]
    base = W.lower_concentration("M0", *values)
    ok = base >= float(settings["undefined_fraction"])
    safe = np.where(ok, base, 1.0)
    return base, {m: np.where(ok, W.lower_concentration(m, *values) / safe - 1.0, np.nan) for m in settings["models"]}
