"""Closed formulas for the aquitard column between a fixed upper layer and a mixed lower layer.

Dimensionless column problem (same equations as aquisalt.reduced.column_problem):

    P    = q_L b' / (n' D'_z)   signed, downward > 0;  Pe' = |P|, P+ = max(P, 0)
    T    = t / t_d,  t_d = b'^2 / D'_z
    R    = n' b' / (n2 b2),  Phi = q_h t_d / (n2 b2),  a = Phi / R
    dc2/dT = R j - (Phi + P+ R) c2,   j = J(b') b' / (n' D'_z),   c1 = 1, c2(0) = c'(0) = 0.

eps = (m2_model - m2_M0) / m2_M0 with m2 = n2 b2 c2. Models as in aquisalt.reduced:
M0 full, M1 without advection in the aquitard, M2 diffusive exchange without aquitard storage,
M2a steady advective-dispersive flux without aquitard storage.

Sources: F1 steady flux of the advection-dispersion equation in a layer; F2 first-order term of
F1 in P; F3, F4 low-frequency expansion of the Laplace solution for P = 0
(x / sinh x ~ 1 - x^2/6, x coth x ~ 1 + x^2/3, x^2 = s t_d), which contains the classical
diffusion time lag t_d / 6; F5 sum of the two parts; F6 linear ordinary differential equation.
All functions broadcast over NumPy arrays.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
SERIES_LIMIT = 1e-4
TIME_LAG = 1.0 / 6.0          # classical diffusion time lag in units of t_d (P = 0 only)


def bernoulli(x: ArrayLike) -> FloatArray:
    """B(x) = x / (exp(x) - 1); series 1 - x/2 + x^2/12 for |x| < 1e-4 (next term x^4/720)."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < SERIES_LIMIT
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 - x / 2.0 + x * x / 12.0, safe / np.expm1(safe))


def steady_c2_full(P: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """F1, M0 and M2a: c2/c1 = B(-P) / (a + P+ + B(P))."""
    P = np.asarray(P, dtype=float)
    return bernoulli(-P) / (np.asarray(Phi) / R + np.maximum(P, 0.0) + bernoulli(P))


def steady_c2_diffusive(P: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """F1, M1 and M2: c2/c1 = 1 / (a + P+ + 1)."""
    return 1.0 / (np.asarray(Phi) / R + np.maximum(np.asarray(P, dtype=float), 0.0) + 1.0)


def steady_error(P: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """F1: eps_inf = (a + P+ + B(P)) / (B(-P) (a + P+ + 1)) - 1 (the same for M1 and M2)."""
    P = np.asarray(P, dtype=float)
    s = np.asarray(Phi) / R + np.maximum(P, 0.0)
    return (s + bernoulli(P)) / (bernoulli(-P) * (s + 1.0)) - 1.0


def advective_error(P: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """F2: eps_adv ~ -(P/2) (Phi + 2R) / (Phi + R); |eps_adv| between |P|/2 and |P|."""
    R, Phi = np.asarray(R, dtype=float), np.asarray(Phi, dtype=float)
    return -0.5 * np.asarray(P, dtype=float) * (Phi + 2.0 * R) / (Phi + R)


def storage_error_early(T: ArrayLike) -> FloatArray:
    """F3: eps_st,0 = 1 / (6T - 1), T > 1/6 (P = 0, no flushing, time lag t_d/6); nan otherwise."""
    T = np.asarray(T, dtype=float)
    ok = T > TIME_LAG
    return np.where(ok, 1.0 / np.where(ok, 6.0 * T - 1.0, 1.0), np.nan)


def storage_error(T: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """F4: (1 - exp(-lam T)) / (1 - exp(-lam' (T - 1/6))) - 1, lam = R + Phi,
    lam' = lam / (1 + R/3), T > 1/6 (P = 0); nan otherwise."""
    T, R, Phi = (np.asarray(v, dtype=float) for v in (T, R, Phi))
    lam = R + Phi
    lag = T - TIME_LAG
    ok = lag > 0.0
    return np.where(ok, np.expm1(-lam * T) / np.expm1(-lam / (1.0 + R / 3.0) * np.where(ok, lag, 1.0)) - 1.0, np.nan)


def combined_bound(P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """F5: E = |eps_adv| + eps_st (F2 + F4)."""
    return np.abs(advective_error(P, R, Phi)) + storage_error(T, R, Phi)


def storage_supremum(T: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    """S(T) = max of F4 over the grid R x Phi; returns (S, R at the maximum, Phi at the maximum)."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    R, Phi = np.atleast_1d(np.asarray(R, dtype=float)), np.atleast_1d(np.asarray(Phi, dtype=float))
    S, at_R, at_Phi = np.empty(T.size), np.empty(T.size), np.empty(T.size)
    for k, t in enumerate(T):
        field = storage_error(t, R[:, None], Phi[None, :])
        if not np.isfinite(field).all():
            S[k] = at_R[k] = at_Phi[k] = np.nan
            continue
        i, j = np.unravel_index(int(np.argmax(field)), field.shape)
        S[k], at_R[k], at_Phi[k] = field[i, j], R[i], Phi[j]
    return S, at_R, at_Phi


def universal_bound(P: ArrayLike, S: ArrayLike) -> FloatArray:
    """F5, any R, Phi >= 0: E_u = Pe' + S(T)."""
    return np.abs(np.asarray(P, dtype=float)) + np.asarray(S, dtype=float)


def rate(model: str, P: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """F6: relaxation rate per t_d, M2: R + Phi + P+ R; M2a: R B(P) + Phi + P+ R."""
    P, R, Phi = (np.asarray(v, dtype=float) for v in (P, R, Phi))
    factor = {"M2": 1.0, "M2a": bernoulli(P)}[model]
    return R * factor + Phi + np.maximum(P, 0.0) * R


def c2_no_storage(model: str, P: ArrayLike, T: ArrayLike, R: ArrayLike, Phi: ArrayLike) -> FloatArray:
    """F6: c2/c1 = c2_inf (1 - exp(-mu T)) for M2 and M2a (exact solution of the model)."""
    steady = {"M2": steady_c2_diffusive, "M2a": steady_c2_full}[model](P, R, Phi)
    return -steady * np.expm1(-rate(model, P, R, Phi) * np.asarray(T, dtype=float))
