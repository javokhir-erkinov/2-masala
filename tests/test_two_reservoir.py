"""Aquitard column between two mixed reservoirs (series 14b)."""

from __future__ import annotations

import numpy as np
import pytest

from aquisalt import column_background as B
from aquisalt import column_two_reservoir as W
from aquisalt.asymptotics import c2_no_storage
from aquisalt.column_exact import c2_exact

N = 400


def points(seed=7, n=N, T=(0.1, 1000.0), Pe=(1e-3, 1.0), gamma=(0.0, 0.5)):
    rng = np.random.default_rng(seed)

    def log_uniform(a, b):
        return a * (b / a) ** rng.random(n)

    return {"P": log_uniform(*Pe) * np.where(rng.random(n) < 0.5, 1.0, -1.0), "T": log_uniform(*T), "R": log_uniform(1e-3, 10.0),
            "Phi": log_uniform(1e-3, 10.0) * (rng.random(n) > 0.2), "R1": log_uniform(1e-3, 0.2), "Phi1": log_uniform(1e-3, 100.0) * (rng.random(n) > 0.2),
            "gamma": gamma[0] + (gamma[1] - gamma[0]) * rng.random(n)}


def column_solution(model, p):
    a = (p["P"], p["T"], p["R"], p["Phi"])
    if model == "M0":
        return c2_exact("M0", *a)
    if model == "M1":
        return B.u2_diffusive_storage(*a, p["gamma"])
    return B.u2_quasi_steady(*a, p["gamma"]) if model == "M2" else c2_no_storage("M2a", *a)


# ------------------------------------------------------------------ (a) limits
@pytest.mark.parametrize("model", ["M0", "M1", "M2", "M2a"])
@pytest.mark.parametrize("limit", ["no_volume_ratio", "strong_flushing"])
def test_limits_give_the_column_with_constant_c1(model, limit):
    p = points()
    p |= {"R1": np.zeros(N)} if limit == "no_volume_ratio" else {"Phi1": np.full(N, 1e14)}
    ratio = W.lower_concentration(model, **p) / column_solution(model, p)
    assert np.max(np.abs(ratio - 1.0)) <= 1e-10


# ------------------------------------------------------------------ (b) uniform concentration
def test_uniform_concentration_is_kept_by_the_full_model():
    p = points(seed=8) | {"gamma": 1.0}
    c1, c2 = W.direct_concentrations("M0", **p)
    assert np.max(np.abs(c1 - 1.0)) <= 1e-10 and np.max(np.abs(c2 - 1.0)) <= 1e-10


def test_uniform_concentration_is_not_kept_without_advection():
    p = points(seed=8) | {"gamma": 1.0}
    for model in ("M1", "M2"):
        c1, c2 = W.direct_concentrations(model, **p)
        assert max(np.max(np.abs(c1 - 1.0)), np.max(np.abs(c2 - 1.0))) > 1e-3


@pytest.mark.parametrize("model", ["M0", "M1", "M2", "M2a"])
def test_shifted_and_direct_equations_agree(model):
    for sigma in (0.0, 1.0, 2.0):
        p = points(seed=9)
        g = p["gamma"]
        c1, c2 = W.direct_concentrations(model, **p, sigma=sigma)
        assert np.max(np.abs(W.lower_concentration(model, **p, sigma=sigma) * (1.0 - g) + g - c2)) <= 1e-9
        assert np.max(np.abs(W.upper_concentration(model, **p, sigma=sigma) * (1.0 - g) + g - c1)) <= 1e-9


# ------------------------------------------------------------------ (c) salt balance
@pytest.mark.parametrize("sigma", [0.0, 1.0, 2.0])
def test_salt_balance_of_the_three_parts(sigma):
    p = points(seed=10)
    u1, u2 = W.upper_concentration("M0", **p, sigma=sigma), W.lower_concentration("M0", **p, sigma=sigma)
    net, gross = W.boundary_salt(**p, sigma=sigma)
    stored = u1 / p["R1"] + W.aquitard_salt(**p, sigma=sigma) + u2 / p["R"]
    scale = 1.0 / p["R1"] + np.abs(gross)
    assert np.max(np.abs(stored - 1.0 / p["R1"] - net) / scale) <= 1e-10


# ------------------------------------------------------------------ (d) closed solution against the inversion
@pytest.mark.parametrize("model", ["M2", "M2a"])
def test_closed_solution_and_inversion(model):
    p = points(seed=11)
    for function in (W.lower_concentration, W.upper_concentration):
        closed, numeric = function(model, **p), function(model, **p, method="inversion")
        assert np.max(np.abs(closed - numeric) / np.maximum(np.abs(closed), 1e-3)) <= 1e-9


def test_contours_agree():
    p = points(seed=12, T=(0.5, 100.0), Pe=(1e-3, 0.2))
    for model in ("M0", "M1"):
        ratio = W.lower_concentration(model, **p, method="saddle") / W.lower_concentration(model, **p, method="talbot")
        assert np.max(np.abs(ratio - 1.0)) <= 1e-7


# ------------------------------------------------------------------ (e) closed system
def test_closed_system_limit():
    """Without flushing and leakage eps(T -> inf) = n' b'/(n1 b1 + n2 b2) = 1/(1/R1 + 1/R)."""
    R1, R = np.array([0.01, 0.075, 0.2, 0.2]), np.array([0.233, 0.01, 1.0, 10.0])
    full, quick = (W.lower_concentration(m, 0.0, 1e7, R, 0.0, R1, 0.0) for m in ("M0", "M2"))
    assert np.max(np.abs((quick / full - 1.0) * (1.0 / R1 + 1.0 / R) - 1.0)) <= 1e-8


# ------------------------------------------------------------------ independent space discretisation
def finite_volume_solution(P, T, R, Phi, R1, Phi1, gamma, sigma, model, cells):
    """c1, c2 of the semi-discrete balances (central differences), exact in time; units of c1(0)."""
    from scipy.linalg import expm

    Pa = P if model == "M0" else 0.0
    n, h = cells + 2, 1.0 / cells
    A, f = np.zeros((n, n)), np.zeros(n)
    down, up = max(P, 0.0), max(-P, 0.0)

    def add_face(left, right, left_value, right_value):
        """Flux from left to right: left_value c_left - right_value c_right, per cell volume."""
        for cell, sign in ((left, -1.0), (right, 1.0)):
            factor = {0: R1, n - 1: R}.get(cell, cells)
            A[cell, left] += sign * factor * left_value
            A[cell, right] -= sign * factor * right_value

    add_face(0, 1, 2.0 / h + Pa, 2.0 / h)                                  # the face value is the reservoir value
    for i in range(1, cells):
        add_face(i, i + 1, 1.0 / h + Pa / 2, 1.0 / h - Pa / 2)
    add_face(cells, n - 1, 2.0 / h, 2.0 / h - Pa)
    A[0, 0] -= Phi1 + up * R1
    f[0] = (Phi1 + down * R1) * sigma
    A[-1, -1] -= Phi + down * R
    f[-1] = (Phi + up * R) * gamma
    M = np.zeros((n + 1, n + 1))
    M[:n, :n], M[:n, n] = A, f
    start = np.full(n + 1, gamma)
    start[0], start[-1] = 1.0, 1.0
    c = expm(M * T) @ start
    return c[0], c[n - 1]


@pytest.mark.parametrize("model", ["M0", "M1"])
@pytest.mark.parametrize("case", [(0.5, 2.0, 0.3, 0.1, 0.1, 0.05, 0.2, 2.0), (-0.5, 5.0, 2.0, 0.0, 0.2, 0.3, 0.5, 0.5), (-0.05, 50.0, 0.05, 0.1, 0.075, 0.0, 0.1, 1.0)])
def test_finite_volumes_converge_to_the_transform(model, case):
    P, T, R, Phi, R1, Phi1, gamma, sigma = case
    exact = [float(np.ravel(v)[0]) for v in W.direct_concentrations(model, P, T, R, Phi, R1, Phi1, gamma, sigma)]
    coarse, fine = (np.abs(np.subtract(finite_volume_solution(*case, model, n), exact)).max() for n in (50, 100))
    assert fine < 2e-5 and (fine < 0.3 * coarse or fine < 1e-9)
