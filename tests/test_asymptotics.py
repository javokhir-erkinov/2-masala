"""Closed formulas F1-F6 (aquisalt.asymptotics) and the exact column solution."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from aquisalt import asymptotics as A
from aquisalt.column_exact import c2_exact, transform
from aquisalt.reduced import column_problem
from aquisalt.reference import laplace
from aquisalt.reference.rowe_booker import RoweBookerParameters, pools

PAIRS = [(0.001, 100.0), (0.1, 0.1), (0.2, 0.0), (0.45, 1.0), (2.0, 10.0), (10.0, 0.0)]


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_bernoulli_branches_are_continuous(sign):
    x = sign * A.SERIES_LIMIT
    series = 1.0 - x / 2.0 + x * x / 12.0
    assert abs(series - x / np.expm1(x)) <= 1e-14
    assert abs(A.bernoulli(np.nextafter(x, 0.0)) - A.bernoulli(x)) <= 1e-14
    assert A.bernoulli(0.0) == 1.0


@pytest.mark.parametrize("R,Phi", PAIRS)
def test_steady_error_vanishes_without_advection(R, Phi):
    P = np.array([1e-2, 1e-4, 1e-6, 1e-8, 0.0])
    for sign in (1.0, -1.0):
        err = np.abs(A.steady_error(sign * P, R, Phi))
        assert np.all(err <= 1.01 * P + 1e-15)
        assert err[-1] <= 1e-15


@pytest.mark.parametrize("R,Phi", PAIRS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_first_order_error_is_the_derivative(R, Phi, sign):
    # one-sided fourth-order difference: P+ has a kink at P = 0
    h = 1e-3
    f = A.steady_error(sign * h * np.arange(5), R, Phi)
    derivative = sign * (-25 * f[0] + 48 * f[1] - 36 * f[2] + 16 * f[3] - 3 * f[4]) / (12 * h)
    assert abs(derivative - A.advective_error(1.0, R, Phi)) <= 1e-8


def test_storage_error_limit_without_flushing():
    T = np.array([0.5, 1.0, 6.0, 30.0])
    limit = A.storage_error_early(T)
    for lam in (1e-5, 1e-6, 1e-7):
        assert np.max(np.abs(A.storage_error(T, 0.5 * lam, 0.5 * lam) - limit)) <= 20.0 * lam
    assert np.isnan(A.storage_error(0.1, 0.1, 0.1)) and np.isnan(A.storage_error_early(0.1))


@pytest.mark.parametrize("model", ["M2", "M2a"])
@pytest.mark.parametrize("P", [3.0, 0.05, -0.05, -3.0])
def test_no_storage_solution_satisfies_the_ode(model, P):
    R, Phi = 0.45, 1.0
    down, up = (1.0, 1.0) if model == "M2" else (P * np.exp(P) / np.expm1(P), P / np.expm1(P))

    def rhs(_, c2):
        return R * (down - up * c2) - (Phi + max(P, 0.0) * R) * c2

    T = np.array([0.1, 1.0, 5.0])
    out = solve_ivp(rhs, (0.0, 5.0), [0.0], method="DOP853", t_eval=T, rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(out.y[0] / A.c2_no_storage(model, P, T, R, Phi) - 1.0)) <= 1e-10


@pytest.mark.parametrize("P", [5.0, 0.1, -0.1, -5.0])
def test_transform_equals_the_rowe_booker_one(P):
    R, Phi = 0.45, 1.0
    p = RoweBookerParameters(H_m=1.0, n=1.0, D_m2_per_year=1.0, va_m_per_year=P, Hf_m=np.inf, c0=1.0,
                             nb=1.0 / R, h_m=1.0, L_m=1.0, vb_m_per_year=Phi / R + max(P, 0.0))
    s = np.array([0.01, 1.0, 3.0 + 4.0j, -0.5 + 20.0j, 500.0])
    assert np.max(np.abs(transform(s, P, max(P, 0.0), R, Phi) / pools(s, p)[1] - 1.0)) <= 1e-12


@pytest.mark.parametrize("model", ["M0", "M1"])
def test_two_contours_agree(model):
    P = np.array([0.001, 0.1, 1.0, -1.0, 10.0, -10.0])[:, None]
    T = np.array([0.3, 1.0, 10.0])[None, :]
    a = c2_exact(model, P, T, 0.45, 1.0, "talbot")
    b = c2_exact(model, P, T, 0.45, 1.0)
    assert np.max(np.abs(a / b - 1.0)) <= 1e-9
    one = laplace.talbot(lambda s: transform(s, P[2, 0] if model == "M0" else 0.0, 1.0, 0.45, 1.0), 1.0)
    assert abs(one / a[2, 1] - 1.0) <= 1e-12


@pytest.mark.parametrize("R,Phi", PAIRS)
def test_late_time_is_the_steady_state(R, Phi):
    T = 200.0 / min(1.0, R + Phi)
    P = np.array([50.0, 1.0, 0.01, -0.01, -1.0, -50.0])
    assert np.max(np.abs(c2_exact("M0", P, T, R, Phi) / A.steady_c2_full(P, R, Phi) - 1.0)) <= 1e-8
    assert np.max(np.abs(c2_exact("M1", P, T, R, Phi) / A.steady_c2_diffusive(P, R, Phi) - 1.0)) <= 1e-8


def test_finite_volume_column_approaches_the_exact_solution():
    n, b, d, R, Phi = 0.45, 5.0, 8.64e-5, 0.45, 1.0
    P = np.array([0.5, -0.5])
    T = np.logspace(-3.0, 0.0, 31)     # the first output is early: the start-up steps end there (as T6)
    td, water = b * b / d, np.full(2, n * b / R)
    errors = []
    for steps, layers in ((10, 50), (20, 100)):
        out = column_problem("M0", P * n * d / b, n, b, d, water, Phi * water / td, T * td, steps, layers)
        c2 = out["lower_mass_g_per_m2"][-1] / water
        errors.append(np.max(np.abs(c2 / c2_exact("M0", P, 1.0, R, Phi) - 1.0)))
    assert errors[0] <= 5e-3 and errors[1] <= 0.6 * errors[0]
