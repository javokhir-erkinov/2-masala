"""Steady error of the two-reservoir column against the transient solution, limits and the supremum."""

from __future__ import annotations

import numpy as np
import pytest

from aquisalt import asymptotics as A
from aquisalt import column_two_reservoir as W
from experiments import t14c_criteria as C
from experiments._common import load
from experiments.t14c_steady import steady_points

SETTINGS = load("t14c_criterion.json")


def test_steady_error_equals_transient_solution():
    x, decay = steady_points(SETTINGS)
    q = SETTINGS["steady"]["check"]
    keep = decay >= q["decay_min"]
    assert keep.sum() >= 200
    v = {k: a[keep] for k, a in x.items()}
    sigma = v["gamma"] + v["u_s"] * (1.0 - v["gamma"])
    a = (v["P"], q["T"], v["R"], v["Phi"], v["R1"], v["Phi1"], v["gamma"], sigma)
    base = W.lower_concentration("M0", *a)
    closed = 1.0 + W.steady_error_two_reservoir(v["P"], v["R"], v["Phi"], v["R1"], v["Phi1"], v["gamma"], v["u_s"])
    for model in ("M1", "M2"):
        assert np.abs(W.lower_concentration(model, *a) / base / closed - 1.0).max() < q["limit"]


@pytest.mark.parametrize("gamma", [0.0, 0.1, 0.5])
def test_constant_source_limit(gamma):
    P = np.array([-0.1, -0.02, -1e-3, 1e-3, 0.02, 0.1])[:, None]
    phi = np.array([0.0, 1e-3, 0.1, 1.0, 50.0])[None, :]
    g = gamma / (1.0 - gamma)
    expected = (1.0 - P * g) * (1.0 + A.steady_error(P, 1.0, phi)) - 1.0
    for R1, Phi1 in ((0.0, 0.0), (0.0, 1.0), (1e-13, 1.0)):
        np.testing.assert_allclose(W.steady_error_two_reservoir(P, 1.0, phi, R1, Phi1, gamma, 1.0), expected, rtol=0, atol=1e-11)


def test_background_factor_upward():
    Pe, R1, Phi1, gamma, sigma = 0.03, 0.2, 0.05, 0.3, 0.7
    u_s = C.excess_share(gamma, sigma)
    zero, full = (1.0 + W.steady_error_two_reservoir(-Pe, 0.5, 0.2, R1, Phi1, g, u_s) for g in (0.0, gamma))
    factor = 1.0 + Pe * gamma / (sigma - gamma) * (1.0 + R1 * Pe / Phi1)
    assert full / zero == pytest.approx(factor, rel=1e-13)


def test_supremum_is_not_exceeded_and_is_approached():
    rng = np.random.default_rng(5)
    n = 400
    P = 10.0 ** rng.uniform(-3, -1, n) * np.where(rng.random(n) < 0.5, 1.0, -1.0)
    gamma, u_s = 0.5 * rng.random(n), 0.1 + rng.random(n)
    R1, Phi1 = 10.0 ** rng.uniform(-3, 0, n), 10.0 ** rng.uniform(-3, 2, n)
    phi = np.concatenate(([0.0], np.logspace(-8, 10, 400)))
    e = np.abs(W.steady_error_two_reservoir(P[:, None], 1.0, phi[None, :], R1[:, None], Phi1[:, None], gamma[:, None], u_s[:, None]))
    closed = np.maximum(*W.steady_supremum(P, gamma, u_s, R1, Phi1))
    assert np.all(e.max(axis=1) <= closed * (1.0 + 1e-10) + 1e-14)
    np.testing.assert_allclose(e.max(axis=1), closed, rtol=1e-6)


def test_edge_cases_of_the_supremum():
    top = lambda *a: float(np.maximum(*W.steady_supremum(*a)))  # noqa: E731
    assert top(0.0, 0.5, 0.2, 0.1, 0.0) == 0.0
    assert top(0.02, 0.1, 1.0, 0.1, 0.0) == pytest.approx(0.0, abs=1e-15)
    assert np.isinf(top(-0.02, 0.1, 1.0, 0.1, 0.0))
    assert top(-0.02, 0.1, 1.0, 0.0, 0.0) == pytest.approx(np.expm1(0.02) * (1 + 0.02 / 9) + 0.02 / 9, rel=1e-12)


def test_linear_parts_reproduce_direct_solution():
    rng = np.random.default_rng(6)
    n = 300
    a = (0.04 * (2 * rng.random(n) - 1), 10 ** rng.uniform(0.7, 3, n), 10 ** rng.uniform(-3, 1, n), 10 ** rng.uniform(-3, 2, n), 10 ** rng.uniform(-3, 0, n), 10 ** rng.uniform(-5, 2, n))
    gamma, sigma = 0.5 * rng.random(n), 2 * rng.random(n)
    for model in ("M0", "M1", "M2"):
        direct = W.lower_concentration(model, *a, gamma, sigma)
        np.testing.assert_allclose(C.combine(C.parts(model, *a), gamma, sigma), direct, rtol=1e-9, atol=1e-11)


def test_criteria_by_hand():
    P, T, R1, Phi1, gamma, sigma = -0.01, 50.0, 0.02, 0.1, 0.1, 1.0
    e = C.estimates(SETTINGS, P, T, R1, Phi1, gamma, sigma)
    share = 1.0 - R1 * (1.01 * 10.0 + 1.0 / 3.0)
    assert share == pytest.approx(float(C.lower_share(0.01, T, R1, Phi1, 1.0)))
    top = float(np.maximum(*W.steady_supremum(P, gamma, 1.0, R1, Phi1)))
    assert float(e["C0.7"]) == pytest.approx(top + 0.31 / T + R1 / 5.0 / share)
    assert np.isinf(e["C0.8"]) == (share < 0.8)
    assert float(e["C0"]) == pytest.approx(float(e["Caud"]))
    assert np.isinf(C.estimates(SETTINGS, P, 4.9, R1, Phi1, gamma, sigma)["C0"])


def test_supremum_closed_form_at_no_flushing_of_the_lower_layer():
    """Up: exp(Pe') [1 + Pe' g/u_s (1 + R1 Pe'/Phi1)] - 1; down: Phi1 Pe' (1 + g/u_s)/[Phi1 (1 + Pe') + R1 Pe'] (K >= 0)."""
    rng = np.random.default_rng(7)
    n = 500
    Pe, gamma, u_s = 10.0 ** rng.uniform(-3, -1, n), 0.5 * rng.random(n), 0.15 + rng.random(n)
    R1, Phi1 = 10.0 ** rng.uniform(-3, 0, n), 10.0 ** rng.uniform(-3, 2, n)
    g = gamma / (1.0 - gamma)
    up = np.exp(Pe) * (1.0 + Pe * g / u_s * (1.0 + R1 * Pe / Phi1)) - 1.0
    down = Phi1 * Pe * (1.0 + g / u_s) / (Phi1 * (1.0 + Pe) + R1 * Pe)
    np.testing.assert_allclose(np.maximum(*W.steady_supremum(-Pe, gamma, u_s, R1, Phi1)), up, rtol=1e-10)
    np.testing.assert_allclose(np.maximum(*W.steady_supremum(Pe, gamma, u_s, R1, Phi1)), down, rtol=1e-10)
