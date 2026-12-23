"""Column problem with a background concentration (series 14a)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from aquisalt import asymptotics as A
from aquisalt import column_background as B
from aquisalt.aquitard_column import bernoulli
from aquisalt.column_exact import c2_exact
from aquisalt.reduced import column_problem, exchange

NPRIME, BPRIME, DSTAR = 0.45, 5.0, 8.64e-5
TD = BPRIME**2 / DSTAR
P = np.array([0.8, -0.8, 0.05, -0.05])
R = np.array([0.45, 0.45, 2.0, 0.12])
PHI = np.array([0.1, 1.0, 0.0, 3.0])


def columns():
    water = NPRIME * BPRIME / R
    return P * NPRIME * DSTAR / BPRIME, water, PHI * water / TD


def solve(model, T, substeps=40, sublayers=100, **kwargs):
    qL, water, through = columns()
    out = column_problem(model, qL, NPRIME, BPRIME, DSTAR, water, through, np.asarray(T) * TD, substeps, sublayers, **kwargs)
    return out["lower_mass_g_per_m2"] / water, out["J_bottom_g_per_m2_day"]


def previous_column_problem(model, T, substeps, sublayers):
    """The loop of column_problem as it was before the two parameters were added."""
    qL, water, through = columns()
    n = qL.size
    nprime, bprime, alpha, dstar = (np.full(n, v) for v in (NPRIME, BPRIME, 0.0, DSTAR))
    times = np.asarray(T) * TD
    outflow = through + np.maximum(qL, 0.0)
    profiles, c2, c1 = np.zeros((n, sublayers)), np.zeros(n), np.ones(n)
    mass, flux = np.zeros((times.size, n)), np.zeros((times.size, n))
    edges = [0.0] + list(np.geomspace(times[0] * 1e-4, times[0], 41))
    plan = [(b - a, None) for a, b in zip(edges[:-1], edges[1:])]
    plan[-1] = (plan[-1][0], 0)
    for i in range(1, times.size):
        length = float(times[i] - times[i - 1])
        plan += [(length / substeps, i if k == substeps - 1 else None) for k in range(substeps)]
    for dt, index in plan:
        c, fluxes = exchange(model, qL, nprime, bprime, alpha, dstar, sublayers, dt, profiles, "exponential")
        diagonal = water / dt + outflow - c.bottom_c2
        c2 = (water / dt * c2 + c.bottom_c1 * c1 + c.bottom_constant) / diagonal
        profiles = c.a * c1[:, None] + c.b * c2[:, None] + c.g
        if index is not None:
            mass[index], flux[index] = water * c2, fluxes(c1, c2, profiles)[1]
    return mass / water, flux


@pytest.mark.parametrize("model", ["M0", "M1", "M2", "M2a"])
def test_zero_background_is_bitwise_unchanged(model):
    T = [0.01, 0.3, 2.0]
    old = previous_column_problem(model, T, 10, 20)
    for kwargs in ({}, {"initial": 0.0, "lateral": 0.0}):
        new = solve(model, T, 10, 20, **kwargs)
        assert np.array_equal(new[0], old[0]) and np.array_equal(new[1], old[1])
    parameters = inspect.signature(column_problem).parameters
    assert parameters["initial"].default == 0.0 and parameters["lateral"].default == 0.0


@pytest.mark.parametrize("gamma", [0.05, 0.2, 0.5])
def test_quasi_steady_relation(gamma):
    T = np.array([0.5, 5.0, 50.0])[:, None]
    ratio = B.u2_quasi_steady(P, T, R, PHI, gamma) / A.c2_no_storage("M2", P, T, R, PHI)
    assert np.max(np.abs(ratio / (1.0 - P * gamma / (1.0 - gamma)) - 1.0)) <= 1e-12


@pytest.mark.parametrize("gamma", [0.1, 0.5])
def test_shift_invariance_of_the_full_model(gamma):
    T = [0.01, 0.3, 2.0]
    clean, flux = solve("M0", T, 10, 20)
    general, flux_g = solve("M0", T, 10, 20, initial=gamma, lateral=gamma)
    assert np.max(np.abs((general - gamma) / (1.0 - gamma) - clean)) <= 1e-12
    advective = P * NPRIME * DSTAR / BPRIME * gamma                              # q_L c_b of the uniform state
    assert np.max(np.abs((flux_g - advective) / (1.0 - gamma) - flux)) <= 1e-12 * np.max(np.abs(flux))


@pytest.mark.parametrize("p", [5.0, 0.3, 1e-3, -1e-3, -0.3, -5.0])
def test_top_flux_limit_is_the_steady_flux(p):
    first, second = B.top_flux_coefficients(1e-12, p)
    assert abs(first - bernoulli(np.array(-p))) <= 1e-9
    assert abs(second - bernoulli(np.array(p))) <= 1e-9


@pytest.mark.parametrize("p", [26.8, 0.5, -0.5, -26.8])
def test_flux_transforms_balance(p):
    """Both fluxes reach the steady flux; absolute accuracy of the inversion, the flux is below 1e-11 at P = -26.8."""
    c2 = A.steady_c2_full(p, 0.45, 1.0)
    end = bernoulli(np.array(-p)) - bernoulli(np.array(p)) * c2
    assert abs(B.top_flux(p, 60.0, 0.45, 1.0) - end) <= 1e-10 * max(1.0, end)
    assert abs(B.bottom_flux(p, 60.0, 0.45, 1.0) - end) <= 1e-10 * max(1.0, end)


def test_background_solution_without_aquitard_advection_against_finite_volumes():
    gamma = 0.3
    T = np.geomspace(1e-3, 5.0, 25)
    general, _ = solve("M1", T, initial=gamma, lateral=gamma)
    exact = B.u2_diffusive_storage(P, 5.0, R, PHI, gamma)
    assert np.max(np.abs((general[-1] - gamma) / (1.0 - gamma) - exact)) <= 2e-3


def test_boundary_responses_build_the_top_flux():
    """Unit c1 and the exact c2 history (piecewise linear) give back J+ of the coupled column."""
    p, r, f = 0.8, 0.45, 1.0
    T = np.linspace(0.0, 1.5, 301)
    c2 = np.concatenate(([0.0], c2_exact("M0", p, T[1:], r, f)))
    ramp = B.boundary_response(p, np.maximum(T[-1] - T[:-1], 1e-12), 2, 2)
    ramp = np.append(ramp, 0.0)
    total = B.boundary_response(p, T[-1], 1, 1) - np.sum(np.diff(c2) * (ramp[:-1] - ramp[1:]) / np.diff(T))
    assert abs(total / B.top_flux(p, T[-1], r, f) - 1.0) <= 1e-5
