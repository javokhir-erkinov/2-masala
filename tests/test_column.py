"""Aquitard column: tridiagonal solve, condensation and the steady analytical profile."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aquisalt.aquitard_column import (
    column_operator,
    condense,
    interface_fluxes,
    refine_profiles,
    required_sublayers,
    thomas_solve,
)
from aquisalt.salt_checks import check_column


def _dense(operator, column: int) -> np.ndarray:
    count = operator.diagonal.shape[1]
    matrix = np.diag(operator.diagonal[column])
    matrix += np.diag(operator.lower[column, 1:], -1)
    matrix += np.diag(operator.upper[column, :-1], 1)
    return matrix


def _operator(qL: np.ndarray, count: int, dt_day: float):
    ones = np.ones_like(qL)
    return column_operator(qL, 0.45 * ones, 5.0 * ones, 0.05 * ones, 8.64e-5 * ones, count, dt_day)


def test_thomas_matches_dense_solve_and_is_m_matrix() -> None:
    qL = np.array([-3e-4, -1e-6, 0.0, 2e-5, 4e-4])
    operator = _operator(qL, 9, 2.5)
    rng = np.random.default_rng(1)
    rhs = rng.random((qL.size, 9))
    solution = thomas_solve(operator.lower, operator.diagonal, operator.upper, rhs)
    for column in range(qL.size):
        dense = _dense(operator, column)
        assert np.allclose(dense @ solution[column], rhs[column], rtol=0, atol=1e-13)
        off = dense - np.diag(np.diag(dense))
        assert np.all(np.diag(dense) > 0) and np.all(off <= 0)
        assert np.all(np.diag(dense) - np.abs(off).sum(axis=1) >= 0)


def test_condensation_coefficients_are_nonnegative_and_consistent() -> None:
    qL = np.array([-3e-4, 0.0, 4e-4])
    previous = np.array([[1.0] * 6, [0.5] * 6, [2.0] * 6])
    operator = _operator(qL, 6, 10.0)
    condensation = condense(operator, previous)
    assert np.all(condensation.a >= 0) and np.all(condensation.b >= 0) and np.all(condensation.g >= 0)
    unit = condense(operator, np.ones_like(previous))
    # A uniform state (c1 = c2 = c'^n = 1) stays uniform: a + b + g = 1.
    assert np.allclose(unit.a + unit.b + unit.g, 1.0, rtol=0, atol=1e-14)
    assert np.all(condensation.top_c2 <= 0) and np.all(condensation.bottom_c1 >= 0)
    c1, c2 = np.array([3.0, 1.0, 0.2]), np.array([0.1, 2.0, 0.7])
    profile = condensation.a * c1[:, None] + condensation.b * c2[:, None] + condensation.g
    top, bottom = interface_fluxes(operator, c1, c2, profile)
    assert np.allclose(top, condensation.top_c1 * c1 + condensation.top_c2 * c2 + condensation.top_constant)
    assert np.allclose(
        bottom, condensation.bottom_c1 * c1 + condensation.bottom_c2 * c2 + condensation.bottom_constant
    )
    # Column mass change equals J+ - J- (per unit area, one step).
    storage = (operator.storage[:, None] * (profile - previous)).sum(axis=1)
    assert np.allclose(storage, top - bottom, rtol=0, atol=1e-15)


def test_sublayer_rule_and_refinement_preserve_mass() -> None:
    ones = np.ones(2)
    count, peclet = required_sublayers(
        np.array([4.32e-4, 1e-6]), 0.45 * ones, 5.0 * ones, 0.01 * ones, 8.64e-5 * ones, 8
    )
    assert peclet == pytest.approx(50.0, rel=1e-12)
    assert count == 13
    profiles = np.array([[1.0, 0.5, 0.2], [0.0, 3.0, 1.0]])
    refined = refine_profiles(profiles, 12)
    assert refined.shape == (2, 12)
    assert np.allclose(refined.mean(axis=1), profiles.mean(axis=1), rtol=0, atol=1e-15)


@pytest.fixture(scope="module")
def column_result():
    return check_column()


def test_steady_column_converges_first_order(column_result) -> None:
    for case in column_result["cases"]:
        assert case["computed_peclet_prime"] == pytest.approx(case["peclet_prime"], rel=1e-12)
        rows = [r for r in case["rows"] if r["M"] in column_result["settings"]["sublayer_counts"]]
        finest = rows[-1]
        # Steady state: the same flux leaves the column bottom (rounding of M = 512 solve).
        assert abs(finest["J_top_relative_error"] - finest["J_bottom_relative_error"]) <= 1e-10
        if case["peclet_prime"] <= 10.0:
            assert 0.9 <= finest["order_J_top"] <= 1.1
        # Upwind profile error is first order at the finest pair.
        assert 0.85 <= finest["order_profile"] <= 1.1


def test_peclet_50_rule_flux_error(column_result) -> None:
    case = next(c for c in column_result["cases"] if c["peclet_prime"] == 50.0)
    rule = next(r for r in case["rows"] if r["is_rule_M"])
    assert rule["M"] == math.ceil(50.0 / 4.0)
    assert abs(rule["J_top_relative_error"]) < 1e-6


# ----------------------------------------------------------- aquitard schemes
from aquisalt.aquitard_column import AQUITARD_SCHEMES, bernoulli, interface_coefficients, steady_flux


def test_upwind_default_is_unchanged() -> None:
    qL = np.array([-3e-4, 0.0, 2e-5, 4e-4])
    default = _operator(qL, 7, 3.0)
    ones = np.ones_like(qL)
    explicit = column_operator(
        qL, 0.45 * ones, 5.0 * ones, 0.05 * ones, 8.64e-5 * ones, 7, 3.0, scheme="upwind"
    )
    for name in ("lower", "diagonal", "upper", "top_forward", "top_backward"):
        assert np.array_equal(getattr(default, name), getattr(explicit, name))


def test_bernoulli_is_stable() -> None:
    x = np.array([-800.0, -50.0, -1e-12, 0.0, 1e-12, 50.0, 800.0])
    values = bernoulli(x)
    assert np.all(np.isfinite(values)) and np.all(values >= 0)
    assert values[3] == 1.0
    assert values[2] == pytest.approx(1.0, abs=1e-12) and values[4] == pytest.approx(1.0, abs=1e-12)
    assert values[1] == pytest.approx(50.0, rel=1e-15) and values[-1] == 0.0


@pytest.mark.parametrize("scheme", AQUITARD_SCHEMES)
def test_link_coefficients_nonnegative_and_column_conservative(scheme: str) -> None:
    qL = np.array([-5e-3, -3e-4, -1e-7, 0.0, 1e-7, 2e-5, 4e-4, 5e-3])
    product = 0.05 * np.abs(qL) + 0.45 * 8.64e-5
    forward, backward = interface_coefficients(qL, product, np.full_like(qL, 0.3), scheme)
    assert np.all(forward >= 0) and np.all(backward >= 0)
    # F - B = q: a uniform concentration is carried by advection only.
    assert np.allclose(forward - backward, qL, rtol=0, atol=1e-15)
    ones = np.ones_like(qL)
    operator = column_operator(qL, 0.45 * ones, 5.0 * ones, 0.05 * ones, 8.64e-5 * ones, 9, 10.0, scheme)
    previous = np.linspace(0.0, 2.0, 9)[None, :].repeat(qL.size, axis=0)
    condensation = condense(operator, previous)
    assert np.all(condensation.a >= 0) and np.all(condensation.b >= 0) and np.all(condensation.g >= 0)
    assert np.all(condensation.top_c2 <= 0) and np.all(condensation.bottom_c1 >= 0)
    c1, c2 = np.full(qL.size, 3.0), np.full(qL.size, 0.5)
    profile = condensation.a * c1[:, None] + condensation.b * c2[:, None] + condensation.g
    top, bottom = interface_fluxes(operator, c1, c2, profile)
    storage = (operator.storage[:, None] * (profile - previous)).sum(axis=1)
    assert np.allclose(storage, top - bottom, rtol=0, atol=1e-14)
    unit = condense(operator, np.ones_like(previous))
    assert np.allclose(unit.a + unit.b + unit.g, 1.0, rtol=0, atol=1e-13)


def test_exponential_steady_flux_is_exact_for_any_m() -> None:
    for peclet in (0.1, 1.0, 10.0, 50.0):
        qL = peclet * 0.45 * 8.64e-5 / (5.0 - peclet * 0.01)
        exact = steady_flux(qL, 1.0, 0.0, peclet)
        for count in (1, 2, 5, 13):
            ones = np.ones(1)
            operator = column_operator(
                qL * ones, 0.45 * ones, 5.0 * ones, 0.01 * ones, 8.64e-5 * ones, count, math.inf, "exponential"
            )
            rhs = np.zeros((1, count))
            rhs[0, 0] += operator.top_forward[0]
            profile = thomas_solve(operator.lower, operator.diagonal, operator.upper, rhs)
            top, _ = interface_fluxes(operator, ones, 0.0 * ones, profile)
            assert abs(top[0] - exact) <= 1e-12 * exact
