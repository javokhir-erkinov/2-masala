"""Tests of the Laplace-domain reference solutions."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import erfc

from aquisalt.aquitard_column import steady_flux
from aquisalt.reference import aquitard, fracture_matrix, laplace, liu_yeh_yeh, rowe_booker


def _pairs(s):
    return np.stack((1.0 / (s + 1.0), np.exp(-np.sqrt(s)) / s), axis=1)


@pytest.mark.parametrize("method", ["talbot", "dehoog", "euler"])
@pytest.mark.parametrize("t", [0.01, 1.0, 100.0])
def test_inversions_reproduce_known_pairs(method: str, t: float) -> None:
    exact = np.array([math.exp(-t), erfc(1.0 / (2.0 * math.sqrt(t)))])
    value = laplace.invert(_pairs, [t], method)[0]
    assert np.max(np.abs(value - exact)) < 1e-9


def test_dehoog_returns_zero_for_vanishing_transform() -> None:
    value = laplace.dehoog(lambda s: np.zeros((s.size, 1), dtype=complex), 3.0)
    assert value[0] == 0.0


def test_column_flux_tends_to_steady_flux() -> None:
    n, E, q, b = 0.45, 4e-5, 2e-5, 5.0
    s = np.array([1e-14 + 0j])
    a11, a12, _, _ = aquitard.flux_coefficients(s, n, E, q, b)
    peclet = q * b / E
    assert abs((a11[0] * 1.0 + a12[0] * 0.25).real - steady_flux(q, 1.0, 0.25, peclet)) < 1e-9 * q


def test_rowe_booker_reduces_to_erfc() -> None:
    p = rowe_booker.RoweBookerParameters(2.0, 0.4, 0.01, 0.0, math.inf, 1.0, 0.3, 1.0, 200.0, 0.0)
    z = np.array([0.05, 0.2, 0.4])
    for t in (1.0, 10.0):
        value = laplace.dehoog(lambda s: rowe_booker.profile_transform(s, z, p), t)
        assert np.max(np.abs(value - erfc(z / (2.0 * math.sqrt(0.01 * t))))) < 1e-10


def test_liu_reduces_to_tang_without_aquitard_advection() -> None:
    day = 86400.0
    p = liu_yeh_yeh.LiuParameters(
        4.0, 0.36, 0.36, 50.0, 1.16e-6 * day, 1.16e-7 * day, 0.0,
        (0.1 * 1.16e-6 + 1.57e-9) * day, (0.1 * 1.16e-7 + 1.57e-9) * day, 0.74 * 1.57e-9 * day,
    )
    x = np.array([1.0, 5.0])
    for t in (10.0, 1000.0):
        general = laplace.dehoog(lambda s: liu_yeh_yeh.transform(s, x, p), t)
        tang = laplace.dehoog(
            lambda s: liu_yeh_yeh.tang_1981_transform(
                s, x, p.v1_m_per_day, p.D1_m2_per_day, p.theta, p.b_m, p.theta_a, p.Da_m2_per_day
            ),
            t,
        )
        assert np.max(np.abs(general[0] - tang)) < 1e-10
        assert np.max(np.abs(general[1])) < 1e-12


def test_finite_matrix_equals_tang_for_thick_matrix() -> None:
    args = (0.1, 0.0101, 0.36, 0.015, 0.36, 1e-4)
    x = np.array([1.0])
    thick = laplace.dehoog(lambda s: fracture_matrix.transform(s, x, *args, 100.0), 20.0)
    tang = laplace.dehoog(lambda s: liu_yeh_yeh.tang_1981_transform(s, x, *args), 20.0)
    assert abs(thick[0] - tang[0]) < 1e-10
