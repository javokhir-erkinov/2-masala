"""Series 17: tests of the recomputed values (configs/t17_audit_checks.json)."""

import numpy as np
import pytest

from experiments import t14d_criterion as D
from experiments._common import load
from experiments.t17_first_violation import sweep
from experiments.t17_growth_sign import determinant, quadratic_rate, scanned_rate
from experiments.t17_overshoot_limit import column_point, decaying_part, exact_errors, limit_concentrations, limit_error

SETTINGS = load("t17_audit_checks.json")
CONFIRM = load(SETTINGS["criterion_config"])
LIMIT, CHECK = SETTINGS["overshoot_limit"], SETTINGS["tests"]


@pytest.mark.parametrize("level", LIMIT["levels"])
def test_limit_formula_has_no_overshoot_for_u_s_1(level):
    x, y = np.geomspace(1e-3, 1e4, 200)[:, None], np.geomspace(1e-5, 1e3, 200)[None, :]
    error = limit_error(np.log1p(level), 1.0, x, y)
    assert error.max() <= level + CHECK["u_s_1_rounding"]
    assert limit_error(np.log1p(level), 0.7, x, y).max() > level + 1e-5


def test_division_points_of_the_limit_formula():
    """a -> y: the value and its two sides agree; far from it the plain quotient is reproduced."""
    a = np.array([0.3, 1.7, 7.5])
    np.testing.assert_allclose(decaying_part(a, a), a * np.exp(-a), rtol=1e-15)
    for d in (1e-12, 1e-8, 0.99e-6, 1.01e-6, -1.01e-6, -1e-8):
        np.testing.assert_allclose(decaying_part(a, a + d), a * np.exp(-a) * (1.0 - d / 2.0), rtol=1e-12)
    y = np.array([1.0, 0.2, 3.0])
    np.testing.assert_allclose(decaying_part(a, y), a * (np.exp(-y) - np.exp(-a)) / (a - y), rtol=1e-13)


@pytest.mark.parametrize("level", LIMIT["levels"])
def test_limit_formula_against_the_exact_solution(level):
    e, R = LIMIT["exact"], CHECK["limit_formula"]["R"]
    x, y, Pe = e["R"] * e["tau_of_x_y"], e["Phi1"] * e["tau_of_x_y"], float(np.log1p(level))
    diffusive, full = limit_concentrations(Pe, e["u_s"], x, y)
    exact = exact_errors(CONFIRM, column_point(Pe, x / R, R, y * R / x, e["gamma"], e["u_s"]))
    tolerance = CHECK["limit_formula"]["max_relative_difference"]
    assert abs(full / exact["u2_M0"] - 1.0) < tolerance
    for model in SETTINGS["models"]:
        assert abs(diffusive / (exact["u2_M0"] * (1.0 + exact[model])) - 1.0) < tolerance


def test_first_violation_lies_between_1195_and_12():
    q = SETTINGS["first_violation"]
    below, above = sweep(SETTINGS, CONFIRM, D.settings_of(CONFIRM), q["point"], [CHECK["first_violation"]["below"], CHECK["first_violation"]["above"]], q["level"])
    assert below["M2"] < q["level"] < above["M2"]
    assert max(below["estimate"], above["estimate"]) < q["level"]
    assert above["violated"] == {"M1": False, "M2": True} and not any(below["violated"].values())


def test_slowest_rates():
    """The rate of M2 is a zero of its determinant; without R1 the source rate Phi1 is common to both models."""
    q = SETTINGS["growth"]
    v = tuple(q["combinations"][0][k] for k in ("P", "R", "Phi", "R1", "Phi1"))
    slow = quadratic_rate(*v)
    assert abs(float(determinant("M2", slow, *v))) < 1e-14
    assert scanned_rate(q, "M0", *v) < slow
    free = (0.0, 1.0, 1.0, 0.0, 0.1)
    assert scanned_rate(q, "M0", *free) == pytest.approx(0.1, abs=1e-13) and quadratic_rate(*free) == pytest.approx(0.1, abs=1e-15)
