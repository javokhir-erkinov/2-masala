"""Series 14d: the criterion Df is the one of series 14c, and the domain only removes points."""

from __future__ import annotations

import numpy as np
import pytest

from aquisalt import column_two_reservoir as W
from experiments import t14c_criteria as C
from experiments import t14d_criterion as D
from experiments._common import load
from experiments.t14d_2d import output_days, run_configs
from experiments.t14d_factorial import grid_axes, overlap, smallest

CONFIRM, SOURCE = load("t14d_confirm.json"), load("t14c_criterion.json")


def points(n: int, top: float) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(14)
    P = 10.0 ** rng.uniform(-3.3, -1.35, n) * np.where(rng.random(n) < 0.5, 1.0, -1.0)
    gamma, u_s = 0.5 * rng.random(n), top * rng.random(n)
    return P, 10.0 ** rng.uniform(0.5, 3.7, n), 10.0 ** rng.uniform(-4, -0.1, n), 10.0 ** rng.uniform(-6, 2, n), gamma, gamma + u_s * (1.0 - gamma)


def test_hashes_of_the_criterion_are_those_of_the_config():
    assert D.check_hashes(CONFIRM)["identical"]


def test_df_equals_series_14c_at_1000_points():
    x = points(1000, 1.5)
    old, new = C.estimates(SOURCE, *x), D.df_estimates(CONFIRM, D.settings_of(CONFIRM), *x, domain=False)
    for f in CONFIRM["criterion"]["shares_f"]:
        np.testing.assert_array_equal(new[f], old[f"D{f:g}"])
    assert any(np.isfinite(v).any() for v in new.values())


def test_df_by_hand():
    """Written out from the definition in t14c_criterion.json."""
    P, T, R1, Phi1, gamma, u_s = -0.01, 60.0, 0.02, 0.1, 0.2, 0.9
    share = u_s - R1 * (1.01 * 10.0 + 1.0 / 3.0)
    x = 0.01 * gamma / (1.0 - gamma) / share
    expected = max(float(np.maximum(*W.steady_supremum(P, gamma, u_s, R1, Phi1))), np.expm1(0.01) * (1.0 + x) + x) + 0.31 / T + R1 / (Phi1 * T) / share
    got = D.df_estimates(CONFIRM, SOURCE, P, T, R1, Phi1, gamma, gamma + u_s * (1.0 - gamma))
    assert float(got[0.5]) == pytest.approx(expected, rel=1e-13)
    assert np.isinf(got[0.8]) == (share < 0.8)


def test_domain_only_removes_points_outside_u_s():
    x = points(1000, 1.5)
    u_s = C.excess_share(x[4], x[5])
    inside, free = D.df_estimates(CONFIRM, SOURCE, *x), D.df_estimates(CONFIRM, SOURCE, *x, domain=False)
    keep = (u_s > 0.0) & (u_s <= 1.0)
    for f in inside:
        np.testing.assert_array_equal(inside[f][keep], free[f][keep])
        assert np.isinf(inside[f][~keep]).all()
    for gamma in CONFIRM["factorial"]["gamma"]:                                        # u_s = 1 stays in the domain after rounding
        assert D.in_domain(CONFIRM, C.excess_share(gamma, gamma + 1.0 * (1.0 - gamma)))


def test_grid_has_no_node_of_series_14c():
    got = overlap(CONFIRM, grid_axes(CONFIRM), SOURCE)
    assert got["common_nodes"] == 0 and {"T", "R_plain"} <= set(got["axes_without_shared_values"])


def test_smallest_margins_keep_the_largest_errors():
    rng = np.random.default_rng(3)
    rows = np.column_stack((rng.integers(0, 5, (50, 9)).astype(float), rng.integers(0, 9, 50) / 10.0))
    got = smallest(rows, 10)
    assert np.array_equal(got[:, -1], np.sort(rows[:, -1])[::-1][:10])
    assert np.array_equal(got, smallest(rows[::-1], 10))


def test_2d_configs_change_only_what_is_written_down():
    settings = load("t14d_2d.json")
    days = output_days(settings["output_days"])
    assert len(days) == 50 and days[0] == 91.25 and days[39] == 3650.0 and days[-1] == 7300.0
    configs = run_configs(settings)
    a, b = configs["thin_b01"], configs["thin_b01_b1x2"]
    assert {k for k in a if a[k] != b[k]} == {"name", "fields"}
    assert {k for k in a["fields"] if a["fields"][k] != b["fields"][k]} == {"z1_m"}
    thickness = [c["initial"]["h_m"] - c["fields"]["z1_m"] for c in (a, b)]
    assert thickness[1] == 2.0 * thickness[0]
