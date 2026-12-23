"""Reduced aquitard exchange models (aquisalt.reduced)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from aquisalt.coupling import run_coupled
from aquisalt.params import load_config
from aquisalt.reduced import REDUCED_MODELS, column_problem, run_reduced
from aquisalt.salt_checks import CONFIGS


def _config(t_min: float = 1000.0) -> dict:
    config = copy.deepcopy(load_config(CONFIGS / "salt_t13.json"))
    config["time"]["output_days"] = [5.0]
    config["transport"]["t_min_report_days"] = t_min
    return config


def test_M0_equals_package_solver() -> None:
    config = _config()
    package = run_coupled(config)
    reduced = run_reduced(config, "M0")
    for key in ("c1_g_per_l", "c2_g_per_l", "J_bottom_g_per_m2_day"):
        assert np.array_equal(np.asarray(package["outputs"][-1][key]), reduced["outputs"][-1][key])


def test_M3_equal_is_M2_and_reduced_models_conserve_mass() -> None:
    config = _config()
    runs = {model: run_reduced(config, model) for model in ("M1", "M2", "M2a", "M3_equal")}
    assert np.array_equal(runs["M2"]["outputs"][-1]["c2_g_per_l"], runs["M3_equal"]["outputs"][-1]["c2_g_per_l"])
    for run in runs.values():
        for step in run["steps"]:
            assert abs(step["residual_kg"]) <= 1e-9 * step["total_mass_kg"]


def test_M3_double_loses_balance_and_constant_concentration_stays() -> None:
    config = _config()
    run = run_reduced(config, "M3_double")
    assert abs(run["outputs"][-1]["cumulative"]["residual_kg"]) > 1e-3
    constant = copy.deepcopy(config)
    salt = constant["transport"]
    salt["initial"] = {"c1_g_per_l": 2.0, "c2_g_per_l": 2.0, "cprime_g_per_l": 2.0}
    salt["recharge_concentration_g_per_l"] = 2.0
    salt["injection_concentration_g_per_l"] = 2.0
    salt["boundary_inflow_concentration_g_per_l"] = {"upper": 2.0, "lower": 2.0}
    # Evaporation removes water only and raises c1 in every model; switch it off.
    constant["forcing"]["evaporation"]["E0_m_per_day"] = 0.0
    full = run_reduced(constant, "M0")["outputs"][-1]
    for key in ("c1_g_per_l", "c2_g_per_l"):
        assert np.max(np.abs(full[key] - 2.0)) < 1e-12
    # Diffusive-only exchange: the leakage water carries no salt, so c = 2 is not kept
    # where q_L != 0 (the size is reported by T5).
    reduced = run_reduced(constant, "M3_double")["outputs"][-1]
    assert np.max(np.abs(reduced["c2_g_per_l"] - 2.0)) > 1e-8


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_column_problem_M1_M2_converge_for_small_peclet(sign: float) -> None:
    nprime, bprime, dstar = 0.45, 5.0, 8.64e-5
    td = bprime**2 / dstar
    qL = np.array([sign * 1e-3 * nprime * dstar / bprime])
    times = td * np.array([1e-3, 1.0, 30.0])
    common = dict(nprime=nprime, bprime=bprime, dstar=dstar, lower_water=np.array([nprime * bprime]),
                  through_flow=np.array([nprime * bprime / td]), output_times_day=times, substeps=400, sublayers=40)
    masses = {m: column_problem(m, qL, **common)["lower_mass_g_per_m2"][:, 0] for m in ("M0", "M1", "M2")}
    assert abs(masses["M1"][-1] / masses["M0"][-1] - 1.0) < 1e-3
    assert abs(masses["M2"][-1] / masses["M0"][-1] - 1.0) < 1e-3


def test_models_listed() -> None:
    assert REDUCED_MODELS[0] == "M0"
