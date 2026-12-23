"""Optional density correction of the leakage (flow.density_leakage).

6a expression (aquifer_columns = false) and the 6b hydrostatic aquifer-column expression (default)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from aquisalt.coupling import run_coupled
from aquisalt.flow import FlowModel
from aquisalt.params import load_config
from aquisalt.salt_checks import CONFIGS

DENSITY_ON = {"enabled": True, "epsilon": 7.143e-4, "viscosity": False, "xi": 1.556e-3, "c_mean": "aquifers",
              "aquifer_columns": False}
COLUMNS_ON = {"enabled": True, "epsilon": 7.143e-4, "viscosity": False, "xi": 1.556e-3, "lower_head_elevation": "mid"}
EPS = 7.143e-4


def _with_density(config: dict, settings: dict) -> dict:
    result = copy.deepcopy(config)
    result.setdefault("flow", {})["density_leakage"] = dict(settings)
    return result


def test_disabled_option_is_bitwise_identical() -> None:
    config = load_config(CONFIGS / "salt_constant.json")
    config["time"]["output_days"] = [20.0]
    reference = run_coupled(config)
    off = run_coupled(_with_density(config, {**DENSITY_ON, "enabled": False}))
    for a, b in zip(reference["outputs"], off["outputs"]):
        for key in ("h_m", "H_m", "c1_g_per_l", "c2_g_per_l"):
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


@pytest.mark.parametrize("settings", [{**DENSITY_ON, "c_mean": "aquifers"}, {**DENSITY_ON, "c_mean": "aquitard"}, COLUMNS_ON],
                         ids=["6a_aquifers", "6a_aquitard", "6b_columns"])
def test_uniform_concentration_stays_uniform_with_density(settings: dict) -> None:
    # c = 2 g/l everywhere, wells on, no evaporation: the density term changes q_L but
    # the concentration must stay 2 g/l and both balances must close.
    config = load_config(CONFIGS / "salt_constant.json")
    config["time"]["output_days"] = [20.0]
    result = run_coupled(_with_density(config, settings))
    for output in result["outputs"]:
        for key in ("c1_g_per_l", "c2_g_per_l"):
            assert np.max(np.abs(np.asarray(output[key]) - 2.0)) <= 1e-12
    for step in result["steps"]:
        assert step["water_cell_consistency_residual"] < 1e-12
        assert step["water_relative_balance_residual"] < 1e-9
        assert abs(step["salt_balance"]["relative_residual"]) < 1e-10


def test_density_changes_the_leakage() -> None:
    config = load_config(CONFIGS / "salt_constant.json")
    config["time"]["output_days"] = [5.0]
    off = run_coupled(config)
    on = run_coupled(_with_density(config, DENSITY_ON))
    assert not np.array_equal(np.asarray(off["outputs"][-1]["H_m"]), np.asarray(on["outputs"][-1]["H_m"]))


@pytest.mark.parametrize("viscosity", [False, True])
def test_equal_heads_give_hand_computed_downward_leakage(viscosity: bool) -> None:
    config = _with_density(load_config(CONFIGS / "salt_constant.json"), {**DENSITY_ON, "viscosity": viscosity})
    model = FlowModel(config)
    c1, c2 = 10.0, 2.0
    model.density_c_mean = np.full(model.grid.shape, 0.5 * (c1 + c2))
    heads = np.full(model.grid.shape, 20.0)
    qL = model.leakage(heads, heads)
    delta = 1.0 - 1.556e-3 * 6.0 if viscosity else 1.0
    expected = delta * 0.001 * 7.143e-4 * 6.0  # delta K' epsilon c_mean, m/day
    assert np.all(qL > 0)
    assert np.allclose(qL, expected, rtol=1e-15, atol=0.0)


def test_enabled_without_concentration_stops() -> None:
    model = FlowModel(_with_density(load_config(CONFIGS / "salt_constant.json"), DENSITY_ON))
    with pytest.raises(RuntimeError):
        model.leakage_coefficients()


def _columns_model(settings: dict, c1: float, cprime: float, c2: float) -> FlowModel:
    model = FlowModel(_with_density(load_config(CONFIGS / "salt_constant.json"), settings))
    shape = model.grid.shape
    model.density_columns = {"c1": np.full(shape, c1), "c2": np.full(shape, c2), "cprime_mean": np.full(shape, cprime)}
    return model


def test_columns_is_the_default() -> None:
    settings = {k: v for k, v in COLUMNS_ON.items()}
    assert _columns_model(settings, 1.0, 1.0, 1.0).aquifer_columns
    assert not FlowModel(_with_density(load_config(CONFIGS / "salt_constant.json"), DENSITY_ON)).aquifer_columns


@pytest.mark.parametrize("where", ["top", "mid", "bottom"])
def test_columns_hydrostatic_equilibrium_gives_no_leakage(where: str) -> None:
    # hydrostatic column, water table h, c1 = 20, c' = 10, c2 = 0.5 g/l: H is the freshwater head
    # at z_H of the lower horizon (hand computation); the leakage must vanish.
    c1, cprime, c2 = 20.0, 10.0, 0.5
    model = _columns_model({**COLUMNS_ON, "lower_head_elevation": where}, c1, cprime, c2)
    z1, bprime, b2 = 0.0, 5.0, 20.0  # salt_constant.json
    drop = {"top": 0.0, "mid": 0.5 * b2, "bottom": b2}[where]
    h = np.full(model.grid.shape, 20.0)
    H = h + EPS * (c1 * (h - z1) + cprime * bprime + c2 * drop)
    qL = model.leakage(h, H)
    assert np.max(np.abs(qL)) <= 1e-12
    # the 6a expression is not zero for the same heads
    legacy = FlowModel(_with_density(load_config(CONFIGS / "salt_constant.json"), DENSITY_ON))
    legacy.density_c_mean = np.full(model.grid.shape, 0.5 * (c1 + c2))
    assert np.min(np.abs(legacy.leakage(h, H))) > 1e-5


@pytest.mark.parametrize("viscosity", [False, True])
def test_columns_hand_computed_leakage(viscosity: bool) -> None:
    c1, cprime, c2 = 12.0, 3.0, 0.5
    model = _columns_model({**COLUMNS_ON, "viscosity": viscosity}, c1, cprime, c2)
    h = np.linspace(19.0, 21.0, model.grid.size).reshape(model.grid.shape)
    H = np.full(model.grid.shape, 20.2)
    delta = 1.0 - 1.556e-3 * cprime if viscosity else 1.0
    expected = delta * 0.001 / 5.0 * (h - H + EPS * (c1 * (h - 0.0) + cprime * 5.0 + c2 * 10.0))
    assert np.allclose(model.leakage(h, H), expected, rtol=1e-14, atol=1e-20)
    # density_head replaces h only in c1 (h - z1)
    other = h + 0.3
    expected_other = expected + delta * 0.001 / 5.0 * EPS * c1 * 0.3
    assert np.allclose(model.leakage(h, H, density_head=other), expected_other, rtol=1e-14, atol=1e-20)


def test_columns_bad_elevation_stops() -> None:
    with pytest.raises(ValueError):
        FlowModel(_with_density(load_config(CONFIGS / "salt_constant.json"), {**COLUMNS_ON, "lower_head_elevation": "centre"}))


def test_columns_needs_concentrations() -> None:
    model = FlowModel(_with_density(load_config(CONFIGS / "salt_constant.json"), COLUMNS_ON))
    with pytest.raises(RuntimeError):
        model.leakage_coefficients(np.full(model.grid.shape, 20.0))
