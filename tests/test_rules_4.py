"""Default aquitard scheme, automatic M rule, well on a cell face."""

from __future__ import annotations

import copy
import math

import pytest

from aquisalt.coupling import run_coupled
from aquisalt.grid import Grid
from aquisalt.params import load_config
from aquisalt.salt_checks import CONFIGS
from aquisalt.transport import DEFAULT_AQUITARD_SCHEME, TransportModel, initial_sublayer_rule

import numpy as np


def _t13() -> dict:
    config = load_config(CONFIGS / "salt_t13.json")
    assert "aquitard_scheme" not in config["transport"]
    return config


def test_default_scheme_is_exponential() -> None:
    config = _t13()
    model = TransportModel(config, Grid.from_config(config))
    assert DEFAULT_AQUITARD_SCHEME == "exponential"
    assert model.aquitard_scheme == "exponential"


def test_upwind_warns_and_skips_time_term() -> None:
    config = _t13()
    config["transport"]["aquitard_scheme"] = "upwind"
    with pytest.warns(UserWarning, match="comparison"):
        model = TransportModel(config, Grid.from_config(config))
    assert model.rule["time_term_applied"] is False
    assert model.sublayers == config["transport"]["aquitard"]["M_min"]


def test_time_term_and_report() -> None:
    config = _t13()
    config["transport"]["t_min_report_days"] = 1000.0
    model = TransportModel(config, Grid.from_config(config))
    t_d = 5.0**2 / 8.64e-5
    expected = math.ceil(3.2 / math.sqrt(1000.0 / t_d))
    assert model.rule["t_d_day"] == pytest.approx(t_d, rel=1e-12)
    assert model.sublayers == max(8, expected) == 55
    report = model.sublayer_report()
    assert report["M_used"] == 55 and report["determined_by"] == ["time"]


def test_peclet_only_rule_keeps_M_min() -> None:
    config = _t13()
    config["transport"]["aquitard"]["M_rule"] = "peclet_only"
    model = TransportModel(config, Grid.from_config(config))
    assert model.sublayers == 8 and model.rule["time_term_applied"] is False


def test_initial_rule_without_diffusion() -> None:
    rule = initial_sublayer_rule(4, "auto", "exponential", 10.0, np.array([5.0]), np.array([0.0]))
    assert rule["M_initial"] == 4 and rule["M_time_term"] is None


def test_coupled_result_records_rule() -> None:
    config = _t13()
    config["transport"]["t_min_report_days"] = 1000.0
    result = run_coupled(config)
    rule = result["aquitard_M_rule"]
    assert result["aquitard_scheme"] == "exponential" and result["aquitard_scheme_role"] == "standard"
    assert rule["M_used"] == result["aquitard_sublayers"] >= 55
    assert rule["determined_by"]


def test_well_on_cell_face_raises() -> None:
    config = load_config(CONFIGS / "base_2000m_40x40.json")
    grid = Grid.from_config(config)
    with pytest.raises(ValueError, match="cell face"):
        grid.well_cell(1000.0, 1000.0)
    assert grid.well_cell(1025.0, 975.0) == (19, 20)


def test_base_grid_centres_the_well() -> None:
    config = load_config(CONFIGS / "base.json")
    grid = Grid.from_config(config)
    well = config["forcing"]["wells"][0]
    j, i = grid.well_cell(well["x_m"], well["y_m"])
    assert grid.x_centres_m[i] == well["x_m"] and grid.y_centres_m[j] == well["y_m"]
    assert grid.shape[0] % 2 == 1 and grid.shape[1] % 2 == 1


def test_face_well_stops_the_run() -> None:
    config = copy.deepcopy(load_config(CONFIGS / "base.json"))
    config["forcing"]["wells"][0]["x_m"] = 990.0  # face between centres 967.5 and 1012.5
    from aquisalt.flow import FlowModel

    with pytest.raises(ValueError, match="cell face"):
        FlowModel(config)
