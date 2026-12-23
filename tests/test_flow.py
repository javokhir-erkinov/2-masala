"""Focused tests for the aquisalt water-flow implementation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import exp1, k0

from aquisalt.analytical import hantush_jacob_well_function, theis_well_function
from aquisalt.flow import run_simulation
from aquisalt.grid import Grid
from aquisalt.params import load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _config(name: str) -> dict[str, Any]:
    return load_config(CONFIGS / name)


def _head_array(output: dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(output[key], dtype=float)


def test_uniform_steady_state_is_unchanged() -> None:
    result = run_simulation(_config("test_steady.json"), store_fluxes=False)
    final = result["outputs"][-1]
    assert np.max(np.abs(_head_array(final, "h_m") - 20.0)) < 1e-12
    assert np.max(np.abs(_head_array(final, "H_m") - 20.0)) < 1e-12


def test_no_well_near_steady_balance_uses_gross_turnover() -> None:
    """Without wells the balance is scaled by the gross turnover."""
    result = run_simulation(_config("test_nowell_dirichlet.json"), store_fluxes=False)
    for step in result["steps"]:
        balance = step["water_balance"]
        expected = (
            abs(balance["recharge_m3"])
            + abs(balance["evaporation_m3"])
            + balance["boundary_inflow_gross_m3"]
            + balance["boundary_outflow_gross_m3"]
            + abs(balance["delta_V1_m3"])
            + abs(balance["delta_V2_m3"])
        )
        assert balance["gross_turnover_m3"] == pytest.approx(expected, rel=1e-14)
        assert balance["reference_volume_m3"] == balance["gross_turnover_m3"]
        assert balance["relative_residual"] < 1e-10
        assert balance["relative_residual_legacy"] == pytest.approx(
            abs(balance["residual_m3"]) / balance["reference_volume_legacy_m3"], rel=1e-14
        )
        net = balance["boundary_inflow_gross_m3"] - balance["boundary_outflow_gross_m3"]
        assert abs(net - balance["boundary_inflow_m3"]) <= 1e-12 * balance["gross_turnover_m3"]


def test_central_well_drawdown_is_four_axis_symmetric_and_leakage_downward() -> None:
    result = run_simulation(_config("test_symmetry.json"), store_fluxes=False)
    output = result["outputs"][-1]
    H = _head_array(output, "H_m")
    qL = _head_array(output, "qL_m_per_day")
    well = result["wells_mapped"][0]
    row, column = well["row"], well["column"]
    drawdown = 20.0 - H
    assert H[row, column] < 20.0
    assert qL[row, column] > 0.0
    max_drawdown = float(np.max(drawdown))
    for radius in range(1, min(row, column, H.shape[0] - row - 1, H.shape[1] - column - 1) + 1):
        axial = np.array(
            [
                drawdown[row, column + radius],
                drawdown[row, column - radius],
                drawdown[row + radius, column],
                drawdown[row - radius, column],
            ]
        )
        assert float(np.max(np.abs(axial - axial.mean()))) < 1e-10 * max_drawdown


@pytest.mark.parametrize(
    ("u", "beta", "reference"),
    [
        (0.1, 0.5, 1.44219572200653),
        (1.0, 1.0, 0.18547481057184),
        (0.01, 2.0, 0.227787745499067),
    ],
)
def test_hantush_jacob_integral_reference_values(u: float, beta: float, reference: float) -> None:
    assert hantush_jacob_well_function(u, beta) == pytest.approx(reference, rel=1e-12)


def test_hantush_jacob_independent_identities() -> None:
    assert hantush_jacob_well_function(0.1, 0.0) == pytest.approx(exp1(0.1), rel=1e-8)
    assert hantush_jacob_well_function(1e-9, 2.0) == pytest.approx(
        2.0 * k0(2.0), rel=1e-8
    )


def test_symmetric_geometric_grid_and_water_balance() -> None:
    config = _config("test_nonuniform_balance.json")
    grid = Grid.from_config(config)
    for widths in (grid.dx_m, grid.dy_m):
        assert np.allclose(widths, widths[::-1], rtol=0.0, atol=1e-10)
        assert np.count_nonzero(widths == 100.0) >= 20
        assert np.max(widths[1:] / widths[:-1]) <= 1.2 + 1e-12
    result = run_simulation(config, store_fluxes=False)
    assert all(step["relative_balance_residual"] < 1e-10 for step in result["steps"])


def _benchmark(config_name: str, kind: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = _config(config_name)
    result = run_simulation(config, store_fluxes=False)
    well = result["wells_mapped"][0]
    row, column = well["row"], well["column"]
    dx = float(config["domain"]["dx_m"])
    T = float(config["fields"]["T2_m2_per_day"])
    S = float(config["fields"]["S2"])
    Q = float(config["forcing"]["wells"][0]["rate_m3_per_day"])
    if kind == "hantush":
        Kprime = float(config["fields"]["Kprime_m_per_day"])
        bprime = float(config["fields"]["bprime_m"])
        B = math.sqrt(T * bprime / Kprime)
    records: list[dict[str, Any]] = []
    for output in result["outputs"]:
        time_day = float(output["time_day"])
        H = _head_array(output, "H_m")
        for radius_m in (100.0, 200.0, 500.0):
            cells = int(round(radius_m / dx))
            samples = (
                H[row, column + cells],
                H[row, column - cells],
                H[row + cells, column],
                H[row - cells, column],
            )
            numerical = 20.0 - float(np.mean(samples))
            u = radius_m * radius_m * S / (4.0 * T * time_day)
            if kind == "hantush":
                well_function = hantush_jacob_well_function(u, radius_m / B)
            else:
                well_function = theis_well_function(u)
            analytical = Q / (4.0 * math.pi * T) * well_function
            records.append(
                {
                    "r_m": radius_m,
                    "t_day": time_day,
                    "numerical_drawdown_m": numerical,
                    "analytical_drawdown_m": analytical,
                    "abs_err_m": abs(numerical - analytical),
                }
            )
    max_analytical = max(row_data["analytical_drawdown_m"] for row_data in records)
    for row_data in records:
        row_data["rel_err"] = row_data["abs_err_m"] / max_analytical
        row_data["signed_rel_err"] = (
            row_data["numerical_drawdown_m"] - row_data["analytical_drawdown_m"]
        ) / max_analytical
    summary = {
        "configuration": config,
        "metadata": result["metadata"],
        "output_times_day": result["output_times_day"],
        "abs_err_formula": "abs_err = abs(numerical_drawdown - analytical_drawdown), in m",
        "rel_err_formula": "rel_err = abs_err / maximum analytical drawdown across all listed radii and times",
        "signed_rel_err_formula": "signed_rel_err = (numerical_drawdown - analytical_drawdown) / maximum analytical drawdown",
        "max_err_formula": "max_err = maximum abs_err over all listed radii and times, in m",
        "mean_err_formula": "mean_err = arithmetic mean of (numerical_drawdown - analytical_drawdown), signed, in m",
        "mean_abs_err_formula": "mean_abs_err = arithmetic mean of abs_err over all listed radii and times, in m",
        "normalization_max_analytical_drawdown_m": max_analytical,
        "max_err": max(row_data["abs_err_m"] for row_data in records),
        "mean_err": float(
            np.mean(
                [
                    row_data["numerical_drawdown_m"] - row_data["analytical_drawdown_m"]
                    for row_data in records
                ]
            )
        ),
        "mean_abs_err": float(np.mean([row_data["abs_err_m"] for row_data in records])),
        "mean_abs_err_m": float(np.mean([row_data["abs_err_m"] for row_data in records])),
        "max_err_m": max(row_data["abs_err_m"] for row_data in records),
        "mean_signed_err_m": float(
            np.mean(
                [
                    row_data["numerical_drawdown_m"] - row_data["analytical_drawdown_m"]
                    for row_data in records
                ]
            )
        ),
        "max_rel_err": max(row_data["rel_err"] for row_data in records),
        "records": records,
        "steps": result["steps"],
    }
    return records, summary


@pytest.fixture(scope="module")
def analytical_results() -> dict[str, Any]:
    cases: dict[str, Any] = {}
    for kind in ("hantush", "theis"):
        for dx in (50, 25):
            _, summary = _benchmark(f"benchmark_{kind}_dx{dx}.json", kind)
            cases[f"{kind}_dx{dx}"] = summary
    output_path = ROOT / "results" / "json" / "water_analytical_comparison.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(cases, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return cases


@pytest.mark.parametrize("kind", ["hantush", "theis"])
def test_analytical_drawdown_error_below_two_percent_and_refines(
    analytical_results: dict[str, Any], kind: str
) -> None:
    coarse = analytical_results[f"{kind}_dx50"]
    fine = analytical_results[f"{kind}_dx25"]
    assert coarse["max_rel_err"] < 0.02
    assert fine["max_rel_err"] < 0.02
    assert fine["max_rel_err"] < coarse["max_rel_err"]


def test_water_balance_and_exact_requested_output_times() -> None:
    config = _config("base.json")
    result = run_simulation(config, store_fluxes=False)
    assert result["output_times_day"] == config["time"]["output_days"]
    assert [row["time_day"] for row in result["outputs"]] == config["time"]["output_days"]
    for step in result["steps"]:
        assert step["relative_balance_residual"] < 1e-10
        assert math.isfinite(step["water_balance_residual_m3"])
        assert step["picard_iterations"] >= 1
        assert step["max_head_change_m"] < 1e-8
        assert step["normalized_linear_residual"] < 1e-10


def test_evaporation_picard_crosses_critical_depth_and_balances() -> None:
    result = run_simulation(_config("test_evaporation_crossing.json"), store_fluxes=False)
    initial_depth = 22.0 - 18.9
    final_h = _head_array(result["outputs"][-1], "h_m")
    final_depth = 22.0 - float(np.mean(final_h))
    assert initial_depth > 3.0
    assert 0.0 <= final_depth < 3.0
    assert all(step["picard_iterations"] >= 1 for step in result["steps"])
    assert all(step["relative_balance_residual"] < 1e-10 for step in result["steps"])
