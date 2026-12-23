"""Shared runner of the scenarios T7, T8, T9: full model, per-step series.

A scenario is the base water configuration (``base_config``), a salt block and a time
block from the experiment configuration, plus a list of overrides (path, value). The
package solver (``run_coupled``) is used unchanged; a step callback records:

- c2 in the well cell, area-weighted means of c1, c2 over the central region;
- cumulative salt through the aquitard bottom, net (J-) and downward part (max(J-, 0)),
  through the top (J+ > 0 into the aquitard, J+ < 0 out of it), kg;
- salt kept in the upper layer by evaporation: sum over steps of tau * E * c1 (kg), the
  salt the evaporated water would have carried if it had not been left behind;
- water and salt balance residuals (absolute and relative, as written by the package).

The central region is the square of half-width ``central_half_width_m`` around the first
well (the area of the 2025 m domain).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from aquisalt.coupling import run_coupled
from aquisalt.grid import Grid

from ._common import load


def set_path(config: dict[str, Any], path: list[str], value: Any) -> None:
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


def build(settings: dict[str, Any], overrides: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    config = copy.deepcopy(load(settings["base_config"]))
    config["name"] = settings["name"]
    config["transport"] = copy.deepcopy(settings["transport"])
    config["time"] = copy.deepcopy(settings["time"])
    config["transport"]["t_min_report_days"] = float(config["time"]["output_days"][0])
    for item in overrides or []:
        set_path(config, item["path"], copy.deepcopy(item["value"]))
    return config


def central_mask(grid: Grid, x0: float, y0: float, half: float) -> np.ndarray:
    return np.outer(np.abs(grid.y_centres_m - y0) < half, np.abs(grid.x_centres_m - x0) < half)


def run_scenario(
    config: dict[str, Any], half: float, keep_maps: bool = False, extra_callback=None
) -> dict[str, Any]:
    grid = Grid.from_config(config)
    wells = config["forcing"]["wells"]
    x0, y0 = wells[0]["x_m"], wells[0]["y_m"]
    j, i = grid.well_cell(x0, y0)
    mask = central_mask(grid, x0, y0, half)
    area = grid.area_m2
    central_area = float(area[mask].sum())
    series: dict[str, list[float]] = {
        k: []
        for k in (
            "time_day", "c2_well_g_per_l", "c2_central_mean_g_per_l", "c1_central_mean_g_per_l",
            "c1_central_max_g_per_l", "c2_central_max_g_per_l", "aquitard_mass_kg", "lower_mass_kg", "upper_mass_kg",
            "cum_J_minus_net_kg", "cum_J_minus_down_kg", "cum_J_minus_up_kg", "cum_J_plus_in_kg", "cum_J_plus_out_kg",
            "cum_evaporation_kept_salt_kg", "water_residual_m3", "water_relative_residual", "salt_residual_kg",
            "salt_relative_residual", "salt_relative_residual_to_total_mass",
            "salt_relative_residual_legacy", "salt_gross_turnover_kg", "cells_h_above_zs",
        )
    }
    zs = np.broadcast_to(np.asarray(config["fields"]["zs_m"], dtype=float), grid.shape)
    totals = {"down": 0.0, "up": 0.0, "net": 0.0, "in": 0.0, "out": 0.0, "evap": 0.0}
    cell_down = np.zeros(grid.size)
    cell_net = np.zeros(grid.size)

    def callback(step: dict[str, Any], salt: dict[str, Any], transport) -> None:
        dt = salt["dt_day"]
        a = area.ravel()
        J_bottom = salt["J_bottom_g_per_m2_day"]
        J_top = salt["J_top_g_per_m2_day"]
        totals["net"] += dt * float(np.sum(a * J_bottom))
        if keep_maps:
            cell_down[:] += dt * a * np.maximum(J_bottom, 0.0)
            cell_net[:] += dt * a * J_bottom
        totals["down"] += dt * float(np.sum(a * np.maximum(J_bottom, 0.0)))
        totals["up"] += dt * float(np.sum(a * np.maximum(-J_bottom, 0.0)))
        totals["in"] += dt * float(np.sum(a * np.maximum(J_top, 0.0)))
        totals["out"] += dt * float(np.sum(a * np.maximum(-J_top, 0.0)))
        evaporation = np.asarray(step["fluxes"]["evaporation_m3_per_day"]).ravel()
        totals["evap"] += dt * float(np.sum(evaporation * transport.c1.ravel()))
        masses = transport.masses(step["h"], step["H"])
        c1, c2 = transport.c1, transport.c2
        balance = salt["salt_balance"]
        log = step["log"]
        values = {
            "time_day": salt["time_day"],
            "c2_well_g_per_l": float(c2[j, i]),
            "c2_central_mean_g_per_l": float(np.sum(area[mask] * c2[mask]) / central_area),
            "c1_central_mean_g_per_l": float(np.sum(area[mask] * c1[mask]) / central_area),
            "c1_central_max_g_per_l": float(np.max(c1[mask])),
            "c2_central_max_g_per_l": float(np.max(c2[mask])),
            "aquitard_mass_kg": masses["aquitard_kg"],
            "lower_mass_kg": masses["lower_kg"],
            "upper_mass_kg": masses["upper_kg"],
            "cum_J_minus_net_kg": totals["net"],
            "cum_J_minus_down_kg": totals["down"],
            "cum_J_minus_up_kg": totals["up"],
            "cum_J_plus_in_kg": totals["in"],
            "cum_J_plus_out_kg": totals["out"],
            "cum_evaporation_kept_salt_kg": totals["evap"],
            "water_residual_m3": float(log["water_balance_residual_m3"]),
            "water_relative_residual": float(log["relative_balance_residual"]),
            "salt_residual_kg": float(balance["residual_kg"]),
            "salt_relative_residual": float(balance["relative_residual"]),
            "salt_relative_residual_to_total_mass": float(balance["relative_residual_to_total_mass"]),
            "salt_relative_residual_legacy": float(balance["relative_residual_legacy"]),
            "salt_gross_turnover_kg": float(balance["gross_turnover_kg"]),
            "cells_h_above_zs": int(np.count_nonzero(np.asarray(step["h"]).reshape(grid.shape) > zs)),
        }
        for key, value in values.items():
            series[key].append(value)
        if extra_callback is not None:
            extra_callback(step, salt, transport)

    result = run_coupled(config, step_callback=callback)
    outputs = []
    for out in result["outputs"]:
        c1 = np.asarray(out["c1_g_per_l"])
        c2 = np.asarray(out["c2_g_per_l"])
        record = {
            "time_day": out["time_day"],
            "c1_central_mean_g_per_l": float(np.sum(area[mask] * c1[mask]) / central_area),
            "c2_central_mean_g_per_l": float(np.sum(area[mask] * c2[mask]) / central_area),
            "c1_central_max_g_per_l": float(np.max(c1[mask])),
            "c2_central_max_g_per_l": float(np.max(c2[mask])),
            "c2_well_g_per_l": float(c2[j, i]),
            "masses_kg": out["masses_kg"],
        }
        if keep_maps:
            record["c1_map_g_per_l"] = c1
            record["c2_map_g_per_l"] = c2
            record["J_bottom_map_g_per_m2_day"] = np.asarray(out["J_bottom_g_per_m2_day"])
            record["head_difference_map_m"] = np.asarray(out["h_m"]) - np.asarray(out["H_m"])
            record["cprime_mean_map_g_per_l"] = np.asarray(out["cprime_mean_g_per_l"])
        outputs.append(record)
    index = {t: k for k, t in enumerate(series["time_day"])}
    for record in outputs:
        k = index[record["time_day"]]
        for key in ("cum_J_minus_net_kg", "cum_J_minus_down_kg", "cum_J_minus_up_kg", "cum_J_plus_in_kg",
                    "cum_J_plus_out_kg", "cum_evaporation_kept_salt_kg", "aquitard_mass_kg"):
            record[key] = series[key][k]
    extra = {}
    if keep_maps:
        extra = {"cum_J_minus_down_map_kg": cell_down.reshape(grid.shape), "cum_J_minus_net_map_kg": cell_net.reshape(grid.shape)}
    return {
        **extra,
        "grid_shape": list(grid.shape),
        "well_cell": [int(j), int(i)],
        "central_area_m2": central_area,
        "aquitard_M_rule": result["aquitard_M_rule"],
        "outputs": outputs,
        "series": series,
        "balance_summary": {
            "max_abs_water_residual_m3": max(abs(v) for v in series["water_residual_m3"]),
            "max_water_relative_residual": max(series["water_relative_residual"]),
            "max_abs_salt_residual_kg": max(abs(v) for v in series["salt_residual_kg"]),
            "max_salt_relative_residual": max(series["salt_relative_residual"]),
            "max_salt_relative_residual_to_total_mass": max(series["salt_relative_residual_to_total_mass"]),
            "steps_with_salt_relative_residual_ge_1e-10": sum(v >= 1e-10 for v in series["salt_relative_residual"]),
            "steps_with_water_relative_residual_ge_1e-10": sum(v >= 1e-10 for v in series["water_relative_residual"]),
            "salt_relative_residual_denominator": "gross salt turnover of the step (package definition)",
            "max_salt_relative_residual_legacy": max(series["salt_relative_residual_legacy"]),
            "steps_with_salt_relative_residual_legacy_ge_1e-10": sum(
                v >= 1e-10 for v in series["salt_relative_residual_legacy"]
            ),
            "steps_with_salt_relative_residual_to_total_mass_ge_1e-10": sum(
                v >= 1e-10 for v in series["salt_relative_residual_to_total_mass"]
            ),
            "salt_relative_residual_legacy_denominator": "well salt of the step if positive, otherwise total salt mass",
            "max_cells_h_above_zs": max(series["cells_h_above_zs"]),
            "steps_with_h_above_zs": sum(v > 0 for v in series["cells_h_above_zs"]),
        },
        "grid": grid,
        "mask": mask,
    }


def first_time_at_or_above(times: list[float], values: list[float], threshold: float) -> float | None:
    """First step end time with value >= threshold (no interpolation between steps)."""
    for t, v in zip(times, values):
        if v >= threshold:
            return float(t)
    return None


def first_time_below_after_peak(times: list[float], values: list[float], threshold: float) -> float | None:
    """First step end time after the maximum with value < threshold (no interpolation)."""
    k = int(np.argmax(values))
    for t, v in zip(times[k:], values[k:]):
        if v < threshold:
            return float(t)
    return None


MAP_KEYS = ("c1_map_g_per_l", "c2_map_g_per_l", "head_difference_map_m")


def pop_maps(runs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Remove the c1, c2 and h - H maps from the outputs; keys 'label|time_day|name'."""
    arrays: dict[str, np.ndarray] = {}
    for label, run in runs.items():
        for out in run["outputs"]:
            for name in MAP_KEYS:
                if name in out:
                    arrays[f"{label}|{out['time_day']!r}|{name}"] = np.asarray(out.pop(name))
            for name in ("J_bottom_map_g_per_m2_day", "cprime_mean_map_g_per_l"):
                out.pop(name, None)
    return arrays


def save_maps(path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
