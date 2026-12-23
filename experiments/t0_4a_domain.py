"""Domain size of the base scenario.

Hantush leakage factor B = sqrt(T2 b' / K') from configs/base.json against the domain
half-width, and the full model (M0 of T5) on configs/base.json (2025 m) and on
configs/base_wide.json (18225 m, same 45 m cells in the central 2025 m, geometric growth
outside, well at the centre). Indicators over the central 2025 m x 2025 m (the area of
the old domain): lower-layer salt mass, c2 in the well cell, J+ (kg/day), and drawdown
20 m - H at r = 100, 200, 500, 900 m from the well cell along +x and in the well cell.

Output: results/json/t0_4a_domain.json, results/log/t0_4a_domain.log.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.grid import Grid
from aquisalt.reduced import run_reduced

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t5_reduced_models import model_config


def central_mask(grid: Grid, x0: float, y0: float, half: float) -> np.ndarray:
    xs = np.abs(grid.x_centres_m - x0) < half
    ys = np.abs(grid.y_centres_m - y0) < half
    return np.outer(ys, xs)


def summarise(config: dict[str, Any], half: float, distances: list[float]) -> dict[str, Any]:
    started = time.perf_counter()
    grid = Grid.from_config(config)
    well = config["forcing"]["wells"][0]
    j, i = grid.well_cell(well["x_m"], well["y_m"])
    mask = central_mask(grid, well["x_m"], well["y_m"], half)
    area = grid.area_m2
    run = run_reduced(config, "M0")
    w2 = config["transport"]["fields"]["n2"] * config["transport"]["fields"]["b2_m"]
    rows = []
    for out in run["outputs"]:
        # Central mass with W2 = n2 b2 (the S2 (H - H_r) part, < 1e-4 of W2, is left out).
        c2 = out["c2_g_per_l"]
        rows.append(
            {
                "time_day": out["time_day"],
                "lower_mass_total_kg": out["masses_kg"]["lower_kg"],
                "lower_mass_central_n2b2_kg": float(np.sum(area[mask] * w2 * c2[mask])),
                "c2_well_cell_g_per_l": float(c2[j, i]),
                "J_plus_central_kg_per_day": float(np.sum(area[mask] * out["J_top_g_per_m2_day"][mask])),
                "J_plus_total_kg_per_day": float(np.sum(area * out["J_top_g_per_m2_day"])),
                "c1_mean_central_g_per_l": float(np.sum(area[mask] * out["c1_g_per_l"][mask]) / np.sum(area[mask])),
            }
        )
    return {
        "grid_shape": list(grid.shape),
        "length_m": float(grid.x_edges_m[-1]),
        "central_cells": int(mask.sum()),
        "well_cell": [j, i],
        "aquitard_M_rule": run["aquitard_M_rule"],
        "max_step_salt_residual_relative_to_total_mass": max(abs(s["residual_kg"]) / s["total_mass_kg"] for s in run["steps"]),
        "rows": rows,
        "wall_time_s": time.perf_counter() - started,
    }


def drawdown(config: dict[str, Any], distances: list[float]) -> dict[str, Any]:
    from aquisalt.flow import run_simulation

    grid = Grid.from_config(config)
    well = config["forcing"]["wells"][0]
    j, i = grid.well_cell(well["x_m"], well["y_m"])
    result = run_simulation(config, store_fluxes=False)
    h0 = float(config["initial"]["H_m"])
    rows = []
    for out in result["outputs"]:
        values = h0 - np.asarray(out["H_m"])[j, :]
        rows.append(
            {
                "time_day": out["time_day"],
                "drawdown_m": [float(np.interp(grid.x_centres_m[i] + r, grid.x_centres_m, values)) for r in distances],
                "well_cell_drawdown_m": float(values[i]),
            }
        )
    return {"distances_m": distances, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Domain size of the base scenario.")
    parser.add_argument("--config", default="t0_4a_domain.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t0_4a_domain.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t0_4a_domain.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t0_4a", args.log)
    try:
        settings = load(args.config)
        t5 = load(settings["t5_config"])
        base = load(settings["domains"]["base"])
        f = base["fields"]
        B = math.sqrt(f["T2_m2_per_day"] * f["bprime_m"] / f["Kprime_m_per_day"])
        half_old = 0.5 * base["domain"]["length_x_m"]
        note(logger, f"B = {B:.6g} m, half-width {half_old} m, ratio {half_old / B:.4g}")
        configs = {}
        for key, name in settings["domains"].items():
            s = copy.deepcopy(t5)
            s["base_config"] = name
            configs[key] = model_config(s)
        half = settings["central_half_width_m"]
        distances = settings["distances_m"]
        with ProcessPoolExecutor(max_workers=len(configs)) as pool:
            futures = {key: pool.submit(summarise, c, half, distances) for key, c in configs.items()}
            salt = {key: futures[key].result() for key in configs}
        water = {}
        for key, name in settings["domains"].items():
            c = copy.deepcopy(load(name))
            c["time"] = copy.deepcopy(settings["water_time"])
            water[key] = drawdown(c, distances)
        comparison = []
        for a, b in zip(salt["base"]["rows"], salt["wide"]["rows"]):
            entry = {"time_day": a["time_day"]}
            for key in ("lower_mass_central_n2b2_kg", "c2_well_cell_g_per_l", "J_plus_central_kg_per_day", "c1_mean_central_g_per_l"):
                entry[key] = {"base": a[key], "wide": b[key], "relative_wide_minus_base": (b[key] - a[key]) / a[key]}
            comparison.append(entry)
        water_comparison = []
        for a, b in zip(water["base"]["rows"], water["wide"]["rows"]):
            water_comparison.append({
                "time_day": a["time_day"],
                "drawdown_base_m": a["drawdown_m"], "drawdown_wide_m": b["drawdown_m"],
                "relative_wide_minus_base": [(y - x) / x for x, y in zip(a["drawdown_m"], b["drawdown_m"])],
                "well_cell_base_m": a["well_cell_drawdown_m"], "well_cell_wide_m": b["well_cell_drawdown_m"],
            })
        largest = max(abs(v["relative_wide_minus_base"]) for e in comparison for k, v in e.items() if k != "time_day")
        largest_water = max(abs(x) for e in water_comparison for x in e["relative_wide_minus_base"])
        final = comparison[-1]
        largest_final = max(abs(v["relative_wide_minus_base"]) for k, v in final.items() if k != "time_day")
        result = {
            "description": settings["description"],
            "leakage_factor_B_m": B,
            "B_definition": "B = sqrt(T2 b' / K')",
            "half_width_base_m": half_old,
            "half_width_wide_m": 0.5 * configs["wide"]["domain"]["length_x_m"],
            "salt": salt,
            "salt_comparison": comparison,
            "water": water,
            "water_comparison": water_comparison,
            "max_abs_relative_difference_salt_all_times": largest,
            "max_abs_relative_difference_salt_20_years": largest_final,
            "max_abs_relative_difference_drawdown": largest_water,
            "decision_threshold": settings["decision_threshold"],
            "wide_domain_needed": bool(max(largest_final, largest_water) > settings["decision_threshold"]),
        }
        save(args.json, result, settings, started)
        note(logger, f"T0-4a: salt max rel diff {largest:.4g} (20 yr {largest_final:.4g}), drawdown {largest_water:.4g}; written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
