"""Effect of the package changes on earlier results.

1. ``salt_front.json``: aquitard salt mass with the old setting
   (upwind, M = 8) and the new default (exponential, automatic M rule); the scheme
   and the M effect are separated by the two crossed runs.
2. ``base.json`` water run: old grid (2000 m, 40 x 40, well on a cell face, mapped
   to the lower-index cell; result ``results/json/water_base.json``)
   against the new grid (2025 m, 45 x 45, well at the centre cell). Drawdown
   20 m - H at distances r from the cell that holds the well, along +x (linear
   interpolation between cell centres).

Output: results/json/t0_3a_effects.json, results/log/t0_3a_effects.log.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.coupling import run_coupled
from aquisalt.flow import run_simulation
from aquisalt.grid import Grid
from aquisalt.params import load_config

from ._common import CONFIGS, JSON_DIR, LOG_DIR, ROOT, close_logger, logger_for, note, save

DISTANCES_M = [100.0, 200.0, 500.0, 900.0]


def front_decomposition(logger) -> list[dict[str, Any]]:
    base = load_config(CONFIGS / "salt_front.json")
    rows = []
    variants = [
        ("upwind", "peclet_only", None, "earlier setting"),
        ("upwind", "peclet_only", "auto_value", "upwind with the M of the new rule"),
        ("exponential", "peclet_only", None, "exponential with M = 8"),
        ("exponential", "auto", None, "new default"),
    ]
    auto_M = None
    for scheme, rule, m_override, label in variants[::-1]:
        c = copy.deepcopy(base)
        c["transport"]["aquitard_scheme"] = scheme
        c["transport"]["aquitard"]["M_rule"] = rule
        if m_override == "auto_value":
            c["transport"]["aquitard"]["M_min"] = auto_M
        result = run_coupled(c)
        if rule == "auto":
            auto_M = result["aquitard_sublayers"]
        final = result["outputs"][-1]
        J_top = np.asarray(final["J_top_g_per_m2_day"])
        rows.append(
            {
                "label": label,
                "aquitard_scheme": scheme,
                "M_used": result["aquitard_sublayers"],
                "time_day": final["time_day"],
                "masses_kg": final["masses_kg"],
                "mean_J_top_g_per_m2_day": float(J_top.mean()),
            }
        )
        note(logger, f"salt_front {label}: M={rows[-1]['M_used']} masses {final['masses_kg']}")
    return rows[::-1]


def drawdown_profile(H: np.ndarray, grid: Grid, row: int, column: int, h0: float) -> list[float]:
    x = grid.x_centres_m
    values = h0 - H[row, :]
    return [float(np.interp(x[column] + r, x, values)) for r in DISTANCES_M]


def base_grid_effect(logger) -> dict[str, Any]:
    old = __import__("json").loads((ROOT / "results" / "json" / "water_base.json").read_text(encoding="utf-8"))
    old_config = old["metadata"]["configuration"]
    old_grid = Grid.from_config(old_config)
    old_row, old_col = old_grid.nearest_cell(1000.0, 1000.0)
    new_config = load_config(CONFIGS / "base.json")
    new_grid = Grid.from_config(new_config)
    well = new_config["forcing"]["wells"][0]
    new_row, new_col = new_grid.well_cell(well["x_m"], well["y_m"])
    new = run_simulation(new_config, store_fluxes=False)
    h0 = float(new_config["initial"]["H_m"])
    rows = []
    for o_old, o_new in zip(old["outputs"], new["outputs"]):
        t = o_new["time_day"]
        s_old = drawdown_profile(np.asarray(o_old["H_m"]), old_grid, old_row, old_col, h0)
        s_new = drawdown_profile(np.asarray(o_new["H_m"]), new_grid, new_row, new_col, h0)
        rows.append(
            {
                "time_day": t,
                "distances_m": DISTANCES_M,
                "drawdown_old_grid_m": s_old,
                "drawdown_new_grid_m": s_new,
                "new_minus_old_m": [b - a for a, b in zip(s_old, s_new)],
                "well_cell_drawdown_old_m": float(h0 - np.asarray(o_old["H_m"])[old_row, old_col]),
                "well_cell_drawdown_new_m": float(h0 - np.asarray(o_new["H_m"])[new_row, new_col]),
            }
        )
        note(logger, f"base t={t}: old {s_old} new {s_new}")
    return {
        "old_grid": {"length_m": 2000.0, "cells": list(old_grid.shape), "well_cell_centre_m": [float(old_grid.x_centres_m[old_col]), float(old_grid.y_centres_m[old_row])]},
        "new_grid": {"length_m": 2025.0, "cells": list(new_grid.shape), "well_cell_centre_m": [float(new_grid.x_centres_m[new_col]), float(new_grid.y_centres_m[new_row])]},
        "rows": rows,
        "max_water_relative_balance_residual_new": max(s["relative_balance_residual"] for s in new["steps"]) if "steps" in new else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Effect of the package changes.")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t0_3a_effects.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t0_3a_effects.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t0_3a", args.log)
    try:
        result = {
            "description": "Effect of the package changes (default scheme, M rule, well position) on earlier results",
            "salt_front_decomposition": front_decomposition(logger),
            "base_grid_effect": base_grid_effect(logger),
        }
        save(args.json, result, {"configs": ["salt_front.json", "base.json"]}, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
