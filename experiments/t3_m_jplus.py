"""T3 supplement: dependence of the aquitard top flux J+ on M (base scenario, t = 1000 days).

The T3 indicators (J-, lower-layer salt mass, c2 in the well cell) hardly
depend on M in the base scenario. This script repeats the M family on a
coarser grid (``configs/t3_m_jplus.json``). It records:
- J+ and J-, split into downward and upward parts;
- the number of cells with downward leakage (h > H);
- the area-weighted mean c'.

The well is moved to a cell centre (configs/t3_m_jplus.json, well_xy_m).
Output: results/json/t3_m_jplus_centre.json, results/log/t3_m_jplus_centre.log
(the earlier result with the well on a cell face stays in t3_m_jplus.json).
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.coupling import run_coupled
from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, richardson_orders, save
from .t3_convergence import variant

KEYS = ("J_plus_total_kg_per_day", "J_minus_total_kg_per_day", "cprime_mean_g_per_l")


def run(c: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    result = run_coupled(c)
    grid = Grid.from_config(c)
    final = result["outputs"][-1]
    area = grid.area_m2
    J_top = np.asarray(final["J_top_g_per_m2_day"]) * area
    J_bottom = np.asarray(final["J_bottom_g_per_m2_day"]) * area
    h = np.asarray(final["h_m"])
    H = np.asarray(final["H_m"])
    cprime = np.asarray(final["cprime_mean_g_per_l"])
    return {
        "name": c["name"],
        "M_min": c["transport"]["aquitard"]["M_min"],
        "M_used": result["aquitard_sublayers"],
        "aquitard_scheme": c["transport"]["aquitard_scheme"],
        "max_peclet_prime": result["aquitard_max_peclet_prime"],
        "time_day": final["time_day"],
        "cells": int(h.size),
        "cells_downward_leakage": int(np.sum(h > H)),
        "J_plus_total_kg_per_day": float(J_top.sum()),
        "J_plus_downward_part_kg_per_day": float(J_top[J_top > 0].sum()),
        "J_plus_upward_part_kg_per_day": float(J_top[J_top < 0].sum()),
        "J_minus_total_kg_per_day": float(J_bottom.sum()),
        "J_minus_downward_part_kg_per_day": float(J_bottom[J_bottom > 0].sum()),
        "J_minus_upward_part_kg_per_day": float(J_bottom[J_bottom < 0].sum()),
        "cprime_mean_g_per_l": float(np.sum(cprime * area) / np.sum(area * np.ones_like(cprime))),
        "cprime_max_g_per_l": float(cprime.max()),
        "max_salt_relative_residual": max(s["salt_balance"]["relative_residual"] for s in result["steps"]),
        "wall_time_s": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T3 supplement: J+ against M.")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t3_m_jplus_centre.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t3_m_jplus_centre.log")
    args = parser.parse_args()
    started = time.perf_counter()
    config = load("t3_m_jplus.json")
    base = load(config["base_config"])
    if "well_xy_m" in config:
        # Keep the well at a cell centre (see well_note in the configuration).
        for well in base["forcing"]["wells"]:
            well["x_m"], well["y_m"] = (float(v) for v in config["well_xy_m"])
    logger = logger_for("t3_m_jplus", args.log)
    try:
        plan = {
            (s, int(M)): variant(base, config["dx_m"], M, config["tau_day"], s)
            for s in config["schemes"]
            for M in config["M"]
        }
        if "M_rule" in config:
            # The given M (no time term), see M_rule_note in the configuration.
            for c in plan.values():
                c["transport"]["aquitard"]["M_rule"] = config["M_rule"]
        order = sorted(plan, key=lambda k: -k[1])
        with ProcessPoolExecutor(max_workers=int(config["parallel_processes"])) as pool:
            futures = {k: pool.submit(run, plan[k]) for k in order}
            results = {k: futures[k].result() for k in order}
        families: dict[str, Any] = {}
        for s in config["schemes"]:
            rows = [results[(s, int(M))] for M in config["M"]]
            for r in rows:
                note(
                    logger,
                    f"T3+ {s} M={r['M_min']} (used {r['M_used']}): J+={r['J_plus_total_kg_per_day']:.8g} "
                    f"J-={r['J_minus_total_kg_per_day']:.10g} c'mean={r['cprime_mean_g_per_l']:.8g} "
                    f"({r['wall_time_s']:.0f} s)",
                )
            table: dict[str, Any] = {"rows": rows}
            for key in KEYS:
                values = [r[key] for r in rows]
                table[f"{key}_orders"] = richardson_orders(values)
                table[f"{key}_differences"] = [None] + [abs(a - b) for a, b in zip(values[:-1], values[1:])]
            families[s] = table
        result = {
            "description": "T3 supplement at t = 1000 days, dx = 50 m: J+ (aquitard top flux, downward > 0) against M",
            "families": families,
            "notes": [
                "M is raised automatically to a multiple of M_min that is at least ceil(max Pe' / 4); see M_used",
                "orders are successive (Richardson) on consecutive M values, which double",
            ],
        }
        save(args.json, result, config, started)
        note(logger, f"T3+ written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
