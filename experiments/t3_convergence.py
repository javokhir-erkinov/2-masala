"""T3: grid, sublayer and time-step convergence of the coupled model (base scenario, t = 1000 days).

One parameter is varied at a time, the others are kept at their finest value
(``configs/t3_convergence.json``). Indicators at t = 1000 days:
J- (sum over the domain, kg/day), salt mass of the lower layer (kg) and c2 in
the well cell (g/l). Observed order from three consecutive members
(Richardson): p = log2(|u_4h - u_2h| / |u_2h - u_h|).

The independent runs are executed in parallel processes; every run is
deterministic, so the result does not depend on the number of processes.

Output: results/json/t3_convergence.json, results/log/t3_convergence.log.
"""

from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.coupling import run_coupled
from aquisalt.grid import Grid
from aquisalt.params import validate_config

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, richardson_orders, save


def variant(config: dict[str, Any], dx: float, M: int, tau: float, scheme: str) -> dict[str, Any]:
    c = copy.deepcopy(config)
    c.pop("convergence", None)
    c["domain"]["dx_m"] = float(dx)
    c["domain"]["dy_m"] = float(dx)
    c["transport"]["aquitard"]["M_min"] = int(M)
    if "M_rule" in config.get("convergence", {}):
        # Convergence in M needs the given M; the automatic time term would override it.
        c["transport"]["aquitard"]["M_rule"] = config["convergence"]["M_rule"]
    c["transport"]["aquitard_scheme"] = scheme
    c["time"]["max_step_day"] = float(tau)
    c["time"].pop("step_schedule", None)
    c["name"] = f"{config['name']}_dx{dx}_M{M}_tau{tau}_{scheme}"
    validate_config(c)
    return c


def indicators(c: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    result = run_coupled(c)
    grid = Grid.from_config(c)
    final = result["outputs"][-1]
    area = grid.area_m2
    J_bottom = np.asarray(final["J_bottom_g_per_m2_day"])  # g/l * m/day = kg/(m2 day)
    well = c["forcing"]["wells"][0]
    row, column = grid.nearest_cell(float(well["x_m"]), float(well["y_m"]))
    steps = result["steps"]
    extra: dict[str, Any] = {}
    if "aquitard_M_rule" in result:
        J_top = np.asarray(final["J_top_g_per_m2_day"])
        cprime = np.asarray(final["cprime_mean_g_per_l"])
        extra = {
            "J_plus_total_kg_per_day": float(np.sum(J_top * area)),
            "cprime_mean_g_per_l": float(np.sum(cprime * area) / np.sum(area * np.ones_like(cprime))),
            "aquitard_M_rule": result["aquitard_M_rule"],
        }
    return extra | {
        "name": c["name"],
        "dx_m": c["domain"]["dx_m"],
        "M_min": c["transport"]["aquitard"]["M_min"],
        "M_used": result["aquitard_sublayers"],
        "max_peclet_prime": result["aquitard_max_peclet_prime"],
        "tau_day": c["time"]["max_step_day"],
        "aquitard_scheme": c["transport"]["aquitard_scheme"],
        "steps": len(steps),
        "time_day": final["time_day"],
        "J_minus_total_kg_per_day": float(np.sum(J_bottom * area)),
        "lower_layer_salt_mass_kg": final["masses_kg"]["lower_kg"],
        "c2_well_cell_g_per_l": float(np.asarray(final["c2_g_per_l"])[row, column]),
        "well_cell_row_column": [int(row), int(column)],
        "well_cell_centre_m": [float(grid.x_centres_m[column]), float(grid.y_centres_m[row])],
        "max_salt_relative_residual": max(s["salt_balance"]["relative_residual"] for s in steps),
        "max_water_relative_residual": max(s["water_relative_balance_residual"] for s in steps),
        "min_concentration_g_per_l": min(s["min_concentration_g_per_l"] for s in steps),
        "wall_time_s": time.perf_counter() - started,
    }


KEYS = ("J_minus_total_kg_per_day", "lower_layer_salt_mass_kg", "c2_well_cell_g_per_l")


EXTRA_KEYS = ("J_plus_total_kg_per_day", "cprime_mean_g_per_l")


def family_table(rows: list[dict[str, Any]], parameter: str, ratio: float = 2.0) -> dict[str, Any]:
    table: dict[str, Any] = {"parameter": parameter, "rows": rows}
    keys = KEYS + tuple(k for k in EXTRA_KEYS if all(k in r for r in rows))
    for key in keys:
        values = [r[key] for r in rows]
        table[f"{key}_orders"] = richardson_orders(values, ratio=ratio)
        table[f"{key}_differences"] = [None] + [abs(a - b) for a, b in zip(values[:-1], values[1:])]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="T3: convergence in dx, M and tau (base scenario).")
    parser.add_argument("--config", default="t3_convergence.json")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    stem = Path(args.config).stem
    args.json = args.json or JSON_DIR / f"{stem}.json"
    args.log = args.log or LOG_DIR / f"{stem}.log"
    started = time.perf_counter()
    config = load(args.config)
    logger = logger_for("t3", args.log)
    try:
        conv = config["convergence"]
        fine = conv["fine"]
        scheme = config["transport"]["aquitard_scheme"]
        comparison = conv["comparison"]
        plan: dict[tuple, dict[str, Any]] = {}

        def add(dx, M, tau, s):
            key = (float(dx), int(M), float(tau), s)
            plan.setdefault(key, variant(config, dx, M, tau, s))
            return key

        families = {
            "dx": [add(dx, fine["M"], fine["tau_day"], scheme) for dx in conv["dx_m"]],
            "M": [add(fine["dx_m"], M, fine["tau_day"], scheme) for M in conv["M"]],
            "tau": [add(fine["dx_m"], fine["M"], tau, scheme) for tau in conv["tau_day"]],
            "M_comparison": [
                add(fine["dx_m"], M, fine["tau_day"], comparison["aquitard_scheme"]) for M in comparison["M"]
            ],
        }
        # Largest runs first so that the pool finishes early.
        order = sorted(plan, key=lambda k: (-(1.0 / k[0]) ** 2 / k[2] * k[1]))
        note(logger, f"T3: {len(order)} distinct runs, {conv['parallel_processes']} processes")
        results: dict[tuple, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=int(conv["parallel_processes"])) as pool:
            futures = {key: pool.submit(indicators, plan[key]) for key in order}
            for key in order:
                results[key] = futures[key].result()
                r = results[key]
                note(
                    logger,
                    f"T3 {r['name']}: M_used={r['M_used']} J-={r['J_minus_total_kg_per_day']:.10g} "
                    f"M2={r['lower_layer_salt_mass_kg']:.12g} c2w={r['c2_well_cell_g_per_l']:.10g} "
                    f"({r['wall_time_s']:.0f} s)",
                )
        tables = {
            "dx": family_table([results[k] for k in families["dx"]], "dx_m", float(conv.get("dx_ratio", 2.0))),
            "M": family_table([results[k] for k in families["M"]], "M_min"),
            "tau": family_table([results[k] for k in families["tau"]], "tau_day"),
            "M_comparison_upwind": family_table([results[k] for k in families["M_comparison"]], "M_min"),
        }
        result = {
            "description": (
                "T3 convergence at t = 1000 days; orders p = log2(|u_4h - u_2h| / |u_2h - u_h|)"
                if "dx_ratio" not in conv
                else "T3 convergence at t = 1000 days; orders p = log(|u_{r^2 h} - u_{r h}| / |u_{r h} - u_h|) / log r "
                f"(r = {conv['dx_ratio']} for dx, 2 for M and tau)"
            ),
            "families": tables,
            "indicator_definitions": {
                "J_minus_total_kg_per_day": "sum over cells of J- (aquitard bottom flux, downward > 0) times cell area",
                "lower_layer_salt_mass_kg": "sum of A W2 c2, W2 = n2 b2 + S2 (H - H_r)",
                "c2_well_cell_g_per_l": "c2 in the cell that contains the well (grid.nearest_cell; the well lies on a cell face, the lower-index cell is taken)",
            },
        }
        save(args.json, result, config, started)
        note(logger, f"T3 written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
