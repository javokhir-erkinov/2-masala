"""T17: sensitivity to the cell size at the well (configs/t17_well_grid.json).

Water (Hantush-Jacob physical benchmark): for each well cell size dx_w the
drawdown at r = 25, 50, 100, 300 m (cells on the axes through the well, mean of four, as
in water_1a_convergence.json) against the point and the cell-averaged analytical drawdown, and the
drawdown of the well cell against the analytical drawdown at r_e = 0.2 dx_w.
Salt (base scenario, 20 years): c2 of the well cell at the output times and the salt
extracted by the well (sum over steps of the package's wells_extracted_salt_kg).
Output: results/json/t17_well_grid.json.
"""

from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from aquisalt.flow import run_simulation
from aquisalt.grid import Grid
from aquisalt.params import load_config
from aquisalt.water_convergence import QUADRATURE_ORDER, _analytic_drawdown, _cell_average_drawdown

from ._common import CONFIGS, JSON_DIR, LOG_DIR, cached_call, close_logger, load, logger_for, note, save
from ._scenario import build, run_scenario


def spacing(dx: float, width: float) -> dict[str, Any]:
    return {"type": "symmetric_geometric", "central_spacing_m": dx, "central_width_m": width, "max_growth_ratio": 1.2}


def water_run(settings: dict[str, Any], dx: float) -> dict[str, Any]:
    started = time.perf_counter()
    w = settings["water"]
    config = load_config(CONFIGS / w["config"])
    config["name"] = f"t17_hantush_dxw{dx:g}"
    config["domain"]["dx_m"] = spacing(dx, float(w["central_width_m"]))
    config["domain"]["dy_m"] = spacing(dx, float(w["central_width_m"]))
    config["time"]["output_days"] = list(w["times_day"])
    grid = Grid.from_config(config)
    result = run_simulation(config, store_fluxes=False)
    well = config["forcing"]["wells"][0]
    wr, wc = grid.nearest_cell(float(well["x_m"]), float(well["y_m"]))
    H0 = float(config["initial"]["H_m"])
    nodes, weights = leggauss(QUADRATURE_ORDER)
    outputs = {float(o["time_day"]): np.asarray(o["H_m"], dtype=float) for o in result["outputs"]}
    records = []
    for t in w["times_day"]:
        H = outputs[float(t)]
        for r in w["radii_m"]:
            k = r / dx
            if abs(k - round(k)) > 1e-9:
                records.append({"r_m": r, "t_day": t, "available": False})
                continue
            k = int(round(k))
            assert abs(float(grid.x_centres_m[wc + k]) - float(well["x_m"]) - r) < 1e-6
            numerical = H0 - float(np.mean([H[wr, wc + k], H[wr, wc - k], H[wr + k, wc], H[wr - k, wc]]))
            point = _analytic_drawdown("hantush", r, t, config)
            cell = _cell_average_drawdown("hantush", float(grid.x_centres_m[wc + k]), float(grid.y_centres_m[wr]),
                                          float(grid.dx_m[wc + k]), float(grid.dy_m[wr]), t, config, nodes, weights)
            records.append({"r_m": r, "t_day": t, "available": True, "r_over_dx": k, "numerical_drawdown_m": numerical,
                            "point_analytical_m": point, "cell_average_analytical_m": cell,
                            "point_rel_err": (numerical - point) / point, "cell_average_rel_err": (numerical - cell) / cell})
        re = float(w["equivalent_radius_factor"]) * dx
        s_well = H0 - float(H[wr, wc])
        s_re = _analytic_drawdown("hantush", re, t, config)
        records.append({"well_cell": True, "t_day": t, "numerical_drawdown_m": s_well, "r_e_m": re,
                        "analytical_at_r_e_m": s_re, "rel_err_at_r_e": (s_well - s_re) / s_re})
    return {"dx_w_m": dx, "grid_shape": list(grid.shape), "records": records,
            "max_relative_water_balance_residual": max(float(s["relative_balance_residual"]) for s in result["steps"]),
            "wall_time_s": time.perf_counter() - started}


def salt_run(settings: dict[str, Any], dx: float) -> dict[str, Any]:
    started = time.perf_counter()
    s = settings["salt"]
    config = build(load(s["scenario_config"]))
    config["name"] = f"t17_salt_dxw{dx:g}"
    config["domain"]["dx_m"] = spacing(dx, float(s["central_width_m"]))
    config["domain"]["dy_m"] = spacing(dx, float(s["central_width_m"]))
    config["time"]["output_days"] = list(s["output_days"])
    config["transport"]["t_min_report_days"] = float(s["output_days"][0])
    grid = Grid.from_config(config)
    well_salt = {"total": 0.0}
    series_well: list[float] = []

    def extra(step, salt, transport) -> None:
        well_salt["total"] += float(salt["salt_balance"]["wells_extracted_salt_kg"])
        if step["is_output"]:
            series_well.append(well_salt["total"])

    run = run_scenario(config, float(s["central_width_m"]) / 2.0, extra_callback=extra)
    series = run["series"]
    values = []
    for k, t in enumerate(s["output_days"]):
        i = series["time_day"].index(float(t))
        values.append({"t_day": float(t), "c2_well_g_per_l": float(series["c2_well_g_per_l"][i]),
                       "well_salt_cumulative_kg": series_well[k]})
    return {"dx_w_m": dx, "grid_shape": list(grid.shape), "values": values,
            "balance_summary": run["balance_summary"], "wall_time_s": time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description="T17: well-cell size.")
    parser.add_argument("--config", default="t17_well_grid.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t17_well_grid.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t17_well_grid.log")
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t17", args.log)
    try:
        settings = load(args.config)
        sizes = [float(v) for v in settings["well_cell_sizes_m"]]
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            fw = {dx: pool.submit(cached_call, args.cache_dir, "t17_water", water_run, settings, dx) for dx in sizes}
            fs = {dx: pool.submit(cached_call, args.cache_dir, "t17_salt", salt_run, settings, dx) for dx in sizes}
            water = {dx: f.result() for dx, f in fw.items()}
            salt = {dx: f.result() for dx, f in fs.items()}
        ref = settings["water"]["benchmark_reference"]
        with (JSON_DIR / ref["json"]).open(encoding="utf-8") as stream:
            import json

            benchmark = json.load(stream)[ref["case"]][ref["key"]]
        finest = min(sizes)
        check = [abs(r["point_rel_err"]) for r in water[finest]["records"]
                 if r.get("available") and r["r_m"] >= 2.0 * finest]
        result = {"description": settings["description"],
                  "water": {f"{dx:g}": water[dx] for dx in sizes},
                  "salt": {f"{dx:g}": salt[dx] for dx in sizes},
                  "self_check": {"finest_dx_w_m": finest, "max_abs_point_rel_err_r_ge_2dx": max(check),
                                 "benchmark_max_err": benchmark, "benchmark_reference": ref,
                                 "passes": max(check) <= benchmark},
                  "definitions": {"point_rel_err": "(numerical - analytical point) / analytical point, signed",
                                  "cell_average_rel_err": "(numerical - cell-averaged analytical) / cell-averaged analytical",
                                  "rel_err_at_r_e": "(well-cell drawdown - analytical at r_e) / analytical at r_e"}}
        for dx in sizes:
            note(logger, f"T17 dx_w={dx}: salt {salt[dx]['values'][-1]}, water {water[dx]['records'][-1]}")
        save(args.json, result, settings, started)
        note(logger, f"written {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
