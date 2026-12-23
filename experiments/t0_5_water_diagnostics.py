"""Cause checks (water only).

Upper-layer head h, evaporation E (aquisalt.evaporation.evaporation_rate), recharge R and
leakage q_L = K'/b' (h - H) (positive downward), area-weighted over the central
2025 m x 2025 m around the well, for the cases of configs/t0_5_water_diagnostics.json:
the old 2025 m domain against the wide domain (t0_4a_domain: why c1 differs) and the T7
evaporation variants E0 = 0, 3, 6 mm/day (why c1 barely changes between 3 and 6 mm/day).

Output: results/json/t0_5_water_diagnostics.json, results/log/t0_5_water_diagnostics.log.
"""

from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.evaporation import evaporation_rate
from aquisalt.flow import run_simulation
from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save


def set_path(config: dict[str, Any], path: list[Any], value: Any) -> None:
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


def run_case(case: dict[str, Any], time_settings: dict[str, Any], half: float) -> dict[str, Any]:
    started = time.perf_counter()
    config = copy.deepcopy(load(case["base_config"]))
    for item in case["overrides"]:
        set_path(config, item["path"], item["value"])
    config["time"] = copy.deepcopy(time_settings)
    grid = Grid.from_config(config)
    well = config["forcing"]["wells"][0]
    mask = np.outer(np.abs(grid.y_centres_m - well["y_m"]) < half, np.abs(grid.x_centres_m - well["x_m"]) < half)
    area = grid.area_m2[mask]
    weight = area / area.sum()
    fields = config["fields"]
    evap = config["forcing"]["evaporation"]
    recharge = float(config["forcing"]["recharge_m_per_day"])
    zs = np.broadcast_to(np.asarray(fields["zs_m"], dtype=float), grid.shape)
    result = run_simulation(config, store_fluxes=False)
    rows = []
    for out in result["outputs"]:
        h = np.asarray(out["h_m"], dtype=float)
        H = np.asarray(out["H_m"], dtype=float)
        E = evaporation_rate(h, zs, float(evap["E0_m_per_day"]), float(evap["delta_critical_m"]), float(evap["nu"]))
        qL = float(fields["Kprime_m_per_day"]) / float(fields["bprime_m"]) * (h - H)
        rows.append(
            {
                "time_day": out["time_day"],
                "h_mean_m": float(np.sum(weight * h[mask])),
                "depth_to_water_mean_m": float(np.sum(weight * (zs - h)[mask])),
                "H_mean_m": float(np.sum(weight * H[mask])),
                "evaporation_mean_mm_per_day": 1e3 * float(np.sum(weight * E[mask])),
                "recharge_mm_per_day": 1e3 * recharge,
                "evaporation_minus_recharge_mm_per_day": 1e3 * (float(np.sum(weight * E[mask])) - recharge),
                "leakage_down_mean_mm_per_day": 1e3 * float(np.sum(weight * qL[mask])),
                "share_of_central_area_with_upward_leakage": float(np.sum(weight * (qL[mask] < 0.0))),
            }
        )
    return {"label": case["label"], "grid_shape": list(grid.shape), "rows": rows, "wall_time_s": time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description="Water-only cause checks.")
    parser.add_argument("--config", default="t0_5_water_diagnostics.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t0_5_water_diagnostics.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t0_5_water_diagnostics.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t0_5_water", args.log)
    try:
        settings = load(args.config)
        half = float(settings["central_half_width_m"])
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = [pool.submit(run_case, case, settings["time"], half) for case in settings["cases"]]
            cases = [f.result() for f in futures]
        for case in cases:
            last = case["rows"][-1]
            note(logger, f"{case['label']}: h {last['h_mean_m']:.4f} m, E {last['evaporation_mean_mm_per_day']:.4f} mm/day, "
                         f"E - R {last['evaporation_minus_recharge_mm_per_day']:.4f} mm/day, q_L down {last['leakage_down_mean_mm_per_day']:.4f} mm/day ({case['wall_time_s']:.0f} s)")
        save(args.json, {"description": settings["description"], "cases": cases, "notes": settings["notes"]}, settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
