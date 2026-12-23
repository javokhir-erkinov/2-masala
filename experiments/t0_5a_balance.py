"""Salt-balance denominators and leakage direction.

1. The package salt balance now divides the step residual by the gross salt turnover of
the step (aquisalt/salt_balance.py). T4 (configs/t4_balance_3a.json) and the T7 base run
are computed again; per step the three measures are kept: |residual| / gross turnover,
|residual| / well salt of the step (legacy; total mass when no well salt) and |residual| /
total salt mass. The physical results are compared with the earlier JSON files (and the
T7 maps): residual, masses, concentrations, cumulative fluxes. They must agree bitwise or
to 1e-12 (relative).

2. In the T7 base run (configs/base_wide.json, the base scenario) at 1, 5 and 20 years:
share of cells with downward (h > H, q_L > 0) and upward leakage, over the central 2025 m
and over the whole domain (by cell count and by area), and the area-weighted mean q_L
(sign kept, + downward).

Output: results/json/t0_5a_balance.json, results/log/t0_5a_balance.log.
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.coupling import run_coupled
from aquisalt.params import validate_config

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from ._scenario import build, run_scenario

SKIP = {"metadata", "wall_time_s"}


def compare(a: Any, b: Any, out: dict[str, Any], path: str = "") -> None:
    """Deep comparison of numbers: count, differing count, largest relative difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) & set(b)):
            if key not in SKIP:
                compare(a[key], b[key], out, f"{path}/{key}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for k, (x, y) in enumerate(zip(a, b)):
            compare(x, y, out, f"{path}[{k}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        out["count"] += 1
        if a != b and not (isinstance(a, float) and math.isnan(a) and math.isnan(b)):
            d = abs(a - b) / max(abs(a), abs(b), 1e-300)
            out["differing"] += 1
            if d > out["max_relative"]:
                out["max_relative"], out["where"] = d, path


def new_compare() -> dict[str, Any]:
    return {"count": 0, "differing": 0, "max_relative": 0.0, "where": None}


def measures(rows: list[dict[str, Any]], criterion: float) -> dict[str, Any]:
    table = {}
    for key in ("relative_residual", "relative_residual_legacy", "relative_residual_to_total_mass"):
        values = [r[key] for r in rows]
        k = int(np.argmax(values))
        table[key] = {
            "max": values[k],
            "time_of_max_day": rows[k]["time_day"],
            "steps_at_or_above_criterion": int(sum(v >= criterion for v in values)),
        }
    table["steps"] = len(rows)
    table["max_abs_residual_kg"] = max(abs(r["residual_kg"]) for r in rows)
    return table


def run_t4(settings: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    config = load(settings["t4_config"])
    validate_config(config)
    zs = float(config["fields"]["zs_m"])
    rows: list[dict[str, Any]] = []

    def record(step: dict[str, Any], salt: dict[str, Any], transport) -> None:
        water = step["log"]["water_balance"]
        b = salt["salt_balance"]
        rows.append({
            "time_day": step["time_day"],
            "dt_day": step["dt_day"],
            "water_residual_m3": water["residual_m3"],
            "residual_kg": b["residual_kg"],
            "wells_extracted_salt_kg": b["wells_extracted_salt_kg"],
            "total_mass_kg": b["total_mass_kg"],
            "gross_turnover_kg": b["gross_turnover_kg"],
            "relative_residual": b["relative_residual"],
            "relative_residual_legacy": b["relative_residual_legacy"],
            "relative_residual_to_total_mass": b["relative_residual_to_total_mass"],
            "cells_h_above_zs": int(np.count_nonzero(np.asarray(step["h"]) > zs)),
        })

    result = run_coupled(config, step_callback=record)
    reference = load_json(settings["t4_reference_json"])
    physical = new_compare()
    old_rows = reference["rows"]
    pairs = {"water_residual_m3": "water_residual_m3", "salt_residual_kg": "residual_kg",
             "salt_wells_extracted_kg": "wells_extracted_salt_kg", "salt_total_mass_kg": "total_mass_kg",
             "time_day": "time_day", "dt_day": "dt_day"}
    if len(old_rows) == len(rows):
        compare([[o[k] for k in pairs] for o in old_rows], [[r[v] for v in pairs.values()] for r in rows], physical)
    else:
        physical["step_count_mismatch"] = [len(old_rows), len(rows)]
    compare(reference["final_masses_kg"], result["outputs"][-1]["masses_kg"], physical, "/final_masses_kg")
    # The legacy measure must equal the former relative residual of T4 (well salt as denominator).
    legacy = new_compare()
    compare([o["salt_relative_residual"] for o in old_rows],
            [r["relative_residual_legacy"] if r["wells_extracted_salt_kg"] > 0 else None for r in rows], legacy)
    return {
        "rows": rows,
        "measures": measures(rows, settings["criterion"]),
        "physical_comparison_with_earlier_run": physical,
        "legacy_measure_against_earlier_relative_residual": legacy,
        "max_cells_h_above_zs": max(r["cells_h_above_zs"] for r in rows),
        "wall_time_s": time.perf_counter() - started,
    }


def load_json(name: str) -> dict[str, Any]:
    import json

    with (JSON_DIR / name).open(encoding="utf-8") as stream:
        return json.load(stream)


def run_t7(settings: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    t7 = load(settings["t7_config"])
    variant = next(v for v in t7["variants"] if v["label"] == settings["t7_label"])
    config = build(t7, variant["overrides"])
    times = set(float(t) for t in settings["direction_times_day"])
    direction: list[dict[str, Any]] = []
    holder: dict[str, Any] = {}

    def extra(step: dict[str, Any], salt: dict[str, Any], transport) -> None:
        if float(salt["time_day"]) not in times:
            return
        grid, mask = holder["grid"], holder["mask"]
        qL = np.asarray(step["fluxes"]["qL_m_per_day"]).reshape(grid.shape)
        dh = (np.asarray(step["h"]) - np.asarray(step["H"])).reshape(grid.shape)
        area = grid.area_m2
        entry = {"time_day": float(salt["time_day"])}
        for name, sel in (("central", mask), ("domain", np.ones(grid.shape, dtype=bool))):
            a = area[sel]
            q = qL[sel]
            entry[name] = {
                "cells": int(sel.sum()),
                "share_cells_down": float(np.mean(q > 0)),
                "share_cells_up": float(np.mean(q < 0)),
                "share_area_down": float(np.sum(a[q > 0]) / np.sum(a)),
                "share_area_up": float(np.sum(a[q < 0]) / np.sum(a)),
                "mean_qL_m_per_day": float(np.sum(a * q) / np.sum(a)),
                "share_cells_h_above_H": float(np.mean(dh[sel] > 0)),
                "mean_h_minus_H_m": float(np.sum(a * dh[sel]) / np.sum(a)),
            }
        direction.append(entry)

    from aquisalt.grid import Grid
    from ._scenario import central_mask

    grid = Grid.from_config(config)
    well = config["forcing"]["wells"][0]
    holder["grid"] = grid
    holder["mask"] = central_mask(grid, well["x_m"], well["y_m"], t7["central_half_width_m"])
    run = run_scenario(config, t7["central_half_width_m"], keep_maps=True, extra_callback=extra)
    series = run["series"]
    rows = [
        {"time_day": t, "residual_kg": r, "relative_residual": g, "relative_residual_legacy": l,
         "relative_residual_to_total_mass": m, "gross_turnover_kg": gt}
        for t, r, g, l, m, gt in zip(series["time_day"], series["salt_residual_kg"], series["salt_relative_residual"],
                                     series["salt_relative_residual_legacy"],
                                     series["salt_relative_residual_to_total_mass"], series["salt_gross_turnover_kg"])
    ]
    reference = load_json(settings["t7_reference_json"])["runs"][settings["t7_label"]]
    physical = new_compare()
    outputs = [{k: v for k, v in o.items() if not k.endswith("_map_g_per_l") and k not in
                ("head_difference_map_m", "J_bottom_map_g_per_m2_day")} for o in run["outputs"]]
    compare(reference["outputs"], outputs, physical, "/outputs")
    for key in ("time_day", "c2_well_g_per_l", "water_residual_m3", "water_relative_residual", "salt_residual_kg",
                "salt_relative_residual_to_total_mass"):
        compare(reference["series"][key], series[key], physical, f"/series/{key}")
    maps = np.load(JSON_DIR / settings["t7_reference_maps"])
    map_diff = 0.0
    map_count = 0
    for out in run["outputs"]:
        for name in ("c1_map_g_per_l", "c2_map_g_per_l", "head_difference_map_m"):
            key = f"{settings['t7_label']}|{out['time_day']!r}|{name}"
            if key in maps.files:
                map_diff = max(map_diff, float(np.max(np.abs(maps[key] - np.asarray(out[name])))))
                map_count += 1
    legacy = new_compare()
    compare(reference["series"]["salt_relative_residual"], series["salt_relative_residual_legacy"], legacy)
    return {
        "rows": rows,
        "measures": measures(rows, settings["criterion"]),
        "physical_comparison_with_earlier_run": physical,
        "maps_compared": map_count,
        "maps_max_abs_difference": map_diff,
        "legacy_measure_against_earlier_relative_residual": legacy,
        "leakage_direction": direction,
        "cells_h_above_zs_max": run["balance_summary"]["max_cells_h_above_zs"],
        "steps_with_h_above_zs": run["balance_summary"]["steps_with_h_above_zs"],
        "wall_time_s": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Salt-balance denominators and leakage direction.")
    parser.add_argument("--config", default="t0_5a_balance.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t0_5a_balance.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t0_5a_balance.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t0_5a_balance", args.log)
    try:
        settings = load(args.config)
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            f4 = pool.submit(run_t4, settings)
            f7 = pool.submit(run_t7, settings)
            t4 = f4.result()
            t7 = f7.result()
        for name, r in (("T4", t4), ("T7 base", t7)):
            note(logger, f"{name}: measures {r['measures']}; physical {r['physical_comparison_with_earlier_run']}")
        note(logger, f"T7 base maps compared {t7['maps_compared']}, max abs diff {t7['maps_max_abs_difference']}")
        note(logger, f"T7 base leakage direction {t7['leakage_direction']}")
        result = {
            "description": settings["description"],
            "denominators": {
                "relative_residual": "|residual| / gross salt turnover of the step (package definition)",
                "relative_residual_legacy": "|residual| / well salt of the step if positive, otherwise total salt mass",
                "relative_residual_to_total_mass": "|residual| / total salt mass at the end of the step",
            },
            "criterion": settings["criterion"],
            "t4": t4,
            "t7_base": t7,
        }
        save(args.json, result, settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
