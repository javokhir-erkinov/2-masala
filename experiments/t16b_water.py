"""T16b: remaining questions of the water part (configs/t16b_water.json).

1. Grid order from successive differences of the stored results in water_1a_convergence.json (same time steps on
   all grids, so the time error cancels in the difference): p = log2(|s_50 - s_25| / |s_25 - s_12.5|),
   Theis and Hantush, r = 200, 500, 1000 m, t = 1, 10, 100 days (stored JSON, no new run).
2. Hantush with the central uniform region 6 x 6 km instead of 2 x 2 km, grids 50, 25, 12.5 m:
   the same p. If p moves to 2, the order loss at 500 and 1000 m comes from the graded grid.
3. The early unsteady part (t = 0.002 ... 0.02 days) only if those times are in the stored
   JSON; no new run otherwise.
4. Time error of implicit Euler against the step growth ratio g (Theis, 25 m grid, first
   step as in water_1a_convergence.json): reference by Richardson from the two smallest g with an error
   proportional to (g - 1); relative time error |s_g - s_ref| / s_ref.
The numerical drawdown at r is the mean of the four cells on the axes through the well
(as in water_1a_convergence.json). Output: results/json/t16b_water.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.flow import run_simulation
from aquisalt.grid import Grid
from aquisalt.params import load_config

from ._common import CONFIGS, JSON_DIR, LOG_DIR, cached_call, close_logger, load, logger_for, note, save


def drawdowns(config: dict[str, Any], radii: list[float], times: list[float]) -> dict[str, Any]:
    started = time.perf_counter()
    grid = Grid.from_config(config)
    result = run_simulation(config, store_fluxes=False)
    well = config["forcing"]["wells"][0]
    wr, wc = grid.nearest_cell(float(well["x_m"]), float(well["y_m"]))
    H0 = float(config["initial"]["H_m"])
    out = {}
    by_time = {float(o["time_day"]): np.asarray(o["H_m"], dtype=float) for o in result["outputs"]}
    for t in times:
        H = by_time[float(t)]
        for r in radii:
            row, col = grid.nearest_cell(float(well["x_m"]) + r, float(well["y_m"]))
            k = col - wc
            assert abs(float(grid.x_centres_m[col]) - float(well["x_m"]) - r) < 1e-6, (r, grid.x_centres_m[col])
            out[f"{r:g}|{t:g}"] = H0 - float(np.mean([H[wr, wc + k], H[wr, wc - k], H[wr + k, wc], H[wr - k, wc]]))
    return {"drawdown_m": out, "grid_shape": list(grid.shape), "steps": len(result["steps"]),
            "max_relative_water_balance_residual": max(float(s["relative_balance_residual"]) for s in result["steps"]),
            "wall_time_s": time.perf_counter() - started}


def order(s: list[float]) -> dict[str, Any]:
    d1, d2 = s[0] - s[1], s[1] - s[2]
    return {"s_m": s, "diff_coarse_m": d1, "diff_fine_m": d2,
            "p": math.log2(abs(d1) / abs(d2)) if d1 != 0 and d2 != 0 else None, "monotone": d1 * d2 > 0}


def item1(settings: dict[str, Any]) -> dict[str, Any]:
    with (JSON_DIR / settings["stored_json"]).open(encoding="utf-8") as stream:
        stored = json.load(stream)
    out = {}
    for kind in ("theis", "hantush"):
        rows = {}
        for r in settings["radii_m"]:
            for t in settings["times_day"]:
                s = []
                for dx in settings["item1_grids_m"]:
                    rec = next(x for x in stored["cases"][f"{kind}_dx{dx:g}"]["records"] if x["r_m"] == r and x["t_day"] == t)
                    s.append(float(rec["numerical_drawdown_m"]))
                rows[f"{r:g}|{t:g}"] = order(s)
        out[kind] = rows
    return out


def item3(settings: dict[str, Any]) -> dict[str, Any]:
    with (JSON_DIR / settings["stored_json"]).open(encoding="utf-8") as stream:
        stored = json.load(stream)
    times = sorted({float(x["t_day"]) for case in stored["cases"].values() for x in case["records"]})
    wanted = [float(t) for t in settings["item3_times_day"]]
    present = [t for t in wanted if t in times]
    return {"stored_times_day": times, "requested_times_day": wanted, "present": present,
            "done": bool(present), "note": "no new run: the requested times are not in the stored JSON"
            if not present else "values in the stored JSON"}


def item2_config(settings: dict[str, Any], dx: float) -> dict[str, Any]:
    it = settings["item2"]
    config = load_config(CONFIGS / it["config_pattern"].format(spacing=f"{dx:g}".replace(".", "_")))
    config["name"] = f"t16b_hantush_6km_dx{dx:g}"
    for key in ("dx_m", "dy_m"):
        config["domain"][key]["central_width_m"] = float(it["central_width_m"])
    return config


def item4_config(settings: dict[str, Any], g: float) -> dict[str, Any]:
    it = settings["item4"]
    config = load_config(CONFIGS / it["config"])
    config["name"] = f"t16b_theis_g{g:g}"
    config["time"]["step_schedule"] = {"type": "geometric", "first_step_day": float(it["first_step_day"]), "growth_ratio": g}
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="T16b.")
    parser.add_argument("--config", default="t16b_water.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t16b_water.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t16b_water.log")
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t16b", args.log)
    try:
        settings = load(args.config)
        radii, times = settings["radii_m"], settings["times_day"]
        r1 = item1(settings)
        r3 = item3(settings)
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            f2 = {dx: pool.submit(cached_call, args.cache_dir, "t16b_h6", drawdowns, item2_config(settings, dx), radii, times)
                  for dx in settings["item2"]["spacings_m"]}
            f4 = {g: pool.submit(cached_call, args.cache_dir, "t16b_g", drawdowns, item4_config(settings, g), radii, times)
                  for g in settings["item4"]["growth_ratios"]}
            runs2 = {dx: f.result() for dx, f in f2.items()}
            runs4 = {g: f.result() for g, f in f4.items()}
        r2 = {"runs": {f"{dx:g}": v for dx, v in runs2.items()}, "orders": {}}
        for key in runs2[settings["item2"]["spacings_m"][0]]["drawdown_m"]:
            r2["orders"][key] = order([runs2[dx]["drawdown_m"][key] for dx in settings["item2"]["spacings_m"]])
        gs = sorted(settings["item4"]["growth_ratios"])
        ga, gb = gs[0], gs[1]
        r4: dict[str, Any] = {"runs": {f"{g:g}": v for g, v in runs4.items()}, "relative_time_error": {}, "max_over_points": {}}
        for key in runs4[ga]["drawdown_m"]:
            sa, sb = runs4[ga]["drawdown_m"][key], runs4[gb]["drawdown_m"][key]
            ref = (sa * (gb - 1.0) - sb * (ga - 1.0)) / (gb - ga)
            r4["relative_time_error"][key] = {f"{g:g}": abs(runs4[g]["drawdown_m"][key] - ref) / ref for g in gs}
            r4["relative_time_error"][key]["reference_m"] = ref
            s = {g: runs4[g]["drawdown_m"][key] for g in gs}
            r4["relative_time_error"][key]["ratio_check"] = ((s[gs[1]] - s[gs[0]]) / (s[gs[2]] - s[gs[1]])
                                                             if s[gs[2]] != s[gs[1]] else None)
        for g in gs:
            r4["max_over_points"][f"{g:g}"] = max(v[f"{g:g}"] for v in r4["relative_time_error"].values())
        target = float(settings["item4"]["target_relative_error"])
        passing = [g for g in gs if g != ga and r4["max_over_points"][f"{g:g}"] < target]
        r4["largest_ratio_below_target"] = max(passing) if passing else None
        r4["target_relative_error"] = target
        r4["ratio_check_definition"] = ("(s(g2) - s(g1)) / (s(g3) - s(g2)) for the three smallest g; about "
                                        "(g2 - g1)/(g3 - g2) if the error is proportional to (g - 1)")
        result = {"description": settings["description"], "item1_stored_orders": r1, "item2_hantush_6km": r2,
                  "item3_early_times": r3, "item4_time_step_growth": r4}
        note(logger, f"item1 {json.dumps(r1)[:400]}")
        note(logger, f"item2 {json.dumps(r2['orders'])[:400]}")
        note(logger, f"item4 {r4['max_over_points']} -> {r4['largest_ratio_below_target']}")
        save(args.json, result, settings, started)
        note(logger, f"written {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
