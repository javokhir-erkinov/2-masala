"""Series 20: arrival of 1 g/l at the well and at the monitoring point on three grids.

Cases c_window and d_heterogeneous_K1_and_window (seed 12345) on L1, L2, L3 (central cells 50, 25, 12.5 m).
The model setup is t16_gci.level_config with configs/t16_gci_v10.json (output days unchanged, so the time
steps are those of the stored runs); the run is _scenario.run_scenario, and extra_callback stores at every
time step the time, c2 of the well cell and c2 at the observation point 225 m east and 45 m north of the
well (bilinear between the four surrounding cell centres; the value and centre of the containing cell are
stored as well). Arrival: t0_5a_crossing.crossing on the per-step series. Check: c2 of the well of case d at
1825 and 7300 d must be bit-identical to t16_gci_v10.json. Grid convergence: t16_gci.gci.

Every finished run is cached (cached_call), so an interrupted run continues.
Output: results/json/t20_arrival_grids.json. Settings: configs/t20_audit_v09.json (arrival_grids).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, cached_call, close_logger, load, logger_for, note, save
from ._scenario import run_scenario
from .t0_5a_crossing import crossing
from .t16_gci import gci, level_config

YEAR_DAYS = 365.25


def observation_weights(grid: Grid, x: float, y: float) -> dict[str, Any]:
    xc, yc = grid.x_centres_m, grid.y_centres_m
    ix = int(np.searchsorted(xc, x, side="right") - 1)
    iy = int(np.searchsorted(yc, y, side="right") - 1)
    wx = (x - xc[ix]) / (xc[ix + 1] - xc[ix])
    wy = (y - yc[iy]) / (yc[iy + 1] - yc[iy])
    jo, io = grid.nearest_cell(x, y)
    return {"ix": ix, "iy": iy, "wx": float(wx), "wy": float(wy), "cell": [int(jo), int(io)],
            "cell_centre_m": [float(xc[io]), float(yc[jo])], "corner_centres_m": [[float(xc[ix]), float(yc[iy])], [float(xc[ix + 1]), float(yc[iy + 1])]]}


def run_case(config: dict[str, Any], half: float, offset: list[float]) -> dict[str, Any]:
    started = time.perf_counter()
    grid = Grid.from_config(config)
    well = config["forcing"]["wells"][0]
    j, i = grid.well_cell(well["x_m"], well["y_m"])
    x, y = float(well["x_m"]) + float(offset[0]), float(well["y_m"]) + float(offset[1])
    w = observation_weights(grid, x, y)
    ix, iy, wx, wy = w["ix"], w["iy"], w["wx"], w["wy"]
    jo, io = w["cell"]
    series: dict[str, list[float]] = {"time_day": [], "c2_well": [], "c2_observation": [], "c2_observation_cell": []}
    sublayers: list[int] = []

    def extra(step: dict[str, Any], salt: dict[str, Any], transport) -> None:
        c2 = transport.c2
        series["time_day"].append(float(salt["time_day"]))
        series["c2_well"].append(float(c2[j, i]))
        series["c2_observation"].append(float((1.0 - wy) * ((1.0 - wx) * c2[iy, ix] + wx * c2[iy, ix + 1])
                                              + wy * ((1.0 - wx) * c2[iy + 1, ix] + wx * c2[iy + 1, ix + 1])))
        series["c2_observation_cell"].append(float(c2[jo, io]))
        sublayers.append(int(salt["sublayers"]))

    run = run_scenario(config, half, keep_maps=False, extra_callback=extra)
    s = run["series"]
    values = {str(t): float(s["c2_well_g_per_l"][s["time_day"].index(float(t))]) for t in config["time"]["output_days"]}
    return {"series": series, "c2_well_at_output_days": values, "steps": len(series["time_day"]), "grid_shape": list(grid.shape),
            "well_cell": [int(j), int(i)], "well_cell_size_m": [float(grid.dx_m[i]), float(grid.dy_m[j])],
            "observation_point_m": [x, y], "observation": w, "max_sublayers": max(sublayers), "min_sublayers": min(sublayers),
            "balance_summary": run["balance_summary"], "wall_time_s": time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 20: arrival times on three grids.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    parser.add_argument("--levels", nargs="*", default=None, help="subset of levels (second run: L1)")
    parser.add_argument("--cache-dir", default=None, help="folder for the restart cache; default: cache_dir of the config (none)")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t20_audit_v09.json")
    q = settings["arrival_grids"]
    cache = q["cache_dir"] if args.cache_dir is None else args.cache_dir
    s16 = load(q["gci_config"])
    t9 = load(s16["scenario_config"])
    levels = {lv["label"]: lv for lv in s16["levels"]}
    use_levels = args.levels or q["levels"]
    half = float(s16["central_half_width_m"])
    logger = logger_for("t20_arrival", args.log_dir / f"{q['output']}.log")
    try:
        cases = {c["label"]: c for c in t9["cases"]}
        if int(t9["random_field"]["seed"]) != int(q["seed"]):
            raise ValueError("seed of t9_window.json differs from the config")
        jobs = {}
        with ProcessPoolExecutor(max_workers=args.processes or int(q["processes"])) as pool:
            for label in ("L3", "L2", "L1"):                    # longest first
                if label not in use_levels:
                    continue
                for case in q["cases"]:
                    cfg = level_config(s16, levels[label], cases[case], s16["output_days"])
                    jobs[(case, label)] = pool.submit(cached_call, cache or None, "t20_arrival", run_case, cfg, half, q["observation_offset_from_well_m"])
            runs = {}
            for k, f in jobs.items():
                runs[k] = f.result()
                note(logger, f"{k}: {runs[k]['steps']} steps, {runs[k]['wall_time_s']:.0f} s")
        stored = json.loads((JSON_DIR / q["gci_config"]).read_text(encoding="utf-8"))
        check = []
        for label in use_levels:
            r = runs.get((q["check"]["case"], label))
            if r is None:
                continue
            for day in q["check"]["days"]:
                old = stored["runs"][f"d|{label}"]["values"][str(day)]["c2_well_g_per_l"]
                new = r["c2_well_at_output_days"][str(day)]
                check.append({"level": label, "day": day, "stored": old, "new": new, "bit_identical": new == old})
        limit = float(q["limit_g_per_l"])
        table: dict[str, Any] = {}
        for (case, label), r in sorted(runs.items()):
            s = r["series"]
            well = crossing(s["time_day"], s["c2_well"], limit)
            obs = crossing(s["time_day"], s["c2_observation"], limit)
            cell = crossing(s["time_day"], s["c2_observation_cell"], limit)
            table.setdefault(q["case_keys"][case], {})[label] = {
                "well_day": well, "observation_day": obs, "observation_cell_day": cell,
                "lead_day": well - obs if well is not None and obs is not None else None,
                "lead_year": (well - obs) / YEAR_DAYS if well is not None and obs is not None else None,
                "well_year": well / YEAR_DAYS if well is not None else None, "observation_year": obs / YEAR_DAYS if obs is not None else None,
                "well_cell_size_m": r["well_cell_size_m"], "steps": r["steps"], "sublayers": [r["min_sublayers"], r["max_sublayers"]],
                "observation": r["observation"], "wall_time_s": r["wall_time_s"],
                "c2_well_at_output_days": r["c2_well_at_output_days"], "balance_summary": r["balance_summary"]}
        conv: dict[str, Any] = {}
        if all(lv in use_levels for lv in ("L1", "L2", "L3")):
            fs = float(s16["Fs"])
            for key, rows in table.items():
                h = [rows[lv]["well_cell_size_m"][0] for lv in ("L3", "L2", "L1")]
                conv[key] = {}
                for metric in ("well_day", "observation_day", "lead_day"):
                    phi = [rows[lv][metric] for lv in ("L3", "L2", "L1")]
                    if any(v is None for v in phi):
                        conv[key][metric] = {"phi": phi, "note": "no arrival on some grid"}
                        continue
                    g = gci(phi, h, fs)
                    monotone = g.get("oscillatory") is False
                    if not monotone:
                        for k in ("phi_extrapolated", "GCI_fine_percent", "GCI_32_percent", "asymptotic_ratio"):
                            g.pop(k, None)
                        g["note"] = "convergence not monotone: no Richardson value"
                    g["monotone"] = monotone
                    conv[key][metric] = g
        g45 = json.loads((JSON_DIR / "t0_5a_crossing_v10.json").read_text(encoding="utf-8"))["crossing"]
        grid45 = {q["case_keys"][c]: g45[f"t9_{c}_seed12345"]["crossing_day"] | {"lead_day": g45[f"t9_{c}_seed12345"]["lead_observation_over_well_day"]}
                  for c in q["cases"]}
        result = {"description": "arrival of 1 g/l at the well and at the monitoring point on L1-L3", "levels": use_levels,
                  "year_days": YEAR_DAYS, "check_against_t16_gci_v10": check, "all_bit_identical": all(c["bit_identical"] for c in check),
                  "arrival": table, "grid_convergence": conv, "grid45": grid45, "grid45_note": q["grid45"],
                  "series": {f"{q['case_keys'][c]}|{lv}": r["series"] for (c, lv), r in sorted(runs.items())}}
        name = q["output"] if args.levels is None else f"{q['output']}_{'_'.join(use_levels)}"
        save(args.out_dir / f"{name}.json", result, settings, started)
        for c in check:
            note(logger, str(c))
        for key, rows in table.items():
            for lv, r in rows.items():
                note(logger, f"{key}|{lv}: well {r['well_day']}, observation {r['observation_day']}, lead {r['lead_day']}")
        note(logger, f"{time.perf_counter() - started:.0f} s")
        if not result["all_bit_identical"]:
            note(logger, "CHECK FAILED: c2 of the well differs from t16_gci_v10.json")
            sys.exit(2)
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
