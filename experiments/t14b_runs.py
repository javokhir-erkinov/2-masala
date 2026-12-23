"""Series 14b: the runs that the 2D analysis needs and that no cache holds.

Stage salt   thin_b01 (configs/t14b_thin_b01.json, M0, M1, M2, 20 years) and M0 of b0.5_fK0.01 for
             2 years with c1 stored (check of the c1 recovery), both with t14a_runs.run_fields.
             A condition that fails is recorded and the parameters are not changed.
Stage water  the water problem alone for every variant and the base scenario: b1 = h - z1, the water
             Q_in that enters the upper cell (value of the output step and time mean), h, H, q_L.
             Refused if the density option is on, because the flow then depends on the salt.
Stage long   M0 of the three b' = 0.5 m variants for 20 years; only if the recovery check requires it.

Every finished run is pickled in --cache-dir. Output: results/json/t14b_thin_b01.json (stage salt),
t14b_water.json (stage water).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

from aquisalt.flow import FlowModel

from ._common import JSON_DIR, LOG_DIR, cached_call, close_logger, load, logger_for, note, save
from .t14a_runs import run_fields, stage_configs, thin_configs


def old_configs(settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Configurations of the series 11a variants, as stored with their results."""
    stored = json.loads((JSON_DIR / settings["source_result"]).read_text(encoding="utf-8"))
    return {v: stored["configs_used"][v] for v in stored["variants"] if not v.endswith(settings["exclude_suffix"])}


def thin_b01_config(settings: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    own = load(settings["thin_b01_config"])
    configs, derived = thin_configs(own)
    (config,) = configs.values()
    return own, config, derived


def recovery_config(settings: dict[str, Any]) -> dict[str, Any]:
    q = settings["c1_recovery_check"]
    config = copy.deepcopy(old_configs(settings)[q["variant"]])
    config["time"]["output_days"] = [float(x) for x in q["output_days"]]
    return config


def all_configs(settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every variant of the 2D analysis and the base scenario."""
    configs = old_configs(settings)
    configs |= thin_configs(load(settings["thin_config"]))[0]
    configs["thin_b01"] = thin_b01_config(settings)[1]
    configs["base"] = stage_configs("base")[1]["base"]
    return configs


def lateral_inflow(fluxes: dict[str, np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Sum of the positive flows through the lateral faces of every upper cell, m3/day."""
    east, north = fluxes["upper_east_face_m3_per_day"], fluxes["upper_north_face_m3_per_day"]
    total = np.zeros(shape)
    total[:, 1:] += np.maximum(east, 0.0)
    total[:, :-1] += np.maximum(-east, 0.0)
    total[1:, :] += np.maximum(north, 0.0)
    total[:-1, :] += np.maximum(-north, 0.0)
    total[:, 0] += np.maximum(fluxes["upper_west_boundary_m3_per_day"], 0.0)
    total[:, -1] += np.maximum(fluxes["upper_east_boundary_m3_per_day"], 0.0)
    total[0, :] += np.maximum(fluxes["upper_south_boundary_m3_per_day"], 0.0)
    total[-1, :] += np.maximum(fluxes["upper_north_boundary_m3_per_day"], 0.0)
    return total


def water_fields(config: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    flow = FlowModel(config)
    if flow.density is not None:
        raise ValueError("the density option is on: the water solution depends on the salt")
    shape, area = flow.grid.shape, flow.grid.area_m2
    outputs, worst, cumulative, elapsed = [], 0.0, np.zeros(shape), 0.0
    for step in flow.iterate_steps(transport_fluxes=True):
        worst = max(worst, abs(float(step["log"]["relative_balance_residual"])))
        f = step["fluxes"]
        qL = np.asarray(f["qL_m_per_day"]).reshape(shape)
        parts = {"recharge": np.asarray(f["recharge_m3_per_day"]) / area, "lateral": lateral_inflow(f, shape) / area,
                 "leakage_up": np.maximum(-qL, 0.0)}
        entering = sum(parts.values())
        cumulative += step["dt_day"] * entering
        elapsed += step["dt_day"]
        if step["is_output"]:
            h, H = np.asarray(step["h"]).reshape(shape), np.asarray(step["H"]).reshape(shape)
            outputs.append({"time_day": step["time_day"], "h_m": h.copy(), "H_m": H.copy(), "qL_m_per_day": qL.copy(),
                            "b1_m": (h - flow.z1).copy(), "Q_in_m_per_day": entering.copy(), "Q_in_mean_m_per_day": cumulative / elapsed,
                            "evaporation_m_per_day": np.asarray(f["evaporation_m3_per_day"]) / area,
                            **{f"Q_in_{k}_m_per_day": v.copy() for k, v in parts.items()}})
    return {"outputs": outputs, "area_m2": area.copy(), "max_water_relative_residual": worst, "wall_time_s": time.perf_counter() - started}


def salt_run(cache_dir: str, variant: str, model: str, config: dict[str, Any]) -> dict[str, Any]:
    return cached_call(cache_dir, f"t14b_{variant}_{model}", run_fields, config, model)


def water_run(cache_dir: str, variant: str, config: dict[str, Any]) -> dict[str, Any]:
    return cached_call(cache_dir, f"t14b_water_{variant}", water_fields, config)


def salt_stage(settings: dict[str, Any], args, started: float, logger) -> None:
    own, config, derived = thin_b01_config(settings)
    check = settings["c1_recovery_check"]
    jobs = {("thin_b01", m): config for m in own["models"]} | {(f"recovery_{check['variant']}", "M0"): recovery_config(settings)}
    rows: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(salt_run, args.cache_dir, v, m, c): (v, m) for (v, m), c in jobs.items()}
        for done in as_completed(futures):
            v, m = futures[done]
            r = done.result()
            rows.setdefault(v, {})[m] = {k: r[k] for k in r if isinstance(r[k], (int, float))} | {"M_initial": r["aquitard_M_rule"]["M_initial"]}
            note(logger, f"{v} {m}: steps {r['steps']}, M {r['M_final']}, water {r['max_water_relative_residual']:.2e}, "
                 f"salt {r['max_salt_relative_residual']:.2e}, H above roof {r['min_confined_margin_m']:.3f} m, "
                 f"zs - h {r['min_surface_margin_m']:.3f} m ({r['wall_time_s']:.0f} s)")
    limit = float(own["balance_limit"])
    ok = {v: {"confined_every_step": all(r["steps_unconfined"] == 0 for r in x.values()),
              "h_below_surface_every_step": all(r["steps_above_surface"] == 0 for r in x.values()),
              "balances_within_limit": all(max(r["max_water_relative_residual"], r["max_salt_relative_residual"]) <= limit for r in x.values())}
          for v, x in sorted(rows.items())}
    B = math.sqrt(float(config["fields"]["T2_m2_per_day"]) * float(config["fields"]["bprime_m"]) / float(config["fields"]["Kprime_m_per_day"]))
    save(JSON_DIR / "t14b_thin_b01.json",
         {"description": own["description"], "derived": derived,
          "geometry": {"leakage_factor_B_m": B, "half_width_over_B": 0.5 * float(config["domain"]["length_x_m"]) / B},
          "conditions_hold": ok, "runs": {v: {m: rows[v][m] for m in sorted(rows[v])} for v in sorted(rows)},
          "configs_used": {v: c for (v, _), c in jobs.items()}}, own, started)
    note(logger, f"conditions {ok}")


def water_stage(settings: dict[str, Any], args, started: float, logger) -> None:
    configs, rows = all_configs(settings), {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(water_run, args.cache_dir, v, c): v for v, c in configs.items()}
        for done in as_completed(futures):
            v, r = futures[done], done.result()
            rows[v] = {"outputs": [o["time_day"] for o in r["outputs"]], "max_water_relative_residual": r["max_water_relative_residual"], "wall_time_s": r["wall_time_s"]}
            note(logger, f"water {v}: residual {r['max_water_relative_residual']:.2e} ({r['wall_time_s']:.0f} s)")
    save(JSON_DIR / "t14b_water.json", {"description": "water problem alone for the local quantities of the upper aquifer", "density_option": False,
                                        "runs": {v: rows[v] for v in configs}}, settings, started)


def long_stage(settings: dict[str, Any], args, started: float, logger) -> None:
    configs = {v: c for v, c in old_configs(settings).items() if v.startswith("b0.5")}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(salt_run, args.cache_dir, v, "M0", c): v for v, c in configs.items()}
        for done in as_completed(futures):
            r = done.result()
            note(logger, f"{futures[done]} M0: salt {r['max_salt_relative_residual']:.2e} ({r['wall_time_s']:.0f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14b: runs of the 2D analysis.")
    parser.add_argument("--stage", choices=("salt", "water", "long"), required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load("t14b_indicator_2d.json")
    logger = logger_for(f"t14b_{args.stage}", LOG_DIR / f"t14b_{args.stage}.log")
    try:
        {"salt": salt_stage, "water": water_stage, "long": long_stage}[args.stage](settings, args, started, logger)
        note(logger, f"stage {args.stage} finished ({time.perf_counter() - started:.0f} s)")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
