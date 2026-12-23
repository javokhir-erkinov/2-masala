"""Series 14a: coupled 2D runs that keep the quantities of the single indicator.

Same loop as t18_2d_check.run_columns (aquisalt.reduced models on the common water solution), plus
  c1 and c2 of every column at the output times;
  time integrals per column of J+ A, max(J+, 0) A, J- A and max(J-, 0) A where q_L > 0 (kg);
  c2 of the well cell at every step;
  water conditions at every step: smallest H - (z1 - b') (confined) and zs - h.
A condition that fails or a balance residual above the limit is recorded, never repaired.

Stage thin: the thin lower aquifer of configs/t14a_thin_b2.json. Stage base: the base scenario of
configs/t14a_base_models.json. Every finished run is pickled in --cache-dir.

Output: results/json/t14a_thin_b2.json or t14a_base_runs.json (settings, conditions, balances).
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

from aquisalt.coupling import water_consistency
from aquisalt.flow import FlowModel
from aquisalt.reduced import ReducedTransportModel

from ._common import JSON_DIR, LOG_DIR, cached_call, close_logger, load, logger_for, note, save
from .t5_reduced_models import model_config


def run_fields(config: dict[str, Any], model: str) -> dict[str, Any]:
    started = time.perf_counter()
    flow = FlowModel(config)
    transport = ReducedTransportModel(config, flow.grid, model=model)
    grid = flow.grid
    shape, area = grid.shape, grid.area_m2
    roof = flow.z1 - np.broadcast_to(np.asarray(config["fields"]["bprime_m"], dtype=float), shape)
    sums = {k: np.zeros(shape) for k in ("cum_J_top_kg", "cum_J_top_positive_kg", "cum_J_bottom_kg", "cum_J_bottom_positive_down_kg")}
    worst = {"water": 0.0, "salt": 0.0, "water_cell": 0.0, "salt_linear": 0.0}
    margin = {"confined_m": math.inf, "surface_m": math.inf}
    over = {"water": 0, "salt": 0, "unconfined": 0, "above_surface": 0}
    j, i = grid.well_cell(config["forcing"]["wells"][0]["x_m"], config["forcing"]["wells"][0]["y_m"])
    outputs, well_time, well_c2, min_c, steps = [], [], [], math.inf, 0
    for step in flow.iterate_steps(transport_fluxes=True):
        consistency = water_consistency(flow, step)
        salt = transport.advance(step)
        balance, dt = salt["salt_balance"], salt["dt_day"]
        top = salt["J_top_g_per_m2_day"].reshape(shape)          # (g/l)(m/day) = kg/(m2 day)
        bottom = salt["J_bottom_g_per_m2_day"].reshape(shape)
        qL = step["fluxes"]["qL_m_per_day"].reshape(shape)
        sums["cum_J_top_kg"] += dt * top * area
        sums["cum_J_top_positive_kg"] += dt * np.maximum(top, 0.0) * area
        sums["cum_J_bottom_kg"] += dt * bottom * area
        sums["cum_J_bottom_positive_down_kg"] += dt * np.where(qL > 0, np.maximum(bottom, 0.0), 0.0) * area
        h, H = np.asarray(step["h"]).reshape(shape), np.asarray(step["H"]).reshape(shape)
        confined, surface = float((H - roof).min()), float((flow.zs - h).min())
        margin["confined_m"], margin["surface_m"] = min(margin["confined_m"], confined), min(margin["surface_m"], surface)
        over["unconfined"] += confined <= 0.0
        over["above_surface"] += surface < 0.0
        water_rel, salt_rel = abs(float(step["log"]["relative_balance_residual"])), abs(float(balance["relative_residual"]))
        worst["water"], worst["salt"] = max(worst["water"], water_rel), max(worst["salt"], salt_rel)
        worst["water_cell"] = max(worst["water_cell"], float(consistency))
        worst["salt_linear"] = max(worst["salt_linear"], float(salt["relative_linear_residual"]))
        over["water"] += water_rel > 1e-10
        over["salt"] += salt_rel > 1e-10
        min_c = min(min_c, float(salt["min_concentration_g_per_l"]))
        well_time.append(salt["time_day"])
        well_c2.append(float(transport.c2[j, i]))
        steps += 1
        if step["is_output"]:
            outputs.append({"time_day": salt["time_day"], "c1_g_per_l": transport.c1.copy(), "c2_g_per_l": transport.c2.copy(),
                            "qL_m_per_day": qL.copy(), "J_top_g_per_m2_day": top.copy(), "J_bottom_g_per_m2_day": bottom.copy(),
                            "h_m": h.copy(), "H_m": H.copy(), "masses_kg": transport.masses(step["h"], step["H"]),
                            **{k: v.copy() for k, v in sums.items()}})
    return {"model": model, "outputs": outputs, "area_m2": area.copy(), "steps": steps, "h0_minus_z1_m": (flow.h0 - flow.z1).copy(),
            "x_m": np.asarray(grid.x_centres_m).copy(), "y_m": np.asarray(grid.y_centres_m).copy(), "well_cells": [(j, i)],
            "well_time_day": well_time, "well_c2_g_per_l": well_c2, "max_water_relative_residual": worst["water"],
            "max_salt_relative_residual": worst["salt"], "max_water_cell_consistency_residual": worst["water_cell"],
            "max_salt_relative_linear_residual": worst["salt_linear"], "steps_water_relative_residual_gt_1e-10": over["water"],
            "steps_salt_relative_residual_gt_1e-10": over["salt"], "min_confined_margin_m": margin["confined_m"],
            "min_surface_margin_m": margin["surface_m"], "steps_unconfined": over["unconfined"],
            "steps_above_surface": over["above_surface"], "min_concentration_g_per_l": min_c,
            "aquitard_M_rule": transport.sublayer_report(), "M_final": int(transport.sublayers),
            "wall_time_s": time.perf_counter() - started}


def thin_configs(settings: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Variants of section 6; every changed value follows from the base configuration."""
    base = model_config(load(settings["base_salt_config"]))
    f, t = base["fields"], base["transport"]["fields"]
    b2 = float(settings["b2_m"])
    factor = b2 / float(t["b2_m"])
    K2 = float(f["T2_m2_per_day"]) / float(t["b2_m"])
    derived = {"K2_m_per_day": K2, "T2_m2_per_day": K2 * b2, "S2": float(f["S2"]) * factor,
               "Q2_m3_per_day": float(base["forcing"]["wells"][0]["rate_m3_per_day"]) * factor,
               "R_v": float(t["nprime"]) * float(settings["bprime_m"]) / (float(t["n2"]) * b2)}
    for k, v in settings["expected_values"].items():
        if abs(derived[k] / v - 1.0) > 1e-12:
            raise ValueError(f"{k}: {derived[k]} from the base configuration, {v} expected")
    result = {}
    for K in settings["Kprime_m_per_day"]:
        config = model_config(load(settings["base_salt_config"]))
        config["name"] = f"{settings['name']}_K{K:g}"
        config["fields"] |= {"bprime_m": float(settings["bprime_m"]), "Kprime_m_per_day": float(K),
                             "T2_m2_per_day": derived["T2_m2_per_day"], "S2": derived["S2"]}
        config["transport"]["fields"]["b2_m"] = b2
        config["forcing"]["wells"][0]["rate_m3_per_day"] = derived["Q2_m3_per_day"]
        config["time"]["output_days"] = [float(x) for x in settings["output_days"]]
        result[f"thin_K{K:g}"] = config
    return result, derived


def stage_configs(stage: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    if stage == "thin":
        settings = load("t14a_thin_b2.json")
        configs, derived = thin_configs(settings)
        return settings, configs, derived
    settings = load("t14a_base_models.json")
    return settings, {"base": model_config(load(settings["base_salt_config"]))}, {}


def cached_fields(cache_dir: str | None, variant: str, model: str, config: dict[str, Any]) -> dict[str, Any]:
    return cached_call(cache_dir, f"t14a_{variant}_{model}", run_fields, config, model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14a: coupled runs of sections 6 and 7.")
    parser.add_argument("--stage", choices=("thin", "base"), required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    settings, configs, derived = stage_configs(args.stage)
    logger = logger_for(f"t14a_{args.stage}", LOG_DIR / f"t14a_{args.stage}.log")
    try:
        rows: dict[str, dict[str, Any]] = {v: {} for v in configs}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(cached_fields, args.cache_dir, v, m, configs[v]): (v, m) for v in configs for m in settings["models"]}
            for done in as_completed(futures):
                v, m = futures[done]
                r = done.result()
                rows[v][m] = {k: r[k] for k in r if isinstance(r[k], (int, float))} | {"M_initial": r["aquitard_M_rule"]["M_initial"]}
                note(logger, f"{v} {m}: steps {r['steps']}, M {r['M_final']}, water {r['max_water_relative_residual']:.2e}, "
                     f"salt {r['max_salt_relative_residual']:.2e}, H above roof {r['min_confined_margin_m']:.3f} m, "
                     f"zs - h {r['min_surface_margin_m']:.3f} m ({r['wall_time_s']:.0f} s)")
        rows = {v: {m: rows[v][m] for m in settings["models"]} for v in rows}
        extra = {}
        for v, c in configs.items():
            B = math.sqrt(float(c["fields"]["T2_m2_per_day"]) * float(c["fields"]["bprime_m"]) / float(c["fields"]["Kprime_m_per_day"]))
            extra[v] = {"leakage_factor_B_m": B, "half_width_over_B": 0.5 * float(c["domain"]["length_x_m"]) / B}
        limit = float(settings.get("balance_limit", 1e-10))
        ok = {v: {"confined_every_step": all(r["steps_unconfined"] == 0 for r in x.values()),
                  "h_below_surface_every_step": all(r["steps_above_surface"] == 0 for r in x.values()),
                  "balances_within_limit": all(max(r["max_water_relative_residual"], r["max_salt_relative_residual"]) <= limit for r in x.values())}
              for v, x in rows.items()}
        name = {"thin": "t14a_thin_b2.json", "base": "t14a_base_runs.json"}[args.stage]
        save(JSON_DIR / name, {"description": settings["description"], "derived": derived, "geometry": extra, "conditions_hold": ok,
                               "runs": rows, "configs_used": configs}, settings, started)
        note(logger, f"conditions {ok}; written {name}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
