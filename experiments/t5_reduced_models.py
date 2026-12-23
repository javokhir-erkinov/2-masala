"""T5: reduced aquitard salt-exchange models in the base scenario (20 years).

Models M0, M1, M2, M2a (diagnostic), M3_equal, M3_double (aquisalt.reduced) run with the
same water solution, grid, time steps and M. Indicators at every output time:
lower-layer salt mass, J+ (kg/day over the domain), area-weighted mean c', c2 in the
well cell, J- (kg/day) split into q_L c'(b') = q_L c2 and the dispersive-diffusive part
J- - q_L c2, the signed relative difference from M0 (denominator the M0 value) and, for
every model, the cumulative salt-balance residual (the M3_double mass imbalance), in kg
and in % of the total salt mass and of the cumulative J+.

Output: results/json/t5_reduced_models.json, results/log/t5_reduced_models.log,
results/csv/t5_reduced_models.csv.
"""

from __future__ import annotations

import argparse
import copy
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.reduced import DEFINITIONS, run_reduced

from ._common import CONFIGS, JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save

ADVECTIVE_EXCHANGE = ("M0", "M2a")

INDICATORS = (
    "lower_mass_kg",
    "J_plus_kg_per_day",
    "cprime_mean_g_per_l",
    "c2_well_cell_g_per_l",
    "J_minus_kg_per_day",
    "J_minus_advective_kg_per_day",
    "J_minus_dispersive_kg_per_day",
)


def model_config(settings: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(load(settings["base_config"]))
    config["name"] = settings["name"]
    config["transport"] = copy.deepcopy(settings["transport"])
    config["time"] = copy.deepcopy(settings["time"])
    return config


def summarise(config: dict[str, Any], model: str, scheme: str | None) -> dict[str, Any]:
    config = copy.deepcopy(config)
    if scheme is not None:
        config["transport"]["aquitard_scheme"] = scheme
    started = time.perf_counter()
    run = run_reduced(config, model)
    area = np.asarray(run["area_m2"])
    j, i = run["well_cells"][0]
    rows = []
    for output in run["outputs"]:
        J_top = output["J_top_g_per_m2_day"]
        J_bottom = output["J_bottom_g_per_m2_day"]
        # q_L c'(b') = q_L c2 only where the exchange has an advective part (M0, M2a);
        # in M1, M2 and M3 the exchange is diffusive by definition.
        if model in ADVECTIVE_EXCHANGE:
            advective = output["qL_m_per_day"] * output["c2_g_per_l"]
        else:
            advective = np.zeros_like(output["c2_g_per_l"])
        masses = output["masses_kg"]
        total = masses["upper_kg"] + masses["lower_kg"] + masses["aquitard_kg"]
        cumulative = output["cumulative"]
        rows.append(
            {
                "time_day": output["time_day"],
                "lower_mass_kg": masses["lower_kg"],
                "upper_mass_kg": masses["upper_kg"],
                "aquitard_mass_kg": masses["aquitard_kg"],
                "J_plus_kg_per_day": float(np.sum(area * J_top)),
                "cprime_mean_g_per_l": float(np.sum(area * output["cprime_mean_g_per_l"]) / np.sum(area)),
                "c2_well_cell_g_per_l": float(output["c2_g_per_l"][j, i]),
                "J_minus_kg_per_day": float(np.sum(area * J_bottom)),
                "J_minus_advective_kg_per_day": float(np.sum(area * advective)),
                "J_minus_dispersive_kg_per_day": float(np.sum(area * (J_bottom - advective))),
                "cumulative_residual_kg": cumulative["residual_kg"],
                "cumulative_residual_percent_of_total_mass": 100.0 * cumulative["residual_kg"] / total,
                "cumulative_residual_percent_of_cumulative_J_plus": (
                    100.0 * cumulative["residual_kg"] / cumulative["J_top_kg"] if cumulative["J_top_kg"] != 0 else None
                ),
                "cumulative_J_plus_kg": cumulative["J_top_kg"],
                "cumulative_J_minus_kg": cumulative["J_bottom_kg"],
                "total_mass_kg": total,
            }
        )
    steps = run["steps"]
    return {
        "model": model,
        "aquitard_scheme": run["aquitard_scheme"],
        "aquitard_scheme_role": "comparison" if run["aquitard_scheme"] == "upwind" else "standard",
        "aquitard_M_rule": run["aquitard_M_rule"],
        "steps": len(steps),
        "max_step_residual_kg": max(abs(s["residual_kg"]) for s in steps),
        "max_step_relative_residual_to_total_mass": max(abs(s["residual_kg"]) / s["total_mass_kg"] for s in steps),
        "max_salt_relative_linear_residual": max(s["salt_relative_linear_residual"] for s in steps),
        "min_concentration_g_per_l": min(s["min_concentration_g_per_l"] for s in steps),
        "max_water_cell_consistency_residual": max(s["water_cell_consistency_residual"] for s in steps),
        "rows": rows,
        "wall_time_s": time.perf_counter() - started,
    }


def water_scope(config: dict[str, Any]) -> dict[str, Any]:
    """Count of cells with h > zs at every step (the water solution is common to all models)."""
    from aquisalt.flow import FlowModel
    from aquisalt.grid import Grid

    grid = Grid.from_config(config)
    zs = np.broadcast_to(np.asarray(config["fields"]["zs_m"], dtype=float), grid.shape)
    counts = []
    times = []
    for step in FlowModel(config).iterate_steps(transport_fluxes=False):
        times.append(step["time_day"])
        counts.append(int(np.count_nonzero(np.asarray(step["h"]).reshape(grid.shape) > zs)))
    return {
        "time_day": times,
        "cells_h_above_zs": counts,
        "max_cells_h_above_zs": max(counts),
        "steps_with_h_above_zs": sum(c > 0 for c in counts),
        "within_model_scope_h_le_zs": max(counts) == 0,
    }


def differences(runs: dict[str, Any]) -> dict[str, Any]:
    reference = runs["M0"]["rows"]
    table = {}
    for key, run in runs.items():
        if key == "M0":
            continue
        table[key] = [
            {
                "time_day": row["time_day"],
                **{
                    name: ((row[name] - base[name]) / base[name] if base[name] != 0 else None)
                    for name in INDICATORS
                },
            }
            for row, base in zip(run["rows"], reference)
        ]
    return table


def write_csv(path: Path, runs: dict[str, Any], relative: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        names = list(INDICATORS) + ["cumulative_residual_kg", "cumulative_residual_percent_of_total_mass"]
        writer.writerow(["model", "time_day"] + names + [f"rel_{n}" for n in INDICATORS])
        for key, run in runs.items():
            for index, row in enumerate(run["rows"]):
                rel = relative.get(key, [None] * len(run["rows"]))[index]
                writer.writerow(
                    [key, repr(row["time_day"])]
                    + [repr(row[n]) for n in names]
                    + ["" if rel is None or rel[n] is None else repr(rel[n]) for n in INDICATORS]
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="T5: reduced models in the base scenario.")
    parser.add_argument("--config", default="t5_reduced_models.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t5_reduced_models.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t5_reduced_models.log")
    parser.add_argument("--csv", type=Path, default=ROOT / "results/csv" / "t5_reduced_models.csv")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t5", args.log)
    try:
        settings = load(args.config)
        config = model_config(settings)
        jobs = {model: (model, None) for model in settings["models"]}
        if settings.get("comparison_upwind_M0"):
            jobs["M0_upwind"] = ("M0", "upwind")
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {key: pool.submit(summarise, config, model, scheme) for key, (model, scheme) in jobs.items()}
            scope_future = pool.submit(water_scope, config)
            runs = {}
            for key in jobs:
                runs[key] = futures[key].result()
                last = runs[key]["rows"][-1]
                note(
                    logger,
                    f"T5 {key}: M={runs[key]['aquitard_M_rule']['M_used']} lower mass {last['lower_mass_kg']:.6e} kg, "
                    f"J+ {last['J_plus_kg_per_day']:.6e} kg/day, cumulative residual {last['cumulative_residual_kg']:.6e} kg "
                    f"({runs[key]['wall_time_s']:.0f} s)",
                )
            scope = scope_future.result()
            note(logger, f"T5 water: max cells with h > zs {scope['max_cells_h_above_zs']}, "
                 f"steps with h > zs {scope['steps_with_h_above_zs']}")
        relative = differences(runs)
        result = {
            "description": settings["description"],
            "definitions": DEFINITIONS,
            "relative_difference_definition": "(X_model - X_M0) / X_M0, signed",
            "indicators": list(INDICATORS),
            "runs": runs,
            "relative_to_M0": relative,
            "water_scope_h_above_zs": scope,
            "notes": settings["notes"],
        }
        save(args.json, result, config, started)
        write_csv(args.csv, runs, relative)
        note(logger, f"written to {args.json} and {args.csv}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
