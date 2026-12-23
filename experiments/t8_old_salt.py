"""T8: old salt in the aquitard, 50 years, well on and off.

Variants (configs/t8_old_salt.json): initial aquitard concentration c'_0, well on/off.
Indicators: fraction of the initial aquitard salt still in the aquitard, salt that left
the aquitard downward (sum of tau A max(J-, 0)) and upward (sum of tau A max(-J+, 0)),
both also net, c2 in the well cell and the central mean, and the first time after the
maximum at which c2 falls below 1.1 c2(0) (step end time, no interpolation; null if
c2 never rose above it or did not fall back within 50 years).

Output: results/json/t8_old_salt.json (+ _maps.npz), results/log/t8_old_salt.log, results/csv/t8_old_salt.csv.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from ._scenario import build, first_time_below_after_peak, pop_maps, run_scenario, save_maps


def run_variant(settings: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    config = build(settings, variant["overrides"])
    run = run_scenario(config, settings["central_half_width_m"], keep_maps=True)
    run.pop("grid")
    run.pop("mask")
    run.pop("cum_J_minus_down_map_kg")
    run.pop("cum_J_minus_net_map_kg")
    series = run["series"]
    # Initial aquitard mass: n' b' c'_0 A summed (uniform fields of the configuration).
    fields = config["transport"]["fields"]
    grid = Grid.from_config(config)
    initial_aquitard = float(np.sum(grid.area_m2) * fields["nprime"] * config["fields"]["bprime_m"]
                             * config["transport"]["initial"]["cprime_g_per_l"])
    c2_0 = config["transport"]["initial"]["c2_g_per_l"]
    threshold = settings["c2_return_factor"] * c2_0
    times = series["time_day"]
    for out in run["outputs"]:
        out["aquitard_fraction_of_initial"] = out["aquitard_mass_kg"] / initial_aquitard
    run["initial_aquitard_mass_kg"] = initial_aquitard
    run["c2_threshold_g_per_l"] = threshold
    result = {}
    for key in ("c2_well_g_per_l", "c2_central_mean_g_per_l"):
        values = series[key]
        exceeded = max(values) >= threshold
        result[key] = {
            "max_g_per_l": max(values),
            "time_of_max_day": float(times[int(np.argmax(values))]),
            "exceeded_threshold": bool(exceeded),
            "first_time_below_threshold_after_max_day": first_time_below_after_peak(times, values, threshold) if exceeded else None,
        }
    run["c2_return"] = result
    keep = ("time_day", "c2_well_g_per_l", "c2_central_mean_g_per_l", "aquitard_mass_kg", "water_residual_m3",
            "water_relative_residual", "salt_residual_kg", "salt_relative_residual", "salt_relative_residual_to_total_mass",
            "salt_relative_residual_legacy", "cells_h_above_zs")
    stride = max(1, len(times) // 400)
    run["series"] = {k: (v if k.startswith(("water", "salt", "cells")) else v[::stride]) for k, v in series.items() if k in keep}
    run["series_stride_for_concentrations"] = stride
    run.update({"label": variant["label"], "cprime0_g_per_l": variant["cprime0_g_per_l"], "well_on": variant["well_on"],
                "wall_time_s": time.perf_counter() - started})
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="T8: old salt in the aquitard.")
    parser.add_argument("--config", default="t8_old_salt.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t8_old_salt.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t8_old_salt.log")
    parser.add_argument("--csv", type=Path, default=ROOT / "results/csv" / "t8_old_salt.csv")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t8", args.log)
    try:
        settings = load(args.config)
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {v["label"]: pool.submit(run_variant, settings, v) for v in settings["variants"]}
            runs = {}
            for variant in settings["variants"]:
                label = variant["label"]
                runs[label] = futures[label].result()
                last = runs[label]["outputs"][-1]
                note(logger, f"T8 {label}: aquitard fraction {last['aquitard_fraction_of_initial']:.5g}, "
                     f"down {last['cum_J_minus_down_kg']:.6g} kg, up {last['cum_J_plus_out_kg']:.6g} kg, "
                     f"c2 return {runs[label]['c2_return']} ({runs[label]['wall_time_s']:.0f} s)")
        save_maps(args.json.with_name(args.json.stem + "_maps.npz"), pop_maps(runs))
        save(args.json, {
            "description": settings["description"],
            "definitions": {
                "aquitard_fraction_of_initial": "aquitard salt mass at t / n' b' c'_0 A (includes salt that entered from the layers)",
                "cum_J_minus_down_kg": "salt that left the aquitard downward, sum of tau A max(J-, 0)",
                "cum_J_plus_out_kg": "salt that left the aquitard upward, sum of tau A max(-J+, 0)",
                "c2_return": "first step end time after the maximum with c2 < 1.1 c2(0)",
            },
            "runs": runs,
            "notes": settings["notes"],
        }, settings, started)
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            keys = ("aquitard_fraction_of_initial", "cum_J_minus_down_kg", "cum_J_minus_net_kg", "cum_J_plus_out_kg",
                    "cum_J_plus_in_kg", "c2_well_g_per_l", "c2_central_mean_g_per_l", "c1_central_mean_g_per_l")
            writer.writerow(["variant", "time_day", *keys])
            for label, run in runs.items():
                for out in run["outputs"]:
                    writer.writerow([label, repr(out["time_day"]), *[repr(out[k]) for k in keys]])
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
