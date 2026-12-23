"""T7: evaporation, depth to the surface, pumping and K', base scenario, 20 years.

One parameter is changed at a time (configs/t7_evap_pumping.json). Indicators per variant:
means and maxima of c1, c2 over the central region at the output times, c2(t) in the well
cell (every step), salt that entered the lower layer through the aquitard (net and
downward part, kg), salt kept in the upper layer by evaporation (kg), first time at which
c2 in the well cell reaches the limit (step end time, no interpolation), water and salt
balance residuals. Direction checks: more pumping -> more salt downward; more evaporation
-> higher c1.

Output: results/json/t7_evap_pumping.json (+ _maps.npz: c1, c2, h - H at the output times), results/log/t7_evap_pumping.log,
results/csv/t7_evap_pumping.csv.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from ._scenario import build, first_time_at_or_above, pop_maps, run_scenario, save_maps


def run_variant(settings: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    config = build(settings, variant["overrides"])
    run = run_scenario(config, settings["central_half_width_m"], keep_maps=True)
    run.pop("grid")
    run.pop("mask")
    run.pop("cum_J_minus_down_map_kg")
    run.pop("cum_J_minus_net_map_kg")
    series = run["series"]
    limit = settings["c2_limit_g_per_l"]
    run["c2_well_first_time_at_or_above_limit_day"] = first_time_at_or_above(series["time_day"], series["c2_well_g_per_l"], limit)
    run["c2_well_max_g_per_l"] = max(series["c2_well_g_per_l"])
    # Thin the per-step series to keep the JSON small: c2 in the well and the balances stay full.
    keep = ("time_day", "c2_well_g_per_l", "water_residual_m3", "water_relative_residual", "salt_residual_kg",
            "salt_relative_residual", "salt_relative_residual_to_total_mass", "salt_relative_residual_legacy",
            "cells_h_above_zs")
    run["series"] = {k: v for k, v in series.items() if k in keep}
    # No surface drainage in the model, so h > zs puts a variant outside its scope.
    run["within_model_scope_h_le_zs"] = run["balance_summary"]["max_cells_h_above_zs"] == 0
    run["label"] = variant["label"]
    run["group"] = variant["group"]
    run["overrides"] = variant["overrides"]
    run["wall_time_s"] = time.perf_counter() - started
    return run


def direction_checks(runs: dict[str, Any]) -> dict[str, Any]:
    def final(label: str, key: str) -> float:
        return runs[label]["outputs"][-1][key]

    pumping = ["Q2_0", "Q2_500", "base", "Q2_2000"]
    # E0 = 0 is left out (h rises above the land surface).
    evaporation = ["E0_0.5", "E0_1", "E0_1.5", "base", "E0_6"]
    down = [final(k, "cum_J_minus_down_kg") for k in pumping]
    net = [final(k, "cum_J_minus_net_kg") for k in pumping]
    c1 = [final(k, "c1_central_mean_g_per_l") for k in evaporation]
    return {
        "pumping_order": pumping,
        "cum_salt_down_kg": down,
        "cum_salt_net_kg": net,
        "more_pumping_more_salt_down": all(b > a for a, b in zip(down, down[1:])),
        "more_pumping_more_net_salt_down": all(b > a for a, b in zip(net, net[1:])),
        "evaporation_order": evaporation,
        "c1_central_mean_g_per_l": c1,
        "more_evaporation_higher_c1": all(b > a for a, b in zip(c1, c1[1:])),
        "within_model_scope_h_le_zs": {k: runs[k]["within_model_scope_h_le_zs"] for k in runs},
    }


def write_csv(path: Path, runs: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ("c1_central_mean_g_per_l", "c1_central_max_g_per_l", "c2_central_mean_g_per_l", "c2_central_max_g_per_l",
            "c2_well_g_per_l", "cum_J_minus_net_kg", "cum_J_minus_down_kg", "cum_evaporation_kept_salt_kg", "aquitard_mass_kg")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "time_day", *keys])
        for label, run in runs.items():
            for out in run["outputs"]:
                writer.writerow([label, repr(out["time_day"]), *[repr(out[k]) for k in keys]])


def main() -> None:
    parser = argparse.ArgumentParser(description="T7: evaporation and pumping.")
    parser.add_argument("--config", default="t7_evap_pumping.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t7_evap_pumping.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t7_evap_pumping.log")
    parser.add_argument("--csv", type=Path, default=ROOT / "results/csv" / "t7_evap_pumping.csv")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t7", args.log)
    try:
        settings = load(args.config)
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {v["label"]: pool.submit(run_variant, settings, v) for v in settings["variants"]}
            runs = {}
            for variant in settings["variants"]:
                label = variant["label"]
                runs[label] = futures[label].result()
                last = runs[label]["outputs"][-1]
                note(logger, f"T7 {label}: c1 mean {last['c1_central_mean_g_per_l']:.5g}, c2 well {last['c2_well_g_per_l']:.6g}, "
                     f"salt down {last['cum_J_minus_down_kg']:.6g} kg, net {last['cum_J_minus_net_kg']:.6g} kg, "
                     f"evaporation kept {last['cum_evaporation_kept_salt_kg']:.6g} kg ({runs[label]['wall_time_s']:.0f} s)")
        save_maps(args.json.with_name(args.json.stem + "_maps.npz"), pop_maps(runs))
        pumping_table = [
            {"Q2_m3_per_day": settings["variant_values"].get(k, settings["base_values"]["Q2_m3_per_day"]),
             "c2_well_max_g_per_l": runs[k]["c2_well_max_g_per_l"],
             "first_time_c2_well_at_or_above_limit_day": runs[k]["c2_well_first_time_at_or_above_limit_day"]}
            for k in ("Q2_0", "Q2_500", "base", "Q2_2000")
        ]
        checks = direction_checks(runs)
        note(logger, f"T7 direction checks: {checks}")
        result = {
            "description": settings["description"],
            "c2_limit_g_per_l": settings["c2_limit_g_per_l"],
            "c2_limit_note": settings["c2_limit_note"],
            "evaporation_kept_salt_definition": "sum over steps of tau * E (m3/day) * c1 (g/l, end of step), kg",
            "salt_down_definition": "cumulative sum of tau * A * J- (net) and tau * A * max(J-, 0) (downward part), kg",
            "runs": runs,
            "pumping_table": pumping_table,
            "direction_checks": checks,
            "notes": settings["notes"],
        }
        save(args.json, result, settings, started)
        write_csv(args.csv, runs)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
