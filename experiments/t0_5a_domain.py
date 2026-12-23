"""Domain-size convergence of the base scenario and boundary inflow effect.

Full model (M0 of T5, salt as configs/t5_reduced_models.json) on configs/base_wide.json
(half-width 5.26 B) and configs/base_wide10.json (10 B, same central 45 m cells, growth
ratio <= 1.2). At 20 years: mean c1 over the central 2025 m, J+ over the central area and
over the whole domain, c2 in the well cell, lower-layer salt over the central area
(n2 b2 c2 A), drawdown at r = 100 and 900 m (water model alone). One more pair of runs with
the upper-boundary inflow concentration 1 g/l instead of 5 g/l shows the effect of that
boundary condition on the central results.

Output: results/json/t0_5a_domain.json, results/log/t0_5a_domain.log.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t0_4a_domain import drawdown, summarise
from .t5_reduced_models import model_config


def relative(a: float, b: float) -> float:
    return (b - a) / a


def main() -> None:
    parser = argparse.ArgumentParser(description="Domain-size convergence.")
    parser.add_argument("--config", default="t0_5a_domain.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t0_5a_domain.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t0_5a_domain.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t0_5a_domain", args.log)
    try:
        settings = load(args.config)
        t5 = load(settings["t5_config"])
        configs = {}
        for key, name in settings["domains"].items():
            s = copy.deepcopy(t5)
            s["base_config"] = name
            configs[key] = model_config(s)
        for key, case in settings["boundary_cases"].items():
            c = copy.deepcopy(configs[case["domain"]])
            c["transport"]["boundary_inflow_concentration_g_per_l"]["upper"] = float(case["upper_boundary_inflow_g_per_l"])
            configs[key] = c
        f = configs["wide"]["fields"]
        B = math.sqrt(f["T2_m2_per_day"] * f["bprime_m"] / f["Kprime_m_per_day"])
        half_widths = {k: 0.5 * load(n)["domain"]["length_x_m"] for k, n in settings["domains"].items()}
        note(logger, f"B = {B:.6g} m; half-widths / B: { {k: v / B for k, v in half_widths.items()} }")
        half = settings["central_half_width_m"]
        distances = settings["distances_m"]
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {key: pool.submit(summarise, c, half, distances) for key, c in configs.items()}
            water_futures = {}
            for key, name in settings["domains"].items():
                c = copy.deepcopy(load(name))
                c["time"] = copy.deepcopy(settings["water_time"])
                water_futures[key] = pool.submit(drawdown, c, distances)
            salt = {key: futures[key].result() for key in configs}
            water = {key: water_futures[key].result() for key in water_futures}
        keys = ("lower_mass_central_n2b2_kg", "c2_well_cell_g_per_l", "J_plus_central_kg_per_day",
                "J_plus_total_kg_per_day", "c1_mean_central_g_per_l", "lower_mass_total_kg")
        comparison = []
        for a, b in zip(salt["wide"]["rows"], salt["wide10"]["rows"]):
            entry = {"time_day": a["time_day"]}
            for key in keys:
                entry[key] = {"wide": a[key], "wide10": b[key], "relative_wide10_minus_wide": relative(a[key], b[key])}
            comparison.append(entry)
        water_comparison = []
        for a, b in zip(water["wide"]["rows"], water["wide10"]["rows"]):
            water_comparison.append({
                "time_day": a["time_day"],
                "drawdown_wide_m": a["drawdown_m"], "drawdown_wide10_m": b["drawdown_m"],
                "relative_wide10_minus_wide": [relative(x, y) for x, y in zip(a["drawdown_m"], b["drawdown_m"])],
                "well_cell_wide_m": a["well_cell_drawdown_m"], "well_cell_wide10_m": b["well_cell_drawdown_m"],
            })
        boundary_effect = {}
        for key, case in settings["boundary_cases"].items():
            ref = salt[case["domain"]]["rows"][-1]
            new = salt[key]["rows"][-1]
            boundary_effect[key] = {
                "time_day": new["time_day"],
                **{k: {"cin_5": ref[k], "cin_1": new[k], "relative_cin1_minus_cin5": relative(ref[k], new[k])}
                   for k in ("c1_mean_central_g_per_l", "J_plus_central_kg_per_day", "J_plus_total_kg_per_day",
                             "c2_well_cell_g_per_l", "lower_mass_central_n2b2_kg")},
            }
        final = comparison[-1]
        decision_salt = max(abs(final[k]["relative_wide10_minus_wide"]) for k in settings["decision_indicators"])
        decision_water = max(abs(x) for x in water_comparison[-1]["relative_wide10_minus_wide"])
        result = {
            "description": settings["description"],
            "leakage_factor_B_m": B,
            "half_width_m": half_widths,
            "half_width_over_B": {k: v / B for k, v in half_widths.items()},
            "salt": salt,
            "salt_comparison": comparison,
            "water": water,
            "water_comparison": water_comparison,
            "boundary_inflow_effect_20_years": boundary_effect,
            "decision_indicators": settings["decision_indicators"],
            "max_abs_relative_difference_salt_20_years": decision_salt,
            "max_abs_relative_difference_drawdown_20_years": decision_water,
            "decision_threshold": settings["decision_threshold"],
            "wider_domain_needed": bool(max(decision_salt, decision_water) > settings["decision_threshold"]),
            "notes": settings["notes"],
        }
        save(args.json, result, settings, started)
        note(logger, f"T0-5a domain: salt 20 yr {decision_salt:.4g}, drawdown 20 yr {decision_water:.4g}, "
                     f"wider needed {result['wider_domain_needed']}; written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
