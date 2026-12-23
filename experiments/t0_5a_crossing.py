"""T9 ensemble over seeds and c2 = 1 g/l crossing times.

1. T9 cases (b) and (d) for every seed in configs/t0_5a_crossing.json. For each
indicator: mean, minimum and maximum over the seeds (and the RSD, written only as the
spread of the ensemble). Crossing time of c2 = 1 g/l in the well cell for every seed.

2. Dense output times (every 30 days to 20 years, added to the original outputs) for
T7 K'x10 and T9 (c), (d). Crossing time of c2 = 1 g/l in the well cell and in the
observation cell (offset from the well in the configuration) by linear interpolation
between neighbouring outputs; the same rule on the per-step series is a check.

Output: results/json/t0_5a_crossing.json, results/log/t0_5a_crossing.log,
results/csv/t0_5a_crossing.csv.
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

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, ROOT, cached_call, close_logger, load, logger_for, note, save
from ._scenario import build, run_scenario
from .t9_window import lognormal_field, uses_fraction, window_kprime, window_mask, window_weights

INDICATORS = (
    "c2_well_g_per_l",
    "c2_observation_g_per_l",
    "c2_central_mean_g_per_l",
    "c2_central_max_g_per_l",
    "c2_window_mean_g_per_l",
    "lower_mass_kg",
    "cum_J_minus_down_kg",
    "cum_J_minus_net_kg",
)


def dense_times(settings: dict[str, Any], original: list[float]) -> list[float]:
    step = float(settings["dense_output_step_day"])
    end = float(settings["dense_output_end_day"])
    count = int(round(end / step))
    return sorted({*(float(t) for t in original), *(step * k for k in range(1, count + 1))})


def crossing(times: list[float], values: list[float], limit: float) -> float | None:
    """Linear interpolation between the last value below and the first value >= limit."""
    for k, (t, v) in enumerate(zip(times, values)):
        if v >= limit:
            if k == 0:
                return float(t)
            t0, v0 = times[k - 1], values[k - 1]
            return float(t0 + (limit - v0) * (t - t0) / (v - v0))
    return None


def scenario(settings: dict[str, Any], source: str, case: dict[str, Any], seed: int | None) -> dict[str, Any]:
    """One run: T7 variant (source 't7') or T9 case (source 't9') with dense outputs."""
    started = time.perf_counter()
    base = load(settings[f"{source}_config"])
    base = copy.deepcopy(base)
    overrides = case.get("overrides", [])
    config = build(base, overrides)
    config["time"]["output_days"] = dense_times(settings, config["time"]["output_days"])
    grid = Grid.from_config(config)
    well = config["forcing"]["wells"][0]
    spec_w = load(settings["t9_config"])["window"]
    fraction = uses_fraction(spec_w)
    window = window_mask(grid, well, spec_w)
    # area-fraction window -> phi weights (0/1 for the cell-centre rule)
    phi = window_weights(grid, well, spec_w) if fraction else window.astype(float)
    if case.get("heterogeneous_K1"):
        spec = copy.deepcopy(base["random_field"])
        spec["seed"] = int(seed)
        config["fields"]["K1_m_per_day"] = lognormal_field(grid, spec).tolist()
    if case.get("window"):
        if fraction:
            Kp = window_kprime(float(config["fields"]["Kprime_m_per_day"]), grid.shape, phi, spec_w)
        else:
            Kp = np.full(grid.shape, float(config["fields"]["Kprime_m_per_day"]))
            Kp[window] *= base["window"]["Kprime_factor"]
        config["fields"]["Kprime_m_per_day"] = Kp.tolist()
    j, i = grid.well_cell(well["x_m"], well["y_m"])
    dx, dy = settings["observation_offset_from_well_m"]
    jo, io = grid.well_cell(well["x_m"] + dx, well["y_m"] + dy)
    obs_steps: list[float] = []

    def extra(step: dict[str, Any], salt: dict[str, Any], transport) -> None:
        obs_steps.append(float(transport.c2[jo, io]))

    run = run_scenario(config, base["central_half_width_m"], keep_maps=True, extra_callback=extra)
    run.pop("grid")
    run.pop("mask")
    down = run.pop("cum_J_minus_down_map_kg")
    index = {t: k for k, t in enumerate(run["series"]["time_day"])}
    rows = []
    for out in run["outputs"]:
        c2 = out.pop("c2_map_g_per_l")
        for key in ("c1_map_g_per_l", "J_bottom_map_g_per_m2_day", "head_difference_map_m", "cprime_mean_map_g_per_l"):
            out.pop(key, None)
        rows.append(
            {
                "time_day": out["time_day"],
                "c2_well_g_per_l": out["c2_well_g_per_l"],
                "c2_observation_g_per_l": float(c2[jo, io]),
                "c2_central_mean_g_per_l": out["c2_central_mean_g_per_l"],
                "c2_central_max_g_per_l": out["c2_central_max_g_per_l"],
                "c2_window_mean_g_per_l": (float(np.sum(phi * grid.area_m2 * c2) / np.sum(phi * grid.area_m2)) if fraction
                                           else float(np.sum(grid.area_m2[window] * c2[window]) / grid.area_m2[window].sum())),
                "lower_mass_kg": out["masses_kg"]["lower_kg"],
                "cum_J_minus_down_kg": out["cum_J_minus_down_kg"],
                "cum_J_minus_net_kg": out["cum_J_minus_net_kg"],
                "observation_step_check": obs_steps[index[out["time_day"]]],
            }
        )
    limit = float(settings["c2_limit_g_per_l"])
    times = [r["time_day"] for r in rows]
    step_times = run["series"]["time_day"]
    result = {
        "source": source,
        "label": case["label"],
        "seed": seed,
        "well_cell": [int(j), int(i)],
        "observation_cell": [int(jo), int(io)],
        "observation_minus_well_m": [
            float(grid.x_centres_m[io] - grid.x_centres_m[i]),
            float(grid.y_centres_m[jo] - grid.y_centres_m[j]),
        ],
        "aquitard_M_rule": run["aquitard_M_rule"],
        "balance_summary": run["balance_summary"],
        "rows": rows,
        "crossing_day": {
            "well_outputs": crossing(times, [r["c2_well_g_per_l"] for r in rows], limit),
            "observation_outputs": crossing(times, [r["c2_observation_g_per_l"] for r in rows], limit),
            "well_steps": crossing(step_times, run["series"]["c2_well_g_per_l"], limit),
            "observation_steps": crossing(step_times, obs_steps, limit),
        },
        "salt_down_total_kg": float(down.sum()),
        "window_share_of_salt_down": (None if down.sum() <= 0 else float((phi * down).sum() / down.sum()) if fraction
                                      else float(down[window].sum() / down.sum())),
        "steps": len(step_times),
    }
    cd = result["crossing_day"]
    if cd["well_outputs"] is not None and cd["observation_outputs"] is not None:
        result["crossing_lead_observation_over_well_day"] = cd["well_outputs"] - cd["observation_outputs"]
    else:
        result["crossing_lead_observation_over_well_day"] = None
    result["wall_time_s"] = time.perf_counter() - started
    return result


def statistics(runs: list[dict[str, Any]], original_times: list[float]) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for t in original_times:
        entry = {}
        for name in INDICATORS:
            values = np.array([next(r[name] for r in run["rows"] if r["time_day"] == t) for run in runs])
            mean = float(values.mean())
            entry[name] = {
                "mean": mean,
                "min": float(values.min()),
                "max": float(values.max()),
                "rsd_spread": float(values.std(ddof=1) / abs(mean)) if mean != 0 else None,
            }
        table[repr(t)] = entry
    scalar = {}
    for name in ("salt_down_total_kg", "window_share_of_salt_down"):
        values = np.array([run[name] for run in runs], dtype=float)
        scalar[name] = {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max())}
    crossings = [run["crossing_day"]["well_outputs"] for run in runs]
    reached = [c for c in crossings if c is not None]
    scalar["well_crossing_day"] = {
        "per_seed": {str(run["seed"]): run["crossing_day"]["well_outputs"] for run in runs},
        "seeds_reaching_limit": len(reached),
        "mean_of_reached": float(np.mean(reached)) if reached else None,
        "min": float(min(reached)) if reached else None,
        "max": float(max(reached)) if reached else None,
    }
    return {"by_time": table, "scalars": scalar}


def main() -> None:
    parser = argparse.ArgumentParser(description="T9 ensemble and crossing times.")
    parser.add_argument("--config", default="t0_5a_crossing.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t0_5a_crossing.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t0_5a_crossing.log")
    parser.add_argument("--csv", type=Path, default=ROOT / "results/csv" / "t0_5a_crossing.csv")
    parser.add_argument("--cache-dir", default=None, help="keep each finished run here (restart after an interruption)")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t0_5a_crossing", args.log)
    try:
        settings = load(args.config)
        t7 = load(settings["t7_config"])
        t9 = load(settings["t9_config"])
        jobs: dict[str, tuple[str, dict[str, Any], int | None]] = {}
        variant = next(v for v in t7["variants"] if v["label"] == settings["t7_variant"])
        jobs[f"t7_{variant['label']}"] = ("t7", {"label": variant["label"], "overrides": variant["overrides"]}, None)
        t9_cases = {c["label"]: c for c in t9["cases"]}
        seed0 = int(t9["random_field"]["seed"])
        for label in settings["t9_crossing_cases"]:
            jobs[f"t9_{label}_seed{seed0}"] = ("t9", t9_cases[label], seed0)
        for label in settings["t9_ensemble_cases"]:
            for seed in settings["seeds"]:
                key = f"t9_{label}_seed{seed}"
                jobs.setdefault(key, ("t9", t9_cases[label], int(seed)))
        note(logger, f"{len(jobs)} runs: {list(jobs)}")
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {key: pool.submit(cached_call, args.cache_dir, "t0_5a_crossing", scenario, settings, *job)
                       for key, job in jobs.items()}
            runs = {}
            for key in jobs:
                runs[key] = futures[key].result()
                note(logger, f"{key}: crossing {runs[key]['crossing_day']}, final c2 well "
                     f"{runs[key]['rows'][-1]['c2_well_g_per_l']:.6g} ({runs[key]['wall_time_s']:.0f} s)")
        ensemble = {}
        for label in settings["t9_ensemble_cases"]:
            members = [runs[f"t9_{label}_seed{seed}"] for seed in settings["seeds"]]
            ensemble[label] = statistics(members, [float(t) for t in t9["time"]["output_days"]])
        crossing_runs = [f"t7_{variant['label']}"] + [f"t9_{label}_seed{seed0}" for label in settings["t9_crossing_cases"]]
        result = {
            "description": settings["description"],
            "crossing_method": settings["crossing_method"],
            "observation_note": settings["observation_note"],
            "ensemble": ensemble,
            "crossing": {key: {"crossing_day": runs[key]["crossing_day"],
                               "lead_observation_over_well_day": runs[key]["crossing_lead_observation_over_well_day"],
                               "observation_minus_well_m": runs[key]["observation_minus_well_m"]}
                         for key in crossing_runs},
            "runs": runs,
            "notes": settings["notes"],
        }
        save(args.json, result, settings, started)
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["run", "seed", "time_day"] + list(INDICATORS))
            for key, run in runs.items():
                for row in run["rows"]:
                    writer.writerow([key, run["seed"], repr(row["time_day"])] + [repr(row[n]) for n in INDICATORS])
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
