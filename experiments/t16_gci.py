"""T16: Roache grid convergence index (GCI) of the coupled model.

Three discretizations refined together (central cell size, aquitard sublayers M, maximum
time step), configs/t16_gci.json. Metrics at 20 years: cumulative net J- (kg), lower-layer
salt mass (kg), c2 of the well cell (g/l). GCI by the procedure of Celik et al. (2008, J.
Fluids Eng. 130, 078001) for possibly non-constant refinement ratios:

  e21 = phi2 - phi1, e32 = phi3 - phi2 (1 finest), s = sign(e32/e21),
  p = |ln|e32/e21| + q(p)| / ln r21,  q(p) = ln((r21^p - s)/(r32^p - s))  (fixed point),
  phi_ext = (r21^p phi1 - phi2)/(r21^p - 1),
  GCI_fine = Fs |e21/phi1| / (r21^p - 1),  GCI_32 = Fs |e32/phi2| / (r32^p - 1),
  asymptotic range: GCI_32 / (r21^p GCI_fine) close to 1.

If the finest run is estimated above finest_limit_hours (trial of trial_days), the finest
grid keeps the L2 widths outside the central uniform region (finest_fallback).
The heterogeneous case (T9 d) is run on L1 and L2 only: differences, no order.
Output: results/json/t16_gci.json.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.flow import step_plan
from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, cached_call, close_logger, load, logger_for, note, save
from ._scenario import build, run_scenario
from .t9_window import lognormal_field, uses_fraction, window_fraction, window_kprime, window_mask, window_stats


def level_config(settings: dict[str, Any], level: dict[str, Any], case: dict[str, Any], output_days: list[float],
                 widths: list[float] | None = None) -> dict[str, Any]:
    t9 = load(settings["scenario_config"])
    config = build(t9)
    config["name"] = f"t16_{case['label']}_{level['label']}"
    if widths is None:
        spec = {"type": "symmetric_geometric", "central_spacing_m": float(level["central_spacing_m"]),
                "central_width_m": float(settings["central_width_m"]), "max_growth_ratio": float(settings["max_growth_ratio"])}
        config["domain"]["dx_m"] = dict(spec)
        config["domain"]["dy_m"] = dict(spec)
    else:
        config["domain"]["dx_m"] = list(widths)
        config["domain"]["dy_m"] = list(widths)
    config["transport"]["aquitard"] = {"M_min": int(level["M"]), "M_rule": settings["M_rule"]}
    config["time"] = {"output_days": list(output_days), "max_step_day": float(level["max_step_day"]),
                      "step_schedule": {"type": "geometric", "first_step_day": float(settings["first_step_day"]),
                                        "growth_ratio": float(settings["growth_ratio"])},
                      "max_picard_iterations": int(t9["time"].get("max_picard_iterations", 100))}
    config["transport"]["t_min_report_days"] = float(output_days[0])
    grid = Grid.from_config(config)
    if case.get("heterogeneous_K1"):
        config["fields"]["K1_m_per_day"] = lognormal_field(grid, t9["random_field"]).tolist()
    if case.get("window"):
        spec = window_spec(settings)
        if uses_fraction(spec):
            phi = window_fraction(grid, config["forcing"]["wells"][0], spec)
            kp = window_kprime(float(config["fields"]["Kprime_m_per_day"]), grid.shape, phi, spec)
        else:
            mask = window_mask(grid, config["forcing"]["wells"][0], t9["window"])
            kp = np.full(grid.shape, float(config["fields"]["Kprime_m_per_day"]))
            kp[mask] *= float(t9["window"]["Kprime_factor"])
        config["fields"]["Kprime_m_per_day"] = kp.tolist()
    return config


def window_spec(settings: dict[str, Any]) -> dict[str, Any]:
    """Window definition: from window_config (area-fraction rule) or the scenario config."""
    return load(settings.get("window_config", settings["scenario_config"]))["window"]


def window_phi(settings: dict[str, Any], config: dict[str, Any]) -> list[list[float]] | None:
    spec = window_spec(settings)
    if not uses_fraction(spec):
        return None
    return window_fraction(Grid.from_config(config), config["forcing"]["wells"][0], spec).tolist()


def fallback_widths(settings: dict[str, Any], l2: dict[str, Any], l3: dict[str, Any]) -> list[float]:
    """L2 widths outside the central region; the L2 central region split into odd cells of about the L3 size."""
    cfg = level_config(settings, l2, {"label": "a"}, [1.0])
    grid = Grid.from_config(cfg)
    widths = np.asarray(grid.dx_m, dtype=float)
    central = np.isclose(widths, float(l2["central_spacing_m"]))
    idx = np.flatnonzero(central)
    width = float(widths[idx].sum())
    n = int(math.ceil(width / float(l3["central_spacing_m"])))
    if n % 2 == 0:
        n += 1
    return widths[: idx[0]].tolist() + [width / n] * n + widths[idx[-1] + 1:].tolist()


def run_level(config: dict[str, Any], half: float, phi: list[list[float]] | None = None,
              nominal: float | None = None) -> dict[str, Any]:
    """phi (window area shares) adds the window area and salt shares to the result."""
    started = time.perf_counter()
    sublayers: list[int] = []
    run = run_scenario(config, half, keep_maps=phi is not None,
                       extra_callback=lambda step, salt, transport: sublayers.append(int(salt["sublayers"])))
    series = run["series"]
    grid = Grid.from_config(config)
    window = None
    if phi is not None:
        window = window_stats(np.asarray(phi), grid.area_m2, run["cum_J_minus_down_map_kg"],
                              run["cum_J_minus_net_map_kg"], float(nominal))
    j, i = grid.well_cell(config["forcing"]["wells"][0]["x_m"], config["forcing"]["wells"][0]["y_m"])
    out = {}
    for t in config["time"]["output_days"]:
        k = series["time_day"].index(float(t))
        out[str(t)] = {m: float(series[m][k]) for m in ("cum_J_minus_net_kg", "lower_mass_kg", "c2_well_g_per_l",
                                                          "cum_J_minus_down_kg", "aquitard_mass_kg")}
    result = {"values": out, "steps": len(series["time_day"]), "grid_shape": list(grid.shape),
              "well_cell_size_m": [float(grid.dx_m[i]), float(grid.dy_m[j])],
              "max_sublayers": max(sublayers), "min_sublayers": min(sublayers),
              "balance_summary": run["balance_summary"], "wall_time_s": time.perf_counter() - started}
    if window is not None:
        result["window"] = window
    return result


def gci(phi: list[float], h: list[float], fs: float) -> dict[str, Any]:
    """phi, h ordered fine (1), medium (2), coarse (3)."""
    p1, p2, p3 = phi
    r21, r32 = h[1] / h[0], h[2] / h[1]
    e21, e32 = p2 - p1, p3 - p2
    out: dict[str, Any] = {"phi": phi, "h": h, "r21": r21, "r32": r32, "e21": e21, "e32": e32}
    if e21 == 0 or e32 == 0:
        out["note"] = "zero difference: order undefined"
        return out
    s = math.copysign(1.0, e32 / e21)
    p = abs(math.log(abs(e32 / e21))) / math.log(r21)
    converged = False
    for _ in range(200):
        q = math.log((r21**p - s) / (r32**p - s))
        new = abs(math.log(abs(e32 / e21)) + q) / math.log(r21)
        if abs(new - p) < 1e-12:
            p, converged = new, True
            break
        p = new
    ea21, ea32 = abs(e21 / p1), abs(e32 / p2)
    g21 = fs * ea21 / (r21**p - 1.0)
    g32 = fs * ea32 / (r32**p - 1.0)
    out.update({
        "oscillatory": s < 0, "p": p, "p_iteration_converged": converged,
        "phi_extrapolated": (r21**p * p1 - p2) / (r21**p - 1.0),
        "relative_error_21": ea21, "relative_error_32": ea32,
        "GCI_fine_percent": 100.0 * g21, "GCI_32_percent": 100.0 * g32,
        "asymptotic_ratio": g32 / (r21**p * g21) if g21 > 0 else None,
    })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="T16: GCI.")
    parser.add_argument("--config", default="t16_gci.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t16_gci.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t16_gci.log")
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t16", args.log)
    try:
        settings = load(args.config)
        t9 = load(settings["scenario_config"])
        half = float(settings["central_half_width_m"])
        levels = {lv["label"]: lv for lv in settings["levels"]}
        base_case = next(c for c in t9["cases"] if c["label"] == "a_homogeneous")
        het_case = next(c for c in t9["cases"] if c["label"] == settings["heterogeneous_case"]["label"])
        # trial of the finest level: wall time of trial_days scaled by the step count
        l3 = levels["L3"]
        trial_cfg = level_config(settings, l3, base_case, [float(settings["trial_days"])])
        trial = cached_call(args.cache_dir, "t16_trial", run_level, trial_cfg, half)
        full_steps = len(step_plan(level_config(settings, l3, base_case, settings["output_days"])["time"]))
        estimate_h = trial["wall_time_s"] / trial["steps"] * full_steps / 3600.0
        fallback = estimate_h > float(settings["finest_limit_hours"])
        note(logger, f"L3 trial: {trial['steps']} steps in {trial['wall_time_s']:.1f} s; full {full_steps} steps -> "
                     f"estimate {estimate_h:.2f} h; fallback={fallback}")
        widths3 = fallback_widths(settings, levels["L2"], l3) if fallback else None
        jobs = {}
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            for label, lv in levels.items():
                cfg = level_config(settings, lv, base_case, settings["output_days"], widths3 if label == "L3" else None)
                jobs[("a", label)] = pool.submit(cached_call, args.cache_dir, "t16", run_level, cfg, half)
            spec = window_spec(settings)
            nominal = float(spec["size_m"][0]) * float(spec["size_m"][1])
            for label in settings["heterogeneous_case"]["levels"]:
                cfg = level_config(settings, levels[label], het_case, settings["output_days"])
                phi = window_phi(settings, cfg)
                extra = () if phi is None else (phi, nominal)
                jobs[("d", label)] = pool.submit(cached_call, args.cache_dir, "t16", run_level, cfg, half, *extra)
            runs = {k: f.result() for k, f in jobs.items()}
        t_end = str(float(settings["output_days"][-1]))
        h = []
        for label in ("L3", "L2", "L1"):
            cfg = level_config(settings, levels[label], base_case, [1.0], widths3 if label == "L3" else None)
            g = Grid.from_config(cfg)
            j, i = g.well_cell(cfg["forcing"]["wells"][0]["x_m"], cfg["forcing"]["wells"][0]["y_m"])
            h.append(float(g.dx_m[i]))
        results = {}
        for metric in settings["metrics"]:
            phi = [runs[("a", lab)]["values"][t_end][metric] for lab in ("L3", "L2", "L1")]
            results[metric] = gci(phi, h, float(settings["Fs"]))
            note(logger, f"GCI {metric}: {results[metric]}")
        het = {}
        for metric in settings["metrics"]:
            v1 = runs[("d", "L1")]["values"][t_end][metric]
            v2 = runs[("d", "L2")]["values"][t_end][metric]
            a1 = runs[("a", "L1")]["values"][t_end][metric]
            a2 = runs[("a", "L2")]["values"][t_end][metric]
            het[metric] = {"L1": v1, "L2": v2, "relative_difference_L2_L1": (v2 - v1) / v2 if v2 else None,
                           "homogeneous_relative_difference_L2_L1": (a2 - a1) / a2 if a2 else None}
            if ("d", "L3") in runs:
                v3 = runs[("d", "L3")]["values"][t_end][metric]
                a3 = runs[("a", "L3")]["values"][t_end][metric]
                het[metric].update({
                    "L3": v3, "relative_difference_L3_L2": (v3 - v2) / v3 if v3 else None,
                    "homogeneous_relative_difference_L3_L2": (a3 - a2) / a3 if a3 else None,
                    "difference_ratio_L2L1_over_L3L2": abs(v2 - v1) / abs(v3 - v2) if v3 != v2 else None})
        het_window = {lab: runs[("d", lab)]["window"] for lab in settings["heterogeneous_case"]["levels"]
                      if "window" in runs[("d", lab)]}
        if het_window:
            het["window_per_level"] = het_window
        result = {"description": settings["description"], "trial": {**trial, "full_steps": full_steps,
                  "estimate_hours": estimate_h, "fallback_used": fallback},
                  "cell_size_at_well_m": {"L3": h[0], "L2": h[1], "L1": h[2]},
                  "runs": {f"{c}|{lab}": r for (c, lab), r in runs.items()},
                  "gci": results, "heterogeneous_two_grids": het,
                  "definitions": {"Fs": settings["Fs"], "procedure": "Celik et al. (2008), see the script docstring",
                                  "relative_difference_L2_L1": "(phi_L2 - phi_L1) / phi_L2"}}
        save(args.json, result, settings, started)
        note(logger, f"written {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
