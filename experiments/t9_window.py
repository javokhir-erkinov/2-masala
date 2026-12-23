"""T9: heterogeneous K1(x, y) and a window in the aquitard, 20 years.

Cases (configs/t9_window.json): (a) homogeneous, (b) log-normal K1 field, (c) a square
window with K' multiplied by a factor, (d) both. Indicators: c2 maps at the map times,
share of the salt that entered the lower layer through the window cells (downward part
and net), location of the c2 maximum (distance and direction from the well), c2 in the
well cell. The K1 field (formula, parameters and seed in the configuration) and the
window mask are stored in the JSON.

Output: results/json/t9_window.json (+ _maps.npz), results/log/t9_window.log, results/csv/t9_window.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from ._scenario import build, pop_maps, run_scenario, save_maps


def lognormal_field(grid: Grid, spec: dict[str, Any]) -> np.ndarray:
    """Randomization method for a Gaussian covariance sigma^2 exp(-r^2 / l^2)."""
    rng = np.random.default_rng(int(spec["seed"]))
    count = int(spec["modes"])
    length = float(spec["correlation_length_m"])
    wave = rng.normal(0.0, math.sqrt(2.0) / length, size=(count, 2))
    phase = rng.uniform(0.0, 2.0 * math.pi, size=count)
    X, Y = np.meshgrid(grid.x_centres_m, grid.y_centres_m)
    total = np.zeros_like(X)
    for (kx, ky), p in zip(wave, phase):
        total += np.cos(kx * X + ky * Y + p)
    log_k = math.log(spec["geometric_mean_K1_m_per_day"]) + spec["sigma_lnK"] * math.sqrt(2.0 / count) * total
    return np.exp(log_k)


def window_mask(grid: Grid, well: dict[str, Any], spec: dict[str, Any]) -> np.ndarray:
    cx = well["x_m"] + spec["centre_offset_from_well_m"][0]
    cy = well["y_m"] + spec["centre_offset_from_well_m"][1]
    hx, hy = 0.5 * spec["size_m"][0], 0.5 * spec["size_m"][1]
    return np.outer(np.abs(grid.y_centres_m - cy) < hy, np.abs(grid.x_centres_m - cx) < hx)


def _overlap(centres: np.ndarray, widths: np.ndarray, low: float, high: float) -> np.ndarray:
    left, right = centres - 0.5 * widths, centres + 0.5 * widths
    return np.clip(np.minimum(right, high) - np.maximum(left, low), 0.0, None) / widths


def window_fraction(grid: Grid, well: dict[str, Any], spec: dict[str, Any]) -> np.ndarray:
    """Share phi of each cell area that lies inside the window square."""
    cx = well["x_m"] + spec["centre_offset_from_well_m"][0]
    cy = well["y_m"] + spec["centre_offset_from_well_m"][1]
    hx, hy = 0.5 * spec["size_m"][0], 0.5 * spec["size_m"][1]
    fx = _overlap(np.asarray(grid.x_centres_m), np.asarray(grid.dx_m), cx - hx, cx + hx)
    fy = _overlap(np.asarray(grid.y_centres_m), np.asarray(grid.dy_m), cy - hy, cy + hy)
    return np.outer(fy, fx)


def uses_fraction(spec: dict[str, Any]) -> bool:
    return spec.get("cell_rule_id") == "area_fraction"


def window_weights(grid: Grid, well: dict[str, Any], spec: dict[str, Any]) -> np.ndarray:
    """phi in [0, 1]: the area share (area_fraction rule) or 0/1 (cell-centre rule)."""
    if uses_fraction(spec):
        return window_fraction(grid, well, spec)
    return window_mask(grid, well, spec).astype(float)


def window_kprime(base: float, shape: tuple[int, int], phi: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """K' per column. Area-fraction rule: area-weighted mean of the window and background values
    (parallel conductances, exact for vertical leakage under a uniform head difference in the cell);
    cell-centre rule: the factor on the cells whose centres lie inside the square."""
    factor = float(spec["Kprime_factor"])
    Kp = np.full(shape, float(base))
    if uses_fraction(spec):
        return Kp * (1.0 + (factor - 1.0) * phi)
    Kp[phi > 0.5] *= factor
    return Kp


def window_stats(phi: np.ndarray, area: np.ndarray, down: np.ndarray, net: np.ndarray, nominal: float) -> dict[str, Any]:
    """Window area and salt shares. Salt through the window: sum phi * J- (columns are not split)."""
    boundary = (phi > 0.0) & (phi < 1.0)
    inside = phi >= 1.0
    total_down = float(down.sum())
    share = (lambda v: float(v / total_down) if total_down > 0 else None)
    return {
        "window_area_m2": float((phi * area).sum()),
        "window_area_over_nominal": float((phi * area).sum() / nominal),
        "window_cells_full": int(inside.sum()),
        "window_cells_boundary": int(boundary.sum()),
        "window_boundary_cells_area_m2": float(area[boundary].sum()),
        "salt_down_total_kg": total_down,
        "salt_down_window_kg": float((phi * down).sum()),
        "window_share_of_salt_down": share((phi * down).sum()),
        "salt_down_full_cells_share": share(down[inside].sum()),
        "salt_down_boundary_cells_share": share(down[boundary].sum()),
        "salt_down_boundary_cells_window_part_share": share((phi * down)[boundary].sum()),
        "salt_net_total_kg": float(net.sum()),
        "salt_net_window_kg": float((phi * net).sum()),
    }


def run_case(settings: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    config = build(settings)
    grid = Grid.from_config(config)
    well = config["forcing"]["wells"][0]
    fraction = uses_fraction(settings["window"])
    window = window_mask(grid, well, settings["window"])
    phi = window_weights(grid, well, settings["window"])
    info: dict[str, Any] = {"label": case["label"]}
    if case["heterogeneous_K1"]:
        K1 = lognormal_field(grid, settings["random_field"])
        config["fields"]["K1_m_per_day"] = K1.tolist()
        info["K1_ln_mean"] = float(np.mean(np.log(K1)))
        info["K1_ln_std"] = float(np.std(np.log(K1)))
    if case["window"]:
        base = float(config["fields"]["Kprime_m_per_day"])
        if fraction:
            Kp = window_kprime(base, grid.shape, phi, settings["window"])
        else:
            Kp = np.full(grid.shape, base)
            Kp[window] *= settings["window"]["Kprime_factor"]
        config["fields"]["Kprime_m_per_day"] = Kp.tolist()
    run = run_scenario(config, settings["central_half_width_m"], keep_maps=True)
    run.pop("grid")
    mask = run.pop("mask")
    down = run.pop("cum_J_minus_down_map_kg")
    net = run.pop("cum_J_minus_net_map_kg")
    info["window_cells"] = int(window.sum())
    info["window_area_m2"] = float(grid.area_m2[window].sum())
    info["salt_down_total_kg"] = float(down.sum())
    info["salt_down_window_kg"] = float(down[window].sum())
    info["window_share_of_salt_down"] = float(down[window].sum() / down.sum()) if down.sum() > 0 else None
    info["salt_net_total_kg"] = float(net.sum())
    info["salt_net_window_kg"] = float(net[window].sum())
    info["window_area_share_of_domain"] = float(grid.area_m2[window].sum() / grid.area_m2.sum())
    if fraction:
        nominal = float(settings["window"]["size_m"][0]) * float(settings["window"]["size_m"][1])
        info.pop("window_cells")
        info.update(window_stats(phi, grid.area_m2, down, net, nominal))
        info["window_area_share_of_domain"] = float((phi * grid.area_m2).sum() / grid.area_m2.sum())
        weight = phi * grid.area_m2
    else:
        weight = np.where(window, grid.area_m2, 0.0)
    j, i = run["well_cell"]
    maps = {}
    for out in run["outputs"]:
        c2 = out["c2_map_g_per_l"]
        for key in ("J_bottom_map_g_per_m2_day", "cprime_mean_map_g_per_l", "head_difference_map_m"):
            value = out[key] if key == "head_difference_map_m" else out.pop(key)
            if out["time_day"] in settings["map_times_day"]:
                maps.setdefault(key, {})[repr(out["time_day"])] = value
        dc2 = c2 - config["transport"]["initial"]["c2_g_per_l"]
        jj, ii = np.unravel_index(int(np.argmax(np.where(mask, c2, -np.inf))), c2.shape)
        out["c2_max_central_location"] = {
            "row_col": [int(jj), int(ii)],
            "x_minus_well_m": float(grid.x_centres_m[ii] - grid.x_centres_m[i]),
            "y_minus_well_m": float(grid.y_centres_m[jj] - grid.y_centres_m[j]),
            "c2_g_per_l": float(c2[jj, ii]),
            "c2_increase_g_per_l": float(dc2[jj, ii]),
        }
        if fraction:
            out["c2_window_mean_g_per_l"] = float(np.sum(weight * c2) / weight.sum())
        else:
            out["c2_window_mean_g_per_l"] = float(np.sum(grid.area_m2[window] * c2[window]) / grid.area_m2[window].sum())
        if out["time_day"] in settings["map_times_day"]:
            maps.setdefault("c2_map_g_per_l", {})[repr(out["time_day"])] = c2
    run.update(info)
    run["maps"] = maps
    if fraction:
        run["window_fraction"] = phi
    else:
        run["window_mask"] = window.astype(int)
    if case["heterogeneous_K1"]:
        run["K1_field_m_per_day"] = np.asarray(config["fields"]["K1_m_per_day"])
    run["x_centres_m"] = grid.x_centres_m
    run["y_centres_m"] = grid.y_centres_m
    keep = ("time_day", "c2_well_g_per_l", "water_residual_m3", "water_relative_residual", "salt_residual_kg",
            "salt_relative_residual", "salt_relative_residual_to_total_mass", "salt_relative_residual_legacy",
            "cells_h_above_zs")
    run["series"] = {k: v for k, v in run["series"].items() if k in keep}
    run["wall_time_s"] = time.perf_counter() - started
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="T9: K1 heterogeneity and an aquitard window.")
    parser.add_argument("--config", default="t9_window.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t9_window.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t9_window.log")
    parser.add_argument("--csv", type=Path, default=ROOT / "results/csv" / "t9_window.csv")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t9", args.log)
    try:
        settings = load(args.config)
        cases = [c for c in settings["cases"] if c["label"] in settings.get("run_cases", [c["label"]])]
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {c["label"]: pool.submit(run_case, settings, c) for c in cases}
            runs = {}
            for case in cases:
                label = case["label"]
                runs[label] = futures[label].result()
                last = runs[label]["outputs"][-1]
                note(logger, f"T9 {label}: window share {runs[label]['window_share_of_salt_down']}, "
                     f"c2 max at {last['c2_max_central_location']}, c2 well {last['c2_well_g_per_l']:.6g} "
                     f"({runs[label]['wall_time_s']:.0f} s)")
        save_maps(args.json.with_name(args.json.stem + "_maps.npz"), pop_maps(runs))
        save(args.json, {"description": settings["description"], "runs": runs, "notes": settings["notes"]}, settings, started)
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case", "time_day", "c2_well_g_per_l", "c2_central_mean_g_per_l", "c2_central_max_g_per_l",
                             "c2_window_mean_g_per_l", "c2_max_x_minus_well_m", "c2_max_y_minus_well_m", "cum_J_minus_down_kg"])
            for label, run in runs.items():
                for out in run["outputs"]:
                    loc = out["c2_max_central_location"]
                    writer.writerow([label, repr(out["time_day"]), repr(out["c2_well_g_per_l"]), repr(out["c2_central_mean_g_per_l"]),
                                     repr(out["c2_central_max_g_per_l"]), repr(out["c2_window_mean_g_per_l"]),
                                     repr(loc["x_minus_well_m"]), repr(loc["y_minus_well_m"]), repr(out["cum_J_minus_down_kg"])])
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
