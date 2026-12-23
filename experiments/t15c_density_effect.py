"""T15c: effect of the density leakage option on the T7-T9 scenarios.

Cases (configs/t15c_density_effect.json): base scenario (T5 configuration, full model),
T7 K' x 10 and Q2 = 2000 m3/day, T8 c'_0 = 20 g/l with the well on and off, T9 (c) window.
Each case is built exactly as in its own experiment and run twice with the package solver
(run_coupled): flow.density_leakage with enabled = false and with enabled = true.

Per case (on - off, signed; "+": larger with density):
- share of columns where q_L changes direction, at every output time (cells with q_L = 0 in
  either run are not counted as a change);
- cumulative salt leaving the aquitard downward (sum of max(J-, 0) dt), kg;
- c2 in the well cell at the last output and its maximum over the steps;
- window share of the downward salt (T9 c only);
- first step end time with c2 in the well >= 1 g/l (no interpolation; None: not reached).
Relation to the T15b ratio r = eps |c1 - c2| b' / |h - H| (density-off run, same time):
per r bin, the number of columns and the median of |q_L,on - q_L,off| / |q_L,off|.
Bitwise check: the off runs against the stored series of T7, T8 and T9 (c2 in the well);
the T5 base row was computed with the reduced-model runner, compared by its largest
absolute difference.

Output: results/json/t15c_density_effect.json, results/log/t15c_density_effect.log,
results/csv/t15c_density_effect.csv.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, ROOT, cached_call, close_logger, load, logger_for, note, save
from ._scenario import build, first_time_at_or_above, run_scenario
from .t9_window import uses_fraction, window_fraction, window_kprime, window_mask

# keys of flow.density_leakage that only the 6b aquifer-column expression uses
COLUMN_KEYS = ("aquifer_columns", "lower_head_elevation")


def case_config(case: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], np.ndarray | None]:
    settings = load(case["experiment"])
    window = None
    if "variant" in case:
        variant = next(v for v in settings["variants"] if v["label"] == case["variant"])
        config = build(settings, variant["overrides"])
    elif "t9_case" in case:
        spec = next(c for c in settings["cases"] if c["label"] == case["t9_case"])
        if spec["heterogeneous_K1"]:
            raise ValueError("T15c covers the T9 window case without the random K1 field")
        config = build(settings)
        grid = Grid.from_config(config)
        if uses_fraction(settings["window"]):
            # area-fraction window; window holds the area shares phi
            window = window_fraction(grid, config["forcing"]["wells"][0], settings["window"])
            if spec["window"]:
                config["fields"]["Kprime_m_per_day"] = window_kprime(
                    float(config["fields"]["Kprime_m_per_day"]), grid.shape, window, settings["window"]).tolist()
            return config, settings, window
        window = window_mask(grid, config["forcing"]["wells"][0], settings["window"])
        if spec["window"]:
            Kp = np.full(grid.shape, float(config["fields"]["Kprime_m_per_day"]))
            Kp[window] *= settings["window"]["Kprime_factor"]
            config["fields"]["Kprime_m_per_day"] = Kp.tolist()
    else:
        config = build(settings, case.get("overrides", []))
    return config, settings, window


def run_one(case: dict[str, Any], density: dict[str, Any], half_width: float) -> dict[str, Any]:
    started = time.perf_counter()
    config, settings, window = case_config(case)
    config.setdefault("flow", {})["density_leakage"] = copy.deepcopy(density)
    grid = Grid.from_config(config)
    qL: dict[float, np.ndarray] = {}

    def extra(step, salt, transport) -> None:
        if step["is_output"]:
            qL[float(step["time_day"])] = np.asarray(step["qL_m_per_day"]).reshape(grid.shape).copy()

    run = run_scenario(config, settings.get("central_half_width_m", half_width), keep_maps=True, extra_callback=extra)
    down_map = run.pop("cum_J_minus_down_map_kg")
    run.pop("cum_J_minus_net_map_kg")
    run.pop("grid")
    run.pop("mask")
    outputs = []
    for out in run["outputs"]:
        outputs.append({
            "time_day": out["time_day"],
            "c1": out["c1_map_g_per_l"], "c2": out["c2_map_g_per_l"], "dh": out["head_difference_map_m"],
            "qL": qL[float(out["time_day"])],
            "c2_well_g_per_l": out["c2_well_g_per_l"],
            "cum_J_minus_down_kg": out["cum_J_minus_down_kg"],
            "cum_J_minus_net_kg": out["cum_J_minus_net_kg"],
        })
    series = run["series"]
    return {
        "outputs": outputs,
        "series_time_day": series["time_day"],
        "series_c2_well_g_per_l": series["c2_well_g_per_l"],
        "window_share_of_salt_down": (None if window is None or down_map.sum() <= 0 else
                                      float((window * down_map).sum() / down_map.sum()) if window.dtype.kind == "f"
                                      else float(down_map[window].sum() / down_map.sum())),
        "balance_summary": run["balance_summary"],
        "bprime_m": float(np.mean(config["fields"]["bprime_m"])),
        "wall_time_s": time.perf_counter() - started,
    }


def stored_check(case: dict[str, Any], off: dict[str, Any]) -> dict[str, Any]:
    with (JSON_DIR / case["stored"]["json"]).open(encoding="utf-8") as stream:
        stored = json.load(stream)
    times, values = off["series_time_day"], off["series_c2_well_g_per_l"]
    if case["experiment"].startswith("t5"):
        rows = stored["runs"]["M0"]["rows"]
        index = {t: k for k, t in enumerate(times)}
        diffs = [abs(values[index[r["time_day"]]] - r["c2_well_cell_g_per_l"]) for r in rows if r["time_day"] in index]
        return {"compared": "c2 in the well at the T5 rows (reduced-model runner, M0)", "values": len(diffs),
                "max_abs_difference_g_per_l": max(diffs), "bitwise_equal": max(diffs) == 0.0}
    key = case.get("variant") or case.get("t9_case")
    run = stored["runs"][key]
    s = run["series"]
    stride = int(run.get("series_stride_for_concentrations", 1))
    ours = values[::stride]
    n = min(len(ours), len(s["c2_well_g_per_l"]))
    equal = [ours[k] == s["c2_well_g_per_l"][k] for k in range(n)]
    same_times = times[::stride][:n] == s["time_day"][:n]
    return {"compared": f"c2 in the well, every stored step (stride {stride})", "values": n,
            "differences": int(n - sum(equal)), "same_times": bool(same_times),
            "bitwise_equal": bool(all(equal) and same_times and len(ours) == len(s["c2_well_g_per_l"]))}


def effect(case: dict[str, Any], off: dict[str, Any], on: dict[str, Any], eps: float, edges: np.ndarray,
           limit: float) -> dict[str, Any]:
    rows = []
    for a, b in zip(off["outputs"], on["outputs"]):
        assert a["time_day"] == b["time_day"]
        both = (a["qL"] != 0) & (b["qL"] != 0)
        change = both & (np.sign(a["qL"]) != np.sign(b["qL"]))
        dh = np.abs(a["dh"])
        zero = dh == 0
        r = np.where(zero, np.inf, eps * np.abs(a["c1"] - a["c2"]) * off["bprime_m"] / np.where(zero, 1.0, dh))
        relq = np.abs(b["qL"] - a["qL"]) / np.where(a["qL"] != 0, np.abs(a["qL"]), np.nan)
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (r >= lo) & (r < hi) & np.isfinite(relq)
            bins.append({"r_low": float(lo), "r_high": float(hi), "columns": int(sel.sum()),
                         "median_relative_qL_change": float(np.median(relq[sel])) if sel.any() else None,
                         "max_relative_qL_change": float(np.max(relq[sel])) if sel.any() else None})
        rows.append({
            "time_day": a["time_day"],
            "share_qL_direction_changed": float(change.sum() / change.size),
            "columns_qL_direction_changed": int(change.sum()),
            "r_share_above_0.1": float(np.mean(r > 0.1)),
            "r_median": float(np.median(r[np.isfinite(r)])) if np.isfinite(r).any() else None,
            "cum_salt_down_kg": {"off": a["cum_J_minus_down_kg"], "on": b["cum_J_minus_down_kg"],
                                 "on_minus_off": b["cum_J_minus_down_kg"] - a["cum_J_minus_down_kg"]},
            "cum_salt_net_down_kg": {"off": a["cum_J_minus_net_kg"], "on": b["cum_J_minus_net_kg"],
                                     "on_minus_off": b["cum_J_minus_net_kg"] - a["cum_J_minus_net_kg"]},
            "c2_well_g_per_l": {"off": a["c2_well_g_per_l"], "on": b["c2_well_g_per_l"],
                                "on_minus_off": b["c2_well_g_per_l"] - a["c2_well_g_per_l"]},
            "r_bins": bins,
        })
    first = {k: first_time_at_or_above(run["series_time_day"], run["series_c2_well_g_per_l"], limit)
             for k, run in (("off", off), ("on", on))}
    return {
        "rows": rows,
        "c2_well_max_g_per_l": {"off": max(off["series_c2_well_g_per_l"]), "on": max(on["series_c2_well_g_per_l"]),
                                "on_minus_off": max(on["series_c2_well_g_per_l"]) - max(off["series_c2_well_g_per_l"])},
        "c2_well_first_time_at_or_above_limit_day": {
            **first, "on_minus_off": (first["on"] - first["off"]) if None not in first.values() else None},
        "window_share_of_salt_down": {"off": off["window_share_of_salt_down"], "on": on["window_share_of_salt_down"],
                                      "on_minus_off": (on["window_share_of_salt_down"] - off["window_share_of_salt_down"])
                                      if off["window_share_of_salt_down"] is not None else None},
        "balance_summary": {"off": off["balance_summary"], "on": on["balance_summary"]},
        "wall_time_s": {"off": off["wall_time_s"], "on": on["wall_time_s"]},
    }


def write_csv(path: Path, cases: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "time_day", "share_qL_direction_changed", "cum_salt_down_off_kg", "cum_salt_down_on_kg",
                         "c2_well_off_g_per_l", "c2_well_on_g_per_l", "r_share_above_0.1", "r_median"])
        for label, c in cases.items():
            for r in c["rows"]:
                writer.writerow([label, repr(r["time_day"]), repr(r["share_qL_direction_changed"]),
                                 repr(r["cum_salt_down_kg"]["off"]), repr(r["cum_salt_down_kg"]["on"]),
                                 repr(r["c2_well_g_per_l"]["off"]), repr(r["c2_well_g_per_l"]["on"]),
                                 repr(r["r_share_above_0.1"]), repr(r["r_median"])])
        writer.writerow([])
        writer.writerow(["case", "time_day", "r_low", "r_high", "columns", "median_relative_qL_change", "max_relative_qL_change"])
        for label, c in cases.items():
            for r in c["rows"]:
                for b in r["r_bins"]:
                    writer.writerow([label, repr(r["time_day"]), repr(b["r_low"]), repr(b["r_high"]), b["columns"],
                                     repr(b["median_relative_qL_change"]), repr(b["max_relative_qL_change"])])


def main() -> None:
    parser = argparse.ArgumentParser(description="T15c: density leakage effect on the T7-T9 scenarios.")
    parser.add_argument("--config", default="t15c_density_effect.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t15c_density_effect.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t15c_density_effect.log")
    parser.add_argument("--csv", type=Path, default=ROOT / "results/csv" / "t15c_density_effect.csv")
    parser.add_argument("--cache-dir", default=None, help="keep each finished run here (restart after an interruption)")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t15c", args.log)
    try:
        settings = load(args.config)
        on_settings = dict(settings["density_leakage"])
        # 6a configuration (no aquifer_columns key): the 6a expression, as computed in 6a
        on_settings.setdefault("aquifer_columns", False)
        # density-off runs do not depend on the 6b keys; leaving them out keeps the inputs (and
        # the restart-cache keys) of the off runs the same as in 6a
        off_settings = {**{k: v for k, v in on_settings.items() if k not in COLUMN_KEYS}, "enabled": False}
        eps = float(on_settings["epsilon"])
        edges = np.asarray(settings["ratio_r"]["bin_edges"], dtype=float)
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {(c["label"], flag): pool.submit(cached_call, args.cache_dir, "t15c", run_one, c, on_settings if flag else off_settings,
                                                          float(settings["central_half_width_m"]))
                       for c in settings["cases"] for flag in (False, True)}
            runs = {k: f.result() for k, f in futures.items()}
        cases = {}
        for c in settings["cases"]:
            off, on = runs[(c["label"], False)], runs[(c["label"], True)]
            cases[c["label"]] = {"case": c, **effect(c, off, on, eps, edges, float(settings["c2_limit_g_per_l"])),
                                 "stored_check_off_run": stored_check(c, off)}
            last = cases[c["label"]]["rows"][-1]
            note(logger, f"T15c {c['label']}: last t={last['time_day']} direction changed {last['share_qL_direction_changed']:.4g}, "
                         f"salt down {last['cum_salt_down_kg']}, c2 well {last['c2_well_g_per_l']}, "
                         f"stored check {cases[c['label']]['stored_check_off_run']}")
        save(args.json, {
            "description": settings["description"],
            "density_settings": on_settings,
            "leakage_formula": (
                "q_L = delta K'/b' [h - H + epsilon (c1 (h - z1) + c'_m b' + c2 (z_b - z_H))] (6b, aquifer_columns = true; "
                "h water table, H head of the lower horizon at z_H, c'_m aquitard profile mean)"
                if on_settings["aquifer_columns"] else
                "q_L = delta K' [(h - H)/b' + epsilon c_mean] (6a, aquifer_columns = false; c_mean = (c1 + c2)/2)"
            ) + "; + downward; delta = 1 (viscosity off); concentrations from the start of the step",
            "difference_definition": "on - off (signed); '+': larger with the density term",
            "ratio_r": settings["ratio_r"],
            "cases": cases,
        }, settings, started)
        write_csv(args.csv, cases)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
