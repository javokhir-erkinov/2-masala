"""Series 21: arrival times at several threshold concentrations.

Reads stored series only (no model run): the per-step series of the refined grids L1-L3
(t20_arrival_grids.json) and the 30-day outputs of the 45 m grid (t0_5a_crossing_v10.json).
Arrival = first crossing of the threshold by c2 (t0_5a_crossing.crossing). For every case, grid
and threshold: well time, observation time, lead, slope of the well curve at the crossing;
grid convergence of the well time and of the lead (t16_gci.gci); observation time from the two
finest grids with the formal order 1; c2 at 5, 10, 20 years; ensemble of the 45 m grid.

Output: results/json/t21_arrival_thresholds.json. Settings: configs/t21_arrival_thresholds.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t0_5a_crossing import crossing
from .t16_gci import gci

Series = dict[str, list[float]]


def read(path: str) -> dict[str, Any]:
    with (ROOT / path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def rows_series(rows: list[dict[str, Any]]) -> Series:
    return {"t": [float(r["time_day"]) for r in rows], "well": [float(r["c2_well_g_per_l"]) for r in rows],
            "observation": [float(r["c2_observation_g_per_l"]) for r in rows]}


def slope_at(times: list[float], values: list[float], limit: float) -> float | None:
    """Difference quotient of the two points around the first crossing (g/l per day)."""
    for k, v in enumerate(values):
        if v >= limit:
            return None if k == 0 else float((v - values[k - 1]) / (times[k] - times[k - 1]))
    return None


def arrival(s: Series, limit: float, year: float) -> dict[str, Any]:
    well, obs = crossing(s["t"], s["well"], limit), crossing(s["t"], s["observation"], limit)
    lead = None if well is None or obs is None else well - obs
    return {"well_day": well, "observation_day": obs, "lead_day": lead, "lead_year": None if lead is None else lead / year,
            "well_slope_g_per_l_per_day": slope_at(s["t"], s["well"], limit)}


def convergence(values: list[float | None], h: list[float], fs: float) -> dict[str, Any]:
    """t16_gci.gci on (L3, L2, L1); the Richardson value is dropped unless the convergence is monotone."""
    if any(v is None for v in values):
        return {"phi": values, "note": "threshold not reached on every grid"}
    out = gci([float(v) for v in values], h, fs)
    out["monotone"] = "oscillatory" in out and not out["oscillatory"]
    if not out["monotone"]:
        for key in ("phi_extrapolated", "GCI_fine_percent", "GCI_32_percent", "asymptotic_ratio", "p"):
            out.pop(key, None)
        out["note"] = "not monotone: no order, Richardson value or index"
    return out


def value_at(s: Series, key: str, day: float) -> float:
    return float(np.interp(day, s["t"], s[key]))


def compare(item: str, new: float | None, expected: float, tol: float) -> dict[str, Any]:
    rel = None if new is None else new / expected - 1.0
    return {"item": item, "new": new, "expected": expected, "relative_difference": rel,
            "tolerance": tol, "within_tolerance": rel is not None and abs(rel) <= tol}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 21: arrival times at several thresholds (stored series).")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, q = time.perf_counter(), load("t21_arrival_thresholds.json")
    log = logger_for(q["output"], args.log_dir / f"{q['output']}.log")
    year, limits, grids, cases = float(q["year_days"]), [float(v) for v in q["thresholds_g_per_l"]], q["grids"], q["cases"]
    key = lambda v: f"{v:g}"  # noqa: E731

    fine, coarse = read(q["inputs"]["refined"]["file"]), read(q["inputs"]["grid45"]["file"])
    run45 = q["inputs"]["grid45"]["runs"]
    series: dict[str, dict[str, Series]] = {}
    for c in cases:
        series[c] = {}
        for g in grids:
            if g == "45m":
                series[c][g] = rows_series(coarse["runs"][run45[c].format(seed=q["seed"])]["rows"])
            else:
                s = fine["series"][f"{c}|{g}"]
                series[c][g] = {"t": s["time_day"], "well": s["c2_well"], "observation": s["c2_observation"]}

    # a) arrival per case, grid, threshold; is the 45 m value inside the range of L1-L3
    refined = [g for g in grids if g != "45m"]
    arrivals: dict[str, Any] = {c: {key(v): {g: arrival(series[c][g], v, year) for g in grids} for v in limits} for c in cases}
    for c in cases:
        for v in limits:
            block = arrivals[c][key(v)]
            for name in ("well_day", "observation_day", "lead_day"):
                vals, x = [block[g][name] for g in refined], block["45m"][name]
                ok = None if x is None or any(u is None for u in vals) else bool(min(vals) <= x <= max(vals))
                block.setdefault("inside_series", {})[name] = ok
                if name == "well_day" and ok is False:
                    block["inside_series"]["well_day_distance"] = x - (min(vals) if x < min(vals) else max(vals))
    note(log, "a) arrival times")

    # b) grid convergence of the well time and of the lead (L3, L2, L1)
    order, fs = q["gci"]["order"], float(q["gci"]["safety_factor"])
    h = [float(grids[g]) for g in order]
    conv = {c: {key(v): {name: convergence([arrivals[c][key(v)][g][name] for g in order], h, fs) for name in ("well_day", "lead_day")}
                for v in limits} for c in cases}
    note(log, "b) grid convergence")

    # c) observation point: two finest grids, formal order 1
    two = q["observation_two_grids"]
    f, m = two["levels"]
    obs2: dict[str, Any] = {"geometry": {c: {g: {k: fine["arrival"][c][g]["observation"][k] for k in ("wx", "wy", "corner_centres_m", "cell_centre_m")}
                                             for g in refined} for c in cases}, "values": {}}
    for c in cases:
        obs2["values"][c] = {}
        for v in limits:
            tf, tm = arrivals[c][key(v)][f]["observation_day"], arrivals[c][key(v)][m]["observation_day"]
            est = 2.0 * tf - tm
            well = conv[c][key(v)]["well_day"].get("phi_extrapolated")
            obs2["values"][c][key(v)] = {"T_fine": tf, "T_medium": tm, "estimate_day": est, "index_percent": 100.0 * fs * abs(tm - tf) / tf,
                                         "relative_change_percent": 100.0 * abs(tm - tf) / tf,
                                         "lead_from_extrapolated_day": None if well is None else well - est,
                                         "lead_from_extrapolated_year": None if well is None else (well - est) / year}
    note(log, "c) observation point, two grids")

    # d) c2 at 5, 10, 20 years; share of the 20-year rise; 45 m value when the 50 m grid reaches 1 g/l
    days, back = [float(d) for d in q["concentration_days"]], float(q["background_g_per_l"])
    conc: dict[str, Any] = {}
    for c in cases:
        conc[c] = {}
        for g in grids:
            s = series[c][g]
            row = {"c2_well": {key(d): value_at(s, "well", d) for d in days}, "c2_observation": {key(d): value_at(s, "observation", d) for d in days},
                   "on_node": {key(d): bool(d in s["t"]) for d in days}}
            end = row["c2_well"][key(days[-1])]
            row["share_of_20yr_rise"] = {key(v): (v - back) / (end - back) for v in q["share_thresholds_g_per_l"]}
            conc[c][g] = row
        t50 = arrivals[c]["1"]["L1"]["well_day"]
        v45 = value_at(series[c]["45m"], "well", t50)
        conc[c]["grid45_when_L1_reaches_1"] = {"day": t50, "c2_well_45m": v45, "difference_g_per_l": 1.0 - v45,
                                               "difference_share_of_rise": (1.0 - v45) / (conc[c]["45m"]["c2_well"][key(days[-1])] - back)}
    note(log, "d) concentrations")

    # e) ensemble on the 45 m grid
    ens: dict[str, Any] = {"seeds": q["ensemble_seeds"], "thresholds": {}}
    members = {str(seed): rows_series(coarse["runs"][run45["d"].format(seed=seed)]["rows"]) for seed in q["ensemble_seeds"]}
    final = {seed: s["well"][-1] for seed, s in members.items()}
    ens["c2_well_20yr"] = {**final, "min": min(final.values()), "max": max(final.values())}
    for v in q["ensemble_thresholds"]:
        rows = {seed: arrival(s, float(v), year) for seed, s in members.items()}
        hit = {seed: r for seed, r in rows.items() if r["well_day"] is not None}
        block: dict[str, Any] = {"rows": rows, "reached_well": len(hit),
                                 "reached_observation": sum(r["observation_day"] is not None for r in rows.values()),
                                 "not_reached_c2_well_20yr": {seed: final[seed] for seed in rows if seed not in hit}}
        for name in ("well_day", "observation_day", "lead_year"):
            vals = [r[name] for r in hit.values() if r[name] is not None]
            block[name] = {"min": min(vals), "max": max(vals), "count": len(vals)} if vals else None
        if hit:
            block["well_year"] = {"min": block["well_day"]["min"] / year, "max": block["well_day"]["max"] / year}
        ens["thresholds"][key(float(v))] = block
    note(log, "e) ensemble")

    # comparison with the expected values; comparison only
    e, tol, tol_s = q["expected"], float(q["expected"]["tolerance_relative"]), float(q["expected"]["tolerance_slope_relative"])
    names, checks, flags = e["order"], [], []
    for name in ("well_day", "observation_day", "lead_year"):
        for c, by in e[name].items():
            for lim, vals in by.items():
                for g, x in zip(names, vals):
                    checks.append(compare(f"{name} {c} {lim} {g}", arrivals[c][key(float(lim))][g][name], x, tol))
    for c, by in e["inside_series"].items():
        for lim, x in by.items():
            new = arrivals[c][key(float(lim))]["inside_series"]["well_day"]
            flags.append({"item": f"inside_series well {c} {lim}", "new": new, "expected": x, "same": new == x})
    for c, by in e["gci_well_0.75"].items():
        for name, x in by.items():
            checks.append(compare(f"gci well 0.75 {c} {name}", conv[c]["0.75"]["well_day"].get(name), x, tol))
    for c, by in e["slope_1.0"].items():
        for g, x in by.items():
            checks.append(compare(f"slope 1.0 {c} {g}", arrivals[c]["1"][g]["well_slope_g_per_l_per_day"], x, tol_s))
    for c, vals in e["c2_well_20yr"].items():
        for g, x in zip(names, vals):
            checks.append(compare(f"c2 well 20 yr {c} {g}", conc[c][g]["c2_well"][key(days[-1])], x, tol))
    for c, x in e["c2_45m_when_L1_reaches_1.0"].items():
        checks.append(compare(f"c2 45 m when L1 reaches 1.0 {c}", conc[c]["grid45_when_L1_reaches_1"]["c2_well_45m"], x, tol))
    for c, by in e["observation_1.0_two_grids"].items():
        for name, x in by.items():
            checks.append(compare(f"observation 1.0 two grids {c} {name}", obs2["values"][c]["1"][name], x, tol))
    for lim, by in e["ensemble"].items():
        block = ens["thresholds"][key(float(lim))]
        flags.append({"item": f"ensemble {lim} reached", "new": block["reached_well"], "expected": by["reached"], "same": block["reached_well"] == by["reached"]})
        for name in ("well_day", "lead_year"):
            if name in by:
                for side, x in zip(("min", "max"), by[name]):
                    checks.append(compare(f"ensemble {lim} {name} {side}", block[name][side], x, tol))
        for seed, x in by.get("not_reached_c2_20yr", {}).items():
            checks.append(compare(f"ensemble {lim} not reached c2 20 yr seed {seed}", block["not_reached_c2_well_20yr"].get(seed), x, tol))
    outside = [r for r in checks if not r["within_tolerance"]] + [r for r in flags if not r["same"]]
    for r in outside:
        note(log, f"differs: {r}")
    note(log, f"expected values: {len(checks)} numbers, {len(flags)} flags, {len(outside)} outside")

    result = {"description": q["description"], "year_days": year, "thresholds_g_per_l": limits, "grids": grids,
              "series_points": {c: {g: len(series[c][g]["t"]) for g in grids} for c in cases},
              "arrival": arrivals, "grid_convergence": conv, "observation_two_grids": obs2, "concentration": conc, "ensemble": ens,
              "expected_check": {"numbers": checks, "flags": flags, "outside": outside}}
    save(args.out_dir / f"{q['output']}.json", result, q, started)
    note(log, f"written ({time.perf_counter() - started:.1f} s)")
    close_logger(log)


if __name__ == "__main__":
    main()
