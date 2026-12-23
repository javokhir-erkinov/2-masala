"""Series 14d: coupled 2D runs with salty infiltration and dense output times against Df.

Stage runs      three variants of series 14c with c_R = 5 g/l and thin_b01_b1x2 (upper aquifer twice as
                thick, base lowered), M0, M1, M2 and the water problem alone; every finished run is
                pickled in --cache-dir. A condition that fails is recorded, nothing is changed.
Stage classify  local u_s, u_lb, R1, Phi1 of every column and output time, the classes of Df, errors and
                violations; points with u_s > 1 are counted separately. The points of the ten variants of
                series 14b with fresh infiltration and the base scenario are classified as well.

Definitions: configs/t14d_2d.json and t14d_confirm.json (committed before the results).
Output: results/json/t14d_2d_runs.json, t14d_2d.json, t14d_2d_points.npz, results/csv/t14d_2d_classes.csv.
"""

from __future__ import annotations

import argparse
import copy
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from . import t14c_criteria as C
from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, ROOT, cached_call, close_logger, load, logger_for, note, save
from .t14a_runs import run_fields
from .t14b_indicator_2d import own_run, points_of
from .t14b_runs import all_configs, water_fields
from .t14c_indicator_2d import entering_share, ranges, salty_configs
from .t18_2d_check import column_numbers

RANGES = ("u_s", "u_lb", "Pe", "T", "R1", "Phi1_T")
INFLOWS = (("last step", "u_s"), ("time mean", "u_s_mean"))
KEPT = ("variant", "time_day", "Pe", "T", "qL", "R1", "Phi1_T", "c1_over_c1_0", "distance_to_well_m", "eps_M1", "eps_M2", "u_s", "u_s_mean")


def output_days(q: dict[str, float]) -> list[float]:
    dense = [q["dense_step"] * k for k in range(1, int(round(q["dense_until"] / q["dense_step"])) + 1)]
    later = [q["dense_until"] + q["step"] * k for k in range(1, int(round((q["until"] - q["dense_until"]) / q["step"])) + 1)]
    return [float(t) for t in dense + later]


def run_configs(settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    salty = load(settings["salty_config"])
    if salty["salty"]["variants"] != settings["variants"] or salty["salty"]["recharge_concentration_g_per_l"] != settings["recharge_concentration_g_per_l"]:
        raise ValueError("the variants differ from those of series 14c")
    configs = salty_configs(salty)
    q = settings["new_variant"]
    new = copy.deepcopy(configs[q["based_on"]])
    head = float(new["initial"]["h_m"])
    new["fields"]["z1_m"] = head - float(q["thickness_factor"]) * (head - float(new["fields"]["z1_m"]))
    new["name"] = f"{q['name']}_salty"
    configs[q["name"]] = new
    for c in configs.values():
        c["time"]["output_days"] = output_days(settings["output_days"])
    return configs


def run_stage(settings, args, started, logger) -> None:
    configs, models, rows = run_configs(settings), settings["models"], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(cached_call, str(args.cache_dir), f"t14d_{v}_{m}", run_fields, configs[v], m): (v, m) for v in configs for m in models}
        futures |= {pool.submit(cached_call, str(args.cache_dir), f"t14d_water_{v}", water_fields, configs[v]): (v, "water") for v in configs}
        for done in as_completed(futures):
            v, m = futures[done]
            r = done.result()
            row = {k: r[k] for k in r if isinstance(r[k], (int, float))}
            text = f"{v} {m}: water {r['max_water_relative_residual']:.2e}"
            if m != "water":
                row["min_H_above_upper_base_m"] = row["min_confined_margin_m"] - float(configs[v]["fields"]["bprime_m"])      # H - z1
                text += f", salt {r['max_salt_relative_residual']:.2e}, H - z1 {row['min_H_above_upper_base_m']:.3f} m, zs - h {r['min_surface_margin_m']:.3f} m"
            rows.setdefault(v, {})[m] = row
            note(logger, text + f" ({r['wall_time_s']:.0f} s)")
    limit = float(settings["conditions"]["balance_limit"])
    ok = {v: {"H_above_upper_base_every_step": all(rows[v][m]["min_H_above_upper_base_m"] > 0.0 for m in models),
              "h_below_surface_every_step": all(rows[v][m]["steps_above_surface"] == 0 for m in models),
              "balances_within_limit": all(max(rows[v][m]["max_water_relative_residual"], rows[v][m]["max_salt_relative_residual"]) <= limit for m in models)} for v in configs}
    save(args.out_dir / "t14d_2d_runs.json", {"description": "runs with salty infiltration and dense output times", "conditions_hold": ok, "runs": {v: {m: rows[v][m] for m in (*models, "water")} for v in configs},
                                              "output_days": output_days(settings["output_days"]), "configs_used": configs}, settings, started)
    note(logger, f"conditions {ok}")


def estimates_2d(confirm, source, P, gamma: float, us, domain: bool):
    signed, Phi1 = np.where(P["qL"] < 0, -1.0, 1.0) * P["Pe"], P["Phi1_T"] / P["T"]
    return D.df_estimates(confirm, source, signed, P["T"], P["R1"], Phi1, gamma, gamma + us * (1.0 - gamma), domain=domain), C.lower_share(P["Pe"], P["T"], P["R1"], Phi1, us)


def parts_of(confirm, us) -> dict[str, np.ndarray]:
    d = confirm["criterion"]["domain"]
    inside, above = D.in_domain(confirm, us), us > float(d["u_s_up_to"]) + float(d["u_s_rounding"])
    return {"domain": inside, "above": above, "not above the background": ~inside & ~above}


def class_row(P, view, ok, met, estimate, level: float, model: str) -> dict[str, Any]:
    e = np.abs(P[f"eps_{model}"][ok])
    some = bool(e.size)
    return {"points": int(met.sum()), "defined": int(e.size), "violations": int((e >= level).sum()), "above_estimate": int((e > estimate[ok]).sum()),
            "max_abs_eps": float(e.max()) if some else None, "p95_abs_eps": float(np.percentile(e, 95.0)) if some else None,
            "up": int((ok & (P["qL"] < 0)).sum()), "down": int((ok & (P["qL"] > 0)).sum()), "ranges": ranges(view, RANGES, ok),
            "time_day": [float(P["time_day"][ok].min()), float(P["time_day"][ok].max())] if some else None}


def classify_points(settings, confirm, source, P, gamma: float):
    """Counts, errors and ranges per variant, part, f, level and model; estimates without the condition on u_s."""
    rows, arrays, sizes = [], {}, []
    T_min = float(confirm["criterion"]["domain"]["T_min"])
    for label, key in INFLOWS:
        us = P[key]
        estimate, low = estimates_2d(confirm, source, P, gamma, us, domain=False)
        strict, _ = estimates_2d(confirm, source, P, gamma, us, domain=True)
        kind, view, late = parts_of(confirm, us), P | {"u_s": us, "u_lb": low}, P["T"] >= T_min
        arrays |= {f"{key}_lower": low} | {f"{key}_D{f:g}": v for f, v in estimate.items()}
        for v, name in [*enumerate(str(n) for n in P["variant_names"]), (None, "all")]:
            own = np.ones(us.size, bool) if v is None else P["variant"] == v
            sizes.append({"inflow": label, "variant": name, "points": int(own.sum()), **{p: int((own & k).sum()) for p, k in kind.items()}, "domain_and_T": int((own & kind["domain"] & late).sum()),
                          "applicable": {f"{f:g}": int((own & np.isfinite(strict[f])).sum()) for f in strict},
                          "smallest_estimate": {f"{f:g}": float(strict[f][own].min()) if np.isfinite(strict[f][own]).any() else None for f in strict}})
            for part in ("domain", "above"):
                for f in estimate:
                    for level in settings["levels"]:
                        met = own & kind[part] & (estimate[f] < level)
                        if part == "domain" and not np.array_equal(met, own & (strict[f] < level)):
                            raise ValueError("the domain is not applied in the same way")
                        for m in confirm["models"]:
                            ok = met & np.isfinite(P[f"eps_{m}"])
                            rows.append({"inflow": label, "variant": name, "part": part, "f": f, "level": level, "model": m} | class_row(P, view, ok, met, estimate[f], level, m))
    return rows, sizes, arrays


def salty_points(settings, args, logger):
    source, configs, parts, control = load(settings["source_config"]), run_configs(settings), {}, {}
    for v, (name, config) in enumerate(configs.items()):
        runs = {m: own_run(args.cache_dir, f"t14d_{name}_{m}", config, m) for m in settings["models"]}
        water = own_run(args.cache_dir, f"t14d_water_{name}", config)
        c1 = np.array([o["c1_g_per_l"] for o in runs["M0"]["outputs"]])
        x = points_of(source, config, runs, water, c1)
        share = entering_share(config, runs["M0"]["outputs"], water, c1)
        control[name] = share["difference"]
        x |= {"u_s": share["u_s"], "u_s_mean": share["u_s_mean"], "variant": np.full(x["qL"].size, v)}
        for k in KEPT:
            parts.setdefault(k, []).append(x[k])
        note(logger, f"{name}: u_s {share['u_s'].min():.6f} .. {share['u_s'].max():.6f}, c1/c1(0) {x['c1_over_c1_0'].min():.4f} .. {x['c1_over_c1_0'].max():.4f}, lateral inflow difference {share['difference']:.2e}")
    P = {k: np.concatenate(v) for k, v in parts.items()} | {"variant_names": np.array(list(configs))}
    start = next(iter(configs.values()))["transport"]["initial"]
    return P, float(start["c2_g_per_l"]) / float(start["c1_g_per_l"]), control


def base_scenario(settings, confirm, args) -> dict[str, Any]:
    """T of the base scenario at the output times; Df needs T >= 5."""
    name, T_min = settings["base_water_variant"], float(confirm["criterion"]["domain"]["T_min"])
    config = all_configs(load(settings["source_config"]))[name]
    outputs = own_run(args.own_cache_dir, f"t14b_water_{name}", config)["outputs"]
    T = np.array([o["time_day"] / column_numbers(config, o["qL_m_per_day"])["td"] for o in outputs])
    return {"last_time_day": outputs[-1]["time_day"], "T_range_at_last_time": [float(T[-1].min()), float(T[-1].max())], "points": int(T.size), "points_with_T_at_least_T_min": int((T >= T_min).sum()),
            "applies": bool((T >= T_min).any())}


def classify_stage(settings, confirm, args, started, logger) -> None:
    source = D.settings_of(confirm)
    P, gamma, control = salty_points(settings, args, logger)
    rows, sizes, arrays = classify_points(settings, confirm, source, P, gamma)
    with np.load(JSON_DIR / settings["fresh_points"]) as d:
        fresh = {k: d[k] for k in ("variant_names", "variant", "time_day", "Pe", "T", "qL", "R1", "Phi1_T", "eps_M1", "eps_M2", "u_s", "u_s_mean")}
    fresh_rows, fresh_sizes, _ = classify_points(settings, confirm, source, fresh, gamma)
    base = base_scenario(settings, confirm, args)
    view = P | {"u_lb": arrays["u_s_lower"]}
    by_variant = {str(n): ranges(view, (*RANGES, "u_s_mean", "c1_over_c1_0"), P["variant"] == v) for v, n in enumerate(P["variant_names"])}
    result = {"description": settings["description"], "gamma": gamma, "points": int(P["qL"].size), "points_defined": int(np.isfinite(P["eps_M1"]).sum()), "ranges_by_variant": by_variant, "sizes": sizes, "classes": rows,
              "max_relative_difference_of_lateral_inflow": control,
              "fresh_variants": {"points": int(fresh["qL"].size), "u_s_range": [float(fresh["u_s"].min()), float(fresh["u_s"].max())], "sizes": fresh_sizes, "classes": [r for r in fresh_rows if r["variant"] == "all"]},
              "base_scenario": base}
    save(args.out_dir / "t14d_2d.json", result, settings, started)
    np.savez_compressed(args.out_dir / "t14d_2d_points.npz", **P, **arrays)
    args.csv_dir.mkdir(parents=True, exist_ok=True)
    flat = [{k: v for k, v in r.items() if k not in ("ranges", "time_day")} | {f"{k}_{e}": r["ranges"][k][i] if k in r["ranges"] else None for k in RANGES for i, e in ((0, "min"), (2, "max"))} for r in rows]
    with (args.csv_dir / "t14d_2d_classes.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    for r in [*sizes, *(s for s in fresh_sizes if s["variant"] == "all")]:
        note(logger, str(r))
    for r in rows + result["fresh_variants"]["classes"]:
        if r["points"]:
            note(logger, f"{r['inflow']} {r['variant']} {r['part']} D{r['f']:g} {r['level']:g} {r['model']}: defined {r['defined']} violations {r['violations']} max {r['max_abs_eps']}")
    note(logger, f"base scenario {base}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14d: 2D runs and classes of Df.")
    parser.add_argument("--stage", choices=("runs", "classify"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True, help="cache of the runs of series 14d")
    parser.add_argument("--own-cache-dir", type=Path, help="cache of t14b_runs (water solution of the base scenario)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14d_2d.json")
    confirm = load(settings["confirm_config"])
    D.check_hashes(confirm)
    logger = logger_for(f"t14d_2d_{args.stage}", args.log_dir / f"t14d_2d_{args.stage}.log")
    try:
        if args.stage == "runs":
            run_stage(settings, args, started, logger)
        else:
            classify_stage(settings, confirm, args, started, logger)
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
