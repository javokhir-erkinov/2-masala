"""Series 14c: the 2D points of series 14b classified with the narrowed criterion.

Stage classify  the ten variants of series 14b; points and errors from t14b_indicator_2d_points.npz,
                the concentration of the entering water from the cached runs (nothing is run again).
Stage salty     the same geometry with infiltration of c_R = 5 g/l (aquisalt runs M0, M1, M2 of
                three variants), only if the configuration asks for them.
Stage salty-classify  classes and errors of these runs.

c_in is the flow-weighted concentration of the water entering an upper cell in M0: infiltration with
c_R, positive face flows with c1 of the neighbour (or the boundary concentration), upward leakage with
c2 of the cell. The face flows follow from the stored h and H; their sum is compared with series 14b.
Definitions: configs/t14c_indicator_2d.json (committed before the results).

Output: results/json/t14c_indicator_2d.json, t14c_salty_runs.json, t14c_salty_2d.json, npz of the points.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.flow import FlowModel

from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, ROOT, cached_call, close_logger, load, logger_for, note, save
from .t14_indicator_2d import cached_run
from .t14a_base_models import stored_run
from .t14a_indicator_2d import recover_c1
from .t14a_runs import run_fields, thin_configs
from .t14b_indicator_2d import own_run, points_of
from .t14b_runs import all_configs, old_configs, water_fields


def inflow(config: dict[str, Any], flow: FlowModel, h, H, qL, c1, c2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(water, salt) entering the upper cells per area and the lateral part of the water (m/day, kg/m2/day)."""
    t = config["transport"]
    area, outer = flow.grid.area_m2, float(t["boundary_inflow_concentration_g_per_l"]["upper"])
    f = flow._transport_fluxes(h, H, qL, h, float(config["forcing"]["recharge_m_per_day"]))
    lateral, salt = np.zeros(h.shape), np.zeros(h.shape)

    def add(cells, rate, concentration):
        entering = np.maximum(rate, 0.0)
        lateral[cells] += entering
        salt[cells] += entering * concentration

    east, north = f["upper_east_face_m3_per_day"], f["upper_north_face_m3_per_day"]
    add(np.s_[:, 1:], east, c1[:, :-1])
    add(np.s_[:, :-1], -east, c1[:, 1:])
    add(np.s_[1:, :], north, c1[:-1, :])
    add(np.s_[:-1, :], -north, c1[1:, :])
    add(np.s_[:, 0], f["upper_west_boundary_m3_per_day"], outer)
    add(np.s_[:, -1], f["upper_east_boundary_m3_per_day"], outer)
    add(np.s_[0, :], f["upper_south_boundary_m3_per_day"], outer)
    add(np.s_[-1, :], f["upper_north_boundary_m3_per_day"], outer)
    recharge, up = np.asarray(f["recharge_m3_per_day"]) / area, np.maximum(-qL, 0.0)
    return recharge + lateral / area + up, recharge * float(t["recharge_concentration_g_per_l"]) + salt / area + up * c2, lateral / area


def entering_share(config, outputs, water, c1) -> dict[str, np.ndarray]:
    """u_s of every column and output time (last step and time mean) and the control of the face flows."""
    flow = FlowModel(config)
    start = config["transport"]["initial"]
    cb, scale = float(start["c2_g_per_l"]), float(start["c1_g_per_l"]) - float(start["c2_g_per_l"])
    Q, S, difference = [], [], 0.0
    for k, (o, w) in enumerate(zip(outputs, water["outputs"])):
        q, s, lateral = inflow(config, flow, w["h_m"], w["H_m"], w["qL_m_per_day"], c1[k], o["c2_g_per_l"])
        difference = max(difference, float(np.abs(lateral - w["Q_in_lateral_m_per_day"]).max() / w["Q_in_m_per_day"].max()))
        Q.append(q)
        S.append(s)
    t = np.array([o["time_day"] for o in outputs])
    water_sum, salt_sum = Q[0] * t[0], S[0] * t[0]
    last, mean = [], []
    for k in range(t.size):
        if k:
            water_sum = water_sum + 0.5 * (t[k] - t[k - 1]) * (Q[k] + Q[k - 1])
            salt_sum = salt_sum + 0.5 * (t[k] - t[k - 1]) * (S[k] + S[k - 1])
        last.append((S[k] / Q[k] - cb) / scale)
        mean.append((salt_sum / water_sum - cb) / scale)
    return {"u_s": np.concatenate([v.ravel() for v in last]), "u_s_mean": np.concatenate([v.ravel() for v in mean]), "difference": difference}


def estimates_2d(criteria: dict[str, Any], P: dict[str, np.ndarray], gamma: float, us: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    signed = np.where(P["qL"] < 0, -1.0, 1.0) * P["Pe"]
    Phi1 = P["Phi1_T"] / P["T"]
    return C.estimates(criteria, signed, P["T"], P["R1"], Phi1, gamma, gamma + us * (1.0 - gamma)), C.lower_share(P["Pe"], P["T"], P["R1"], Phi1, us)


def class_rows(settings, criteria, P, estimate, label: str) -> list[dict[str, Any]]:
    rows = []
    for name in C.names(criteria):
        for level in settings["levels"]:
            for d, pick in (("all", np.ones(P["qL"].size, bool)), ("down", P["qL"] > 0), ("up", P["qL"] < 0)):
                met = pick & (estimate[name] < level)
                for m in settings["models"]:
                    e = np.abs(P[f"eps_{m}"])
                    ok = met & np.isfinite(e)
                    x = e[ok]
                    rows.append({"inflow": label, "criterion": name, "level": level, "direction": d, "model": m, "points": int(met.sum()), "defined": int(x.size),
                                 "violations": int((x >= level).sum()), "max_abs_eps": float(x.max()) if x.size else None, "p95_abs_eps": float(np.percentile(x, 95.0)) if x.size else None})
    return rows


def ranges(P, keys, mask=None) -> dict[str, list[float]]:
    out = {}
    for k in keys:
        v = P[k] if mask is None else P[k][mask]
        if v.size:
            out[k] = [float(v.min()), float(np.median(v)), float(v.max())]
    return out


def used_shares(settings) -> tuple[list[float], float | None]:
    chosen = json.loads((JSON_DIR / "t14c_selection.json").read_text(encoding="utf-8"))["selected_f"]
    return ([chosen] if chosen is not None else list(settings["shares_if_none_selected"])), chosen


def finish(settings, criteria, P, gamma: float, name: str, args, started, extra: dict[str, Any]) -> dict[str, Any]:
    shares, chosen = used_shares(settings)
    rows, arrays = [], {}
    for label, key in (("last step", "u_s"), ("time mean", "u_s_mean")):
        estimate, low = estimates_2d(criteria, P, gamma, P[key])
        rows += class_rows(settings, criteria, P, estimate, label)
        arrays[key + "_lower"] = low
        arrays |= {f"{key}_{n}": v for n, v in estimate.items()}
        P[key + "_lower"] = low
    keys = ("u_s", "u_s_mean", "u_s_lower", "Pe", "T", "R1", "Phi1_T")
    low_f = f"C{min(shares):g}"
    inside = arrays[f"u_s_{low_f}"] < 0.05
    defined = np.isfinite(P["eps_M1"])
    by_variant = [{"variant": str(n), "points": int((P["variant"] == v).sum()), "ranges": ranges(P, keys, P["variant"] == v), f"class_{low_f}_0.05": int((inside & (P["variant"] == v)).sum()),
                   **{f"max_abs_eps_{m}": float(np.abs(P[f"eps_{m}"][(P["variant"] == v) & inside & defined]).max()) if ((P["variant"] == v) & inside & defined).any() else None for m in settings["models"]}}
                  for v, n in enumerate(P["variant_names"])]
    count = int((inside & defined).sum())
    result = {"description": settings["description"], "selected_f": chosen, "used_shares": shares, "gamma": gamma, "points": int(P["qL"].size), "points_defined": int(defined.sum()),
              "ranges": ranges(P, keys), "by_variant": by_variant, "classes": rows, "class_for_the_rule": low_f, "points_in_class_for_the_rule": count,
              "fewer_than_required": bool(count < int(settings["salty_runs_if_fewer_points_than"])), "ranges_in_class": ranges(P, keys, inside & defined)} | extra
    save(args.out_dir / f"{name}.json", result, settings, started)
    np.savez_compressed(args.out_dir / f"{name}_points.npz", **{k: v for k, v in P.items()}, **{k: v for k, v in arrays.items() if k.split("_")[-1] in (f"C{f:g}" for f in shares)})
    args.csv_dir.mkdir(parents=True, exist_ok=True)
    with (args.csv_dir / f"{name}_classes.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return result


def classify(settings, criteria, args, started, logger) -> None:
    source = load(settings["source_config"])
    with np.load(JSON_DIR / settings["source_points"]) as d:
        stored = {k: d[k] for k in d.files}
    configs = all_configs(source)
    configs.pop("base")
    old, thin = list(old_configs(source)), list(thin_configs(load(source["thin_config"]))[0])
    us, mean, control = [], [], {}
    for v, name in enumerate(stored["variant_names"]):
        config = configs[str(name)]
        if name in old:
            outputs = cached_run(args.cache_dir, str(name), "M0", config)["outputs"]
            c1 = recover_c1(config, outputs)
        else:
            run = stored_run(args.thin_cache_dir, str(name), "M0", config) if name in thin else own_run(args.own_cache_dir, f"t14b_{name}_M0", config, "M0")
            outputs = run["outputs"]
            c1 = np.array([o["c1_g_per_l"] for o in outputs])
        here = stored["variant"] == v
        if c1.size != here.sum() or np.abs(c1.ravel() / stored["c1_M0"][here] - 1.0).max() > 1e-12:
            raise ValueError(f"{name}: the points do not follow the order of series 14b")
        share = entering_share(config, outputs, own_run(args.own_cache_dir, f"t14b_water_{name}", config), c1)
        us.append(share["u_s"])
        mean.append(share["u_s_mean"])
        control[str(name)] = share["difference"]
        note(logger, f"{name}: u_s {share['u_s'].min():.4f} .. {share['u_s'].max():.4f}, lateral inflow difference {share['difference']:.2e}")
    P = {k: stored[k] for k in ("variant", "variant_names", "time_day", "Pe", "T", "qL", "R1", "Phi1_T", "c1_over_c1_0", "distance_to_well_m", "eps_M1", "eps_M2")}
    P |= {"u_s": np.concatenate(us), "u_s_mean": np.concatenate(mean)}
    start = next(iter(configs.values()))["transport"]["initial"]
    gamma = float(start["c2_g_per_l"]) / float(start["c1_g_per_l"])
    result = finish(settings, criteria, P, gamma, "t14c_indicator_2d", args, started, {"max_relative_difference_of_lateral_inflow": control})
    report(result, logger)


def report(result, logger) -> None:
    note(logger, f"points {result['points']} defined {result['points_defined']}, ranges {result['ranges']}")
    note(logger, f"{result['class_for_the_rule']} 5 %: {result['points_in_class_for_the_rule']} points, fewer than required {result['fewer_than_required']}")
    for r in result["classes"]:
        if r["direction"] == "all" and r["points"]:
            note(logger, f"{r['inflow']} {r['criterion']} {r['level']:g} {r['model']}: points {r['points']} defined {r['defined']} violations {r['violations']} max {r['max_abs_eps']}")


def salty_configs(settings) -> dict[str, dict[str, Any]]:
    configs, out = all_configs(load(settings["source_config"])), {}
    for v in settings["salty"]["variants"]:
        c = copy.deepcopy(configs[v])
        c["transport"]["recharge_concentration_g_per_l"] = float(settings["salty"]["recharge_concentration_g_per_l"])
        c["name"] = f"{v}_salty"
        out[v] = c
    return out


def salty_runs(settings, args, started, logger) -> None:
    configs, models, rows = salty_configs(settings), settings["salty"]["models"], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(cached_call, str(args.salty_cache_dir), f"t14c_salty_{v}_{m}", run_fields, configs[v], m): (v, m) for v in configs for m in models}
        futures |= {pool.submit(cached_call, str(args.salty_cache_dir), f"t14c_salty_water_{v}", water_fields, configs[v]): (v, "water") for v in configs}
        for done in as_completed(futures):
            v, m = futures[done]
            r = done.result()
            rows.setdefault(v, {})[m] = {k: r[k] for k in r if isinstance(r[k], (int, float))}
            note(logger, f"{v} {m}: water {r['max_water_relative_residual']:.2e}" + ("" if m == "water" else f", salt {r['max_salt_relative_residual']:.2e}, H above roof {r['min_confined_margin_m']:.3f} m, zs - h {r['min_surface_margin_m']:.3f} m") + f" ({r['wall_time_s']:.0f} s)")
    limit = float(settings["salty"]["balance_limit"])
    ok = {v: {"confined_every_step": all(rows[v][m]["steps_unconfined"] == 0 for m in models), "h_below_surface_every_step": all(rows[v][m]["steps_above_surface"] == 0 for m in models),
              "balances_within_limit": all(max(rows[v][m]["max_water_relative_residual"], rows[v][m]["max_salt_relative_residual"]) <= limit for m in models)} for v in configs}
    save(args.out_dir / "t14c_salty_runs.json", {"description": "runs with salty infiltration", "conditions_hold": ok, "runs": {v: {m: rows[v][m] for m in (*models, "water")} for v in configs},
                                                 "configs_used": configs}, settings, started)
    note(logger, f"conditions {ok}")


def salty_classify(settings, criteria, args, started, logger) -> None:
    source, parts, control = load(settings["source_config"]), {}, {}
    configs = salty_configs(settings)
    for v, (name, config) in enumerate(configs.items()):
        runs = {m: own_run(args.salty_cache_dir, f"t14c_salty_{name}_{m}", config, m) for m in settings["salty"]["models"]}
        water = own_run(args.salty_cache_dir, f"t14c_salty_water_{name}", config)
        c1 = np.array([o["c1_g_per_l"] for o in runs["M0"]["outputs"]])
        x = points_of(source, config, runs, water, c1)
        share = entering_share(config, runs["M0"]["outputs"], water, c1)
        control[name] = share["difference"]
        x |= {"u_s": share["u_s"], "u_s_mean": share["u_s_mean"], "variant": np.full(x["qL"].size, v)}
        for k in ("variant", "time_day", "Pe", "T", "qL", "R1", "Phi1_T", "c1_over_c1_0", "distance_to_well_m", "eps_M1", "eps_M2", "u_s", "u_s_mean"):
            parts.setdefault(k, []).append(x[k])
        note(logger, f"{name}: u_s {share['u_s'].min():.4f} .. {share['u_s'].max():.4f}, c1/c1(0) {x['c1_over_c1_0'].min():.4f} .. {x['c1_over_c1_0'].max():.4f}, lateral inflow difference {share['difference']:.2e}")
    P = {k: np.concatenate(v) for k, v in parts.items()} | {"variant_names": np.array(list(configs))}
    start = next(iter(configs.values()))["transport"]["initial"]
    result = finish(settings, criteria, P, float(start["c2_g_per_l"]) / float(start["c1_g_per_l"]), "t14c_salty_2d", args, started, {"max_relative_difference_of_lateral_inflow": control})
    report(result, logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14c: 2D points with the narrowed criterion.")
    parser.add_argument("--stage", choices=("classify", "salty", "salty-classify"), required=True)
    parser.add_argument("--cache-dir", type=Path, help="cache of series 11a")
    parser.add_argument("--thin-cache-dir", type=Path, help="cache of t14a_runs")
    parser.add_argument("--own-cache-dir", type=Path, help="cache of t14b_runs")
    parser.add_argument("--salty-cache-dir", type=Path, help="cache of the runs with salty infiltration")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14c_indicator_2d.json")
    criteria = load(settings["criterion_config"])
    logger = logger_for(f"t14c_2d_{args.stage}", args.log_dir / f"t14c_2d_{args.stage}.log")
    try:
        if args.stage == "classify":
            classify(settings, criteria, args, started, logger)
        elif args.stage == "salty":
            salty_runs(settings, args, started, logger)
        else:
            salty_classify(settings, criteria, args, started, logger)
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
