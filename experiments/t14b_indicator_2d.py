"""Series 14b: the 2D runs compared with the bound that contains the finite upper aquifer.

Runs: the seven variants of series 11a and the two thin variants of series 14a (caches only, never
run again), thin_b01 and the water-only runs of t14b_runs. Every column and output time, from M0:
    b1 = h - z1, R1 = n' b'/(n1 b1), t_1 = n1 b1/Q_in, Phi1 T = t/t_1, gamma_t = c_b/c1(t),
    E''_2D  = A(Pe', gamma_t) + sup over Phi of F4 + E_up,   E''c_2D the same with min(1, 1/(Phi1 T)) = 1.
Q_in, the classes and the levels are defined in configs/t14b_indicator_2d.json (committed before the
results). Bounds beside them: E_2D of series 14; E''_2D with gamma_0 and with the time mean of Q_in.

c1 of M0 of series 11a is recovered as in series 14a; for b' = 0.5 m the recovery is compared with a
run that stores c1. Above the limit of the configuration the stored c1 of stage long is required.

Output: results/json/t14b_indicator_2d.json, t14b_indicator_2d_points.npz,
results/csv/t14b_indicator_2d_classes.csv, t14b_indicator_2d_outside.csv.gz.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import asymptotics as A

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace
from .t14_indicator_2d import cached_run
from .t14a_base_models import stored_run
from .t14a_indicator_2d import recover_c1
from .t14a_runs import thin_configs
from .t14b_runs import all_configs, old_configs, recovery_config, thin_b01_config
from .t14b_two_reservoir import advective_supremum, upper_term
from .t18_2d_check import column_numbers

CLASSES = ("K22b_5", "K22b_1", "outside")
BOUNDS = ("E2", "E2c", "E14", "E2_gamma0", "E2_Qmean")
OUTSIDE = ("time_day", "Pe", "T", "R1", "Phi1_T", "c1_over_c1_0", "qL", "distance_to_well_m", "gamma_t", "A", "storage", "E_up", "E2", "eps_M2")


def own_run(cache_dir: Path, name: str, *inputs: Any) -> dict[str, Any]:
    digest = hashlib.sha256(json.dumps([name, inputs], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"{name}_{digest}.pkl"
    if not path.exists():
        raise SystemExit(f"run not found: {path} (start experiments.t14b_runs first)")
    with path.open("rb") as stream:
        return pickle.load(stream)


def recovery_check(settings, args) -> dict[str, Any]:
    """Recovered c1 of b0.5_fK0.01 against the run that stores c1 (2 years)."""
    q = settings["c1_recovery_check"]
    config = old_configs(settings)[q["variant"]]
    short = recovery_config(settings)
    fresh = own_run(args.own_cache_dir, f"t14b_recovery_{q['variant']}_M0", short, "M0")["outputs"]
    old = cached_run(args.cache_dir, q["variant"], "M0", config)["outputs"][: len(fresh)]
    got, cb = recover_c1(config, old), float(config["transport"]["initial"]["c2_g_per_l"])
    rows = []
    for k, (a, b) in enumerate(zip(fresh, old)):
        if a["time_day"] != b["time_day"]:
            raise ValueError("output times of the recovery check differ")
        true = a["c1_g_per_l"]
        T = a["time_day"] / column_numbers(config, b["qL_m_per_day"])["td"]
        rows.append({"time_day": a["time_day"], "T_range": [float(T.min()), float(T.max())], "max_relative_error_c1": float(np.abs(got[k] / true - 1.0).max()),
                     "max_relative_error_f": float(np.abs(got[k] / (got[k] - cb) / (true / (true - cb)) - 1.0).max()),
                     "rerun_bitwise": {n: bool(np.array_equal(a[n], b[n])) for n in ("c2_g_per_l", "qL_m_per_day", "J_top_g_per_m2_day")}})
    worst = max(r["max_relative_error_c1"] for r in rows)
    return {"variant": q["variant"], "rows": rows, "max_relative_error_c1": worst, "limit": q["limit"], "long_runs_required": bool(worst > float(q["limit"]))}


def water_agreement(water: dict[str, Any], outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Largest differences between the water-only run and the cached salt run."""
    out: dict[str, Any] = {}
    for name in ("qL_m_per_day", "h_m", "H_m"):
        if name in outputs[0]:
            d = [float(np.abs(a[name] - b[name]).max()) for a, b in zip(water["outputs"], outputs)]
            out[name] = {"max_abs_difference": max(d), "bitwise": bool(max(d) == 0.0)}
    if [o["time_day"] for o in water["outputs"]] != [o["time_day"] for o in outputs]:
        raise ValueError("output times of the water run differ")
    return out


def points_of(settings, config, runs, water, c1) -> dict[str, np.ndarray]:
    f, start = config["transport"]["fields"], config["transport"]["initial"]
    n1, n2, b2, nprime, bprime = (float(v) for v in (f["n1"], f["n2"], f["b2_m"], f["nprime"], config["fields"]["bprime_m"]))
    c1_0, cb = float(start["c1_g_per_l"]), float(start["c2_g_per_l"])
    R_v, phi, c = nprime * bprime / (n2 * b2), logspace(settings["bound"]["Phi"]), settings["criterion"]
    j, i = runs["M0"]["well_cells"][0]
    X, Y = np.meshgrid(runs["M0"]["x_m"], runs["M0"]["y_m"])
    distance = np.hypot(X - X[j, i], Y - Y[j, i])
    parts: dict[str, list[np.ndarray]] = {}
    for k, (o, w) in enumerate(zip(runs["M0"]["outputs"], water["outputs"])):
        t, q = o["time_day"], o["qL_m_per_day"]
        n = column_numbers(config, q)
        Pe, T = n["Pe"], t / n["td"]
        gamma_t = cb / c1[k]
        if gamma_t.max() >= 1.0:
            raise ValueError("c1 of M0 falls to the background; the indicator has no scale")
        b1 = w["b1_m"]
        R1 = nprime * bprime / (n1 * b1)
        t1, t1_mean = n1 * b1 / w["Q_in_m_per_day"], n1 * b1 / w["Q_in_mean_m_per_day"]
        storage = np.full(T.size, np.nan)
        use = T.ravel() >= float(settings["bound"]["T_min"])
        if use.any():
            storage[use] = A.storage_error(T.ravel()[use][:, None], R_v, phi[None, :]).max(axis=1)
        storage = storage.reshape(T.shape)
        # Phi1 T = t/t_1 is formed with the physical time, so T enters E_up only through Pe' T
        up = {name: upper_term(R1, Pe, T, g, t / tau / T) for name, g, tau in (("main", gamma_t, t1), ("gamma0", cb / c1_0, t1), ("Qmean", gamma_t, t1_mean))}
        open_up = upper_term(R1, Pe, T, gamma_t, 0.0)
        a_t = advective_supremum(Pe, gamma_t)
        value = a_t + float(c["A_storage"]) / T + up["main"]
        late = T >= float(c["T_min"])
        defined = (o["c2_g_per_l"] - cb) >= float(settings["indicator"]["undefined_fraction"]) * (c1_0 - cb)
        row = {"time_day": np.full(q.shape, t), "Pe": Pe, "T": T, "qL": q, "distance_to_well_m": distance, "c1_M0": c1[k], "c1_over_c1_0": c1[k] / c1_0, "gamma_t": gamma_t,
               "b1_m": b1, "R1": R1, "Q_in": w["Q_in_m_per_day"], "Q_in_lateral": w["Q_in_lateral_m_per_day"], "evaporation": w["evaporation_m_per_day"], "t1_day": t1, "Phi1_T": t / t1, "Phi1_T_mean": t / t1_mean,
               "A": a_t, "storage": storage, "E_up": up["main"], "criterion_value": value, "K22b_5": late & (value < 0.05), "K22b_1": late & (value < 0.01),
               "E2": a_t + storage + up["main"], "E2c": a_t + storage + open_up, "E14": Pe + storage, "E2_gamma0": advective_supremum(Pe, cb / c1_0) + storage + up["gamma0"],
               "E2_Qmean": a_t + storage + up["Qmean"]}
        for m in settings["models"]:
            other = runs[m]["outputs"][k]
            if other["time_day"] != t:
                raise ValueError("output times differ between the models")
            base = o["c2_g_per_l"] - cb
            row[f"eps_{m}"] = np.where(defined, (other["c2_g_per_l"] - o["c2_g_per_l"]) / np.where(defined, base, 1.0), np.nan)
        for name, v in row.items():
            parts.setdefault(name, []).append(np.asarray(v).ravel())
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["outside"] = ~out["K22b_5"]
    return out


def directions(P):
    return (("all", np.ones(P["qL"].size, bool)), ("down", P["qL"] > 0), ("up", P["qL"] < 0))


def class_rows(P, settings) -> list[dict[str, Any]]:
    rows = []
    for m in settings["models"]:
        e = np.abs(P[f"eps_{m}"])
        for name in CLASSES:
            level = float(settings["class_levels"][name])
            for d, pick in directions(P):
                mask = P[name] & pick
                x = e[mask & np.isfinite(e)]
                row = {"model": m, "class": name, "level": level, "direction": d, "points": int(mask.sum()), "defined": int(x.size), "max_abs_eps": float(x.max()) if x.size else None,
                       "p95_abs_eps": float(np.percentile(x, 95.0)) if x.size else None, "above_level": int((x >= level).sum())}
                for b in ("E2", "E2c"):
                    use = mask & np.isfinite(e) & np.isfinite(P[b])
                    over = (e - P[b])[use]
                    row |= {f"{b}_compared": int(use.sum()), f"{b}_share_within": float((over <= 0).mean()) if over.size else None,
                            f"{b}_max_excess_pp": float(100.0 * max(over.max(), 0.0)) if over.size else None}
                rows.append(row)
    return rows


def coverage(P, settings) -> list[dict[str, Any]]:
    rows = []
    for m in settings["models"]:
        e = np.abs(P[f"eps_{m}"])
        for b in BOUNDS:
            for d, pick in directions(P):
                use = pick & np.isfinite(e) & np.isfinite(P[b])
                x = (e - P[b])[use]
                rows.append({"model": m, "bound": b, "direction": d, "compared": int(x.size), "share_within": float((x <= 0).mean()) if x.size else None, "above": int((x > 0).sum()),
                             "max_excess_pp": float(100.0 * max(x.max(), 0.0)) if x.size else None, "median_bound_over_abs_eps": float(np.median(P[b][use] / e[use])) if x.size else None})
    return rows


def outside_summary(P, settings, names) -> dict[str, Any]:
    """Where |eps_M2| and |eps_M1| exceed E''_2D, by salinisation, time, variant and direction."""
    edges, out = settings["salinisation_bins_c1_over_c1_0"], {}
    for m in settings["models"]:
        e = np.abs(P[f"eps_{m}"])
        use = np.isfinite(e) & np.isfinite(P["E2"])
        over = use & (e > P["E2"])
        x = P["c1_over_c1_0"]
        bins = []
        for a, b in zip(edges[:-1], edges[1:]):
            k = (x >= a) & (x < b)
            if (use & k).any():
                bins.append({"from": a, "to": b, "compared": int((use & k).sum()), "outside": int((over & k).sum()),
                             "max_excess_pp": float(100.0 * (e - P["E2"])[over & k].max()) if (over & k).any() else 0.0})
        out[m] = {"outside": int(over.sum()), "compared": int(use.sum()), "by_c1_over_c1_0": bins,
                  "by_time": [{"time_day": float(t), "compared": int((use & (P["time_day"] == t)).sum()), "outside": int((over & (P["time_day"] == t)).sum())} for t in np.unique(P["time_day"])],
                  "by_direction": {d: int((over & k).sum()) for d, k in directions(P)},
                  "by_variant": {n: int((over & (P["variant"] == v)).sum()) for v, n in enumerate(names)},
                  "ranges": {k: [float(P[k][over].min()), float(np.median(P[k][over])), float(P[k][over].max())] for k in OUTSIDE} if over.any() else None}
    return out


def percentiles(values: np.ndarray, q) -> dict[str, float]:
    return {f"p{v:g}": float(np.percentile(values, v)) for v in q}


def base_scenario(settings, config, water) -> dict[str, Any]:
    q, f = settings["base_scenario"], config["transport"]["fields"]
    o = [x for x in water["outputs"] if x["time_day"] == float(q["time_day"])][0]
    n1 = float(f["n1"])
    R1 = float(f["nprime"]) * float(config["fields"]["bprime_m"]) / (n1 * o["b1_m"])
    t1, mean = n1 * o["b1_m"] / o["Q_in_m_per_day"] / 365.0, n1 * o["b1_m"] / o["Q_in_mean_m_per_day"] / 365.0
    number = column_numbers(config, o["qL_m_per_day"])
    p = q["percentiles"]
    shares = {k: percentiles(o[f"Q_in_{k}_m_per_day"] / o["Q_in_m_per_day"], p) for k in ("recharge", "lateral", "leakage_up")}
    return {"time_day": o["time_day"], "columns": int(R1.size), "R1": percentiles(R1, p), "t1_years": percentiles(t1, p), "t1_years_with_mean_Q_in": percentiles(mean, p),
            "Phi1_T": percentiles(o["time_day"] / 365.0 / t1, p), "T": percentiles(o["time_day"] / number["td"], p), "Pe_prime": percentiles(number["Pe"], p),
            "share_of_Q_in": shares, "b1_m": percentiles(o["b1_m"], p), "note": "percentiles over the columns describe the spread; they are not limits"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14b: 2D runs with the finite upper aquifer.")
    parser.add_argument("--config", default="t14b_indicator_2d.json")
    parser.add_argument("--cache-dir", type=Path, required=True, help="cache of series 11a")
    parser.add_argument("--thin-cache-dir", type=Path, required=True, help="cache of t14a_runs")
    parser.add_argument("--own-cache-dir", type=Path, required=True, help="cache of t14b_runs")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14b_indicator_2d.log")
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    if [settings["class_levels"][k] for k in ("K22b_5", "K22b_1")] != [0.05, 0.01]:
        raise ValueError("class levels differ from the class definitions")
    logger = logger_for("t14b_2d", args.log)
    try:
        configs = all_configs(settings)
        base = configs.pop("base")
        old, thin = list(old_configs(settings)), list(thin_configs(load(settings["thin_config"]))[0])
        own_settings, _, _ = thin_b01_config(settings)
        state = json.loads((JSON_DIR / "t14b_thin_b01.json").read_text(encoding="utf-8"))["conditions_hold"]
        if not all(all(v.values()) for v in state.values()):
            raise SystemExit(f"a condition of the new runs fails: {state}")
        recovery = recovery_check(settings, args)
        note(logger, f"recovered c1 of {recovery['variant']}: max relative error {recovery['max_relative_error_c1']:.3e}")
        points, variants = {}, {}
        for v, config in configs.items():
            names = ("M0", *settings["models"])
            if v in old:
                runs = {m: cached_run(args.cache_dir, v, m, config) for m in names}
                if recovery["long_runs_required"] and v.startswith("b0.5"):
                    c1, source = np.array([o["c1_g_per_l"] for o in own_run(args.own_cache_dir, f"t14b_{v}_M0", config, "M0")["outputs"]]), "stored (stage long)"
                else:
                    c1, source = recover_c1(config, runs["M0"]["outputs"]), "recovered from J+"
            else:
                runs = {m: stored_run(args.thin_cache_dir, v, m, config) if v in thin else own_run(args.own_cache_dir, f"t14b_{v}_{m}", config, m) for m in names}
                c1, source = np.array([o["c1_g_per_l"] for o in runs["M0"]["outputs"]]), "stored"
            water = own_run(args.own_cache_dir, f"t14b_water_{v}", config)
            P = points_of(settings, config, runs, water, c1)
            points[v] = P
            variants[v] = {"c1_of_M0": source, "water_agreement": water_agreement(water, runs["M0"]["outputs"]),
                           "ranges": {k: [float(np.min(P[k])), float(np.median(P[k])), float(np.max(P[k]))] for k in ("b1_m", "R1", "t1_day", "Phi1_T", "T", "Pe", "c1_over_c1_0")},
                           "classes": class_rows(P, settings), "coverage": coverage(P, settings)}
            note(logger, f"{v}: K22b_5 {int(P['K22b_5'].sum())}, K22b_1 {int(P['K22b_1'].sum())}, R1 {np.median(P['R1']):.4f}")
        names = list(configs)
        for n, v in enumerate(names):
            points[v]["variant"] = np.full(points[v]["Pe"].size, n)
        groups = {"t18_2d_check": old, "thin": thin, "thin_b01": ["thin_b01"], "all": names}
        pooled = {}
        for label, group in groups.items():
            G = {k: np.concatenate([points[v][k] for v in group]) for k in points[names[0]]}
            pooled[label] = {"points": int(G["Pe"].size), "points_by_class": {c: int(G[c].sum()) for c in CLASSES}, "classes": class_rows(G, settings), "coverage": coverage(G, settings),
                             "outside": outside_summary(G, settings, names)}
        earlier = json.loads((JSON_DIR / settings["coverage_series_14"]["file"]).read_text(encoding="utf-8"))["pooled_bound"]
        side = {}
        for m in settings["models"]:
            r = [x for x in earlier if x["model"] == m and x["direction"] == "all"]
            whole = [x for x in r if x["class"] == "all"] or r
            compared, above = sum(x["compared"] for x in whole), sum(x["above"] for x in whole)
            mine = [x for x in pooled["t18_2d_check"]["coverage"] if x["model"] == m and x["bound"] == "E14" and x["direction"] == "all"][0]
            side[m] = {"compared": compared, "above": above, "share_within": 1.0 - above / compared, "same_here": bool(mine["compared"] == compared and mine["above"] == above)}
        result = {"description": settings["description"], "definitions": {k: settings[k] for k in ("indicator", "criterion", "classes", "bound", "local_quantities")}, "variants_used": names,
                  "c1_recovery_check": recovery, "pooled": pooled, "coverage_series_14": side, "base_scenario": base_scenario(settings, base, own_run(args.own_cache_dir, "t14b_water_base", base)),
                  "variants": variants}
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_dir / "t14b_indicator_2d_points.npz", variant_names=np.array(names), thin=np.array([v in thin for v in names]), **G)
        e = np.abs(G["eps_M2"])
        listed = np.flatnonzero(np.isfinite(e) & np.isfinite(G["E2"]) & (e > G["E2"]))
        with (args.csv_dir / "t14b_indicator_2d_outside.csv.gz").open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as packed:
            stream = io.TextIOWrapper(packed, encoding="utf-8", newline="")
            w = csv.writer(stream)
            w.writerow(["variant", *OUTSIDE])
            for k in listed:
                w.writerow([names[int(G["variant"][k])], *(f"{G[c][k]:.10g}" for c in OUTSIDE)])
            stream.flush()
            stream.detach()
        with (args.csv_dir / "t14b_indicator_2d_classes.csv").open("w", encoding="utf-8", newline="") as stream:
            rows = [{"variants": k} | r for k in pooled for r in pooled[k]["classes"]] + [{"variants": v} | r for v in names for r in variants[v]["classes"]]
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        save(args.out_dir / "t14b_indicator_2d.json", result, settings, started)
        for label in pooled:
            for r in pooled[label]["coverage"]:
                if r["direction"] == "all" and r["compared"]:
                    note(logger, f"{label} {r['model']} {r['bound']}: within {100 * r['share_within']:.2f} %, above {r['above']}, max excess {r['max_excess_pp']:.3f} pp")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
