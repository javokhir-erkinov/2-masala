"""Series 14: the 2D runs of series 11a analysed with one indicator.

eps_Delta = (dm2_Mk - dm2_M0) / dm2_M0, dm2 = m2(t) - m2(0): relative error of the salt mass
delivered to the lower layer since t = 0. Undefined where dm2_M0 < 0.01 n2 b2 (c1(0) - c2(0)) A.
The indicator is written in configs/t14_indicator_2d.json (committed before the analysis).
In the column problem c2(0) = 0, so eps_Delta = eps there (asserted in t14_formula_map).

The runs are read from the cache of series 11a only; a missing file stops the script. Classes
A/B/C, Pe' and t/t_d as in t18_2d_check. Every column is also compared with
E_2D = Pe' + sup over Phi of eps_st(T; R_v, Phi) (F4, R_v from the variant), T >= 1.

Output: results/json/t14_indicator_2d.json, t14_indicator_2d_points.npz,
results/csv/t14_indicator_2d_summary.csv and t14_indicator_2d_above_bound.csv.gz.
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
from .t18_2d_check import classify, column_numbers

CLASSES = "ABC"


def cached_run(cache_dir: Path, variant: str, model: str, config: dict[str, Any]) -> dict[str, Any]:
    """The pickled run of series 11a; the file name carries the hash of its full input."""
    name = f"t18_2d_{variant}_{model}"
    digest = hashlib.sha256(json.dumps([name, (config, model)], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"{name}_{digest}.pkl"
    if not path.exists():
        raise SystemExit(f"cache file not found: {path} (the 2D model is not run again)")
    with path.open("rb") as stream:
        return pickle.load(stream)


def variant_points(settings: dict[str, Any], rule: dict[str, Any], config: dict[str, Any], runs: dict[str, Any],
                   models: list[str]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    f = config["transport"]["fields"]
    n2, b2 = float(f["n2"]), float(f["b2_m"])
    start = config["transport"]["initial"]
    c1_0, c2_0 = float(start["c1_g_per_l"]), float(start["c2_g_per_l"])
    ratio = float(f["nprime"]) * float(config["fields"]["bprime_m"]) / (n2 * b2)
    phi = logspace(settings["bound"]["Phi"])
    m0 = runs["M0"]
    area = np.asarray(m0["area_m2"])
    j, i = m0["well_cells"][0]
    X, Y = np.meshgrid(m0["x_m"], m0["y_m"])
    distance = np.hypot(X - X[j, i], Y - Y[j, i])
    floor = float(settings["indicator"]["undefined_fraction"]) * n2 * b2 * (c1_0 - c2_0) * area      # kg
    parts: dict[str, list[np.ndarray]] = {}

    def add(name: str, values: np.ndarray) -> None:
        parts.setdefault(name, []).append(np.asarray(values).ravel())

    for k, out in enumerate(m0["outputs"]):
        q = out["qL_m_per_day"]
        number = column_numbers(config, q)
        T = out["time_day"] / number["td"]
        delivered = n2 * b2 * (out["c2_g_per_l"] - c2_0) * area
        defined = delivered >= floor
        # sup over Phi of F4, column by column (T differs where D'_z contains dispersion)
        storage = np.full(T.size, np.nan)
        late = T.ravel() >= float(settings["bound"]["T_min"])
        if late.any():
            storage[late] = A.storage_error(T.ravel()[late][:, None], ratio, phi[None, :]).max(axis=1)
        add("time_day", np.full(q.size, out["time_day"]))
        for name, values in (("Pe", number["Pe"]), ("T", T), ("qL", q), ("cls", classify(rule, number["Pe"], T)),
                             ("distance_to_well_m", distance), ("delivered_M0_over_scale", delivered / floor
                              * float(settings["indicator"]["undefined_fraction"])),
                             ("E_2D", number["Pe"].ravel() + storage)):
            add(name, values)
        for model in models:
            other = runs[model]["outputs"][k]
            if other["time_day"] != out["time_day"]:
                raise ValueError("output times differ between the models")
            dmk = n2 * b2 * (other["c2_g_per_l"] - c2_0) * area
            add(f"eps_{model}", np.where(defined, (dmk - delivered) / np.where(defined, delivered, 1.0), np.nan))
    return {k: np.concatenate(v) for k, v in parts.items()}, {"R_v": ratio, "c1_0": c1_0, "c2_0": c2_0}


def directions(q: np.ndarray) -> dict[str, np.ndarray]:
    return {"all": np.ones(q.size, bool), "down": q > 0, "up": q < 0}


def class_table(P: dict[str, np.ndarray], models: list[str], limit: float) -> list[dict[str, Any]]:
    rows = []
    for model in models:
        eps = P[f"eps_{model}"]
        for c, name in enumerate(CLASSES):
            for d, pick in directions(P["qL"]).items():
                mask = (P["cls"] == c) & pick
                e = np.abs(eps[mask & np.isfinite(eps)])
                rows.append({"model": model, "class": name, "direction": d, "points": int(mask.sum()), "defined": int(e.size),
                             "undefined_share": float(1.0 - e.size / mask.sum()) if mask.any() else None,
                             "max_abs_eps": float(e.max()) if e.size else None,
                             "p95_abs_eps": float(np.percentile(e, 95.0)) if e.size else None,
                             "share_above_limit": float(np.mean(e >= limit)) if e.size else None,
                             "points_above_limit": int((e >= limit).sum())})
    return rows


def bound_table(P: dict[str, np.ndarray], models: list[str], T_min: float) -> list[dict[str, Any]]:
    rows = []
    for model in models:
        eps = np.abs(P[f"eps_{model}"])
        for name in (*CLASSES, "all"):
            for d, pick in directions(P["qL"]).items():
                mask = pick & np.isfinite(eps) & ((P["cls"] == CLASSES.index(name)) if name != "all" else True)
                use = mask & (P["T"] >= T_min)
                ratio = eps[use] / P["E_2D"][use]
                rows.append({"model": model, "class": name, "direction": d, "defined": int(mask.sum()),
                             "defined_T_lt_min": int((mask & ~use).sum()), "compared": int(use.sum()),
                             "share_within": float(np.mean(ratio <= 1.0)) if use.any() else None,
                             "above": int((ratio > 1.0).sum()),
                             "max_ratio": float(ratio.max()) if use.any() else None,
                             "max_excess_pp": float(100.0 * max((eps[use] - P["E_2D"][use]).max(), 0.0)) if use.any() else None})
    return rows


def upper_layer_diagnostic(runs: dict[str, Any], P: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Why the column bound can be exceeded: in the 2D model the salt stored in the aquitard of M0 is
    taken from the upper layer, so c1 differs between M0 and M2; in the column problem c1 is fixed.
    Domain totals at every output time, beside the median excess of |eps_Delta| over E_2D."""
    rows = []
    for out0, out2 in zip(runs["M0"]["outputs"], runs["M2"]["outputs"]):
        upper0, upper2 = out0["masses_kg"]["upper_kg"], out2["masses_kg"]["upper_kg"]
        pick = (P["time_day"] == out0["time_day"]) & np.isfinite(P["eps_M2"]) & np.isfinite(P["E_2D"])
        quiet = pick & (P["Pe"] < 1e-3)                      # columns almost without advection
        excess = np.abs(P["eps_M2"]) - P["E_2D"]
        rows.append({"time_day": out0["time_day"], "upper_mass_M2_minus_M0_over_M0": (upper2 - upper0) / upper0,
                     "aquitard_mass_M0_over_upper_mass_M0": out0["masses_kg"]["aquitard_kg"] / upper0,
                     "compared_columns": int(pick.sum()),
                     "median_excess_over_E_2D": float(np.median(excess[pick])) if pick.any() else None,
                     "columns_Pe_lt_0.001": int(quiet.sum()),
                     "median_excess_Pe_lt_0.001": float(np.median(excess[quiet])) if quiet.any() else None})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14: one indicator for the 2D runs of series 11a.")
    parser.add_argument("--config", default="t14_indicator_2d.json")
    parser.add_argument("--cache-dir", type=Path, required=True, help="cache of series 11a")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14_indicator_2d.log")
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    logger = logger_for("t14_2d", args.log)
    try:
        stored = json.loads((JSON_DIR / settings["source_result"]).read_text(encoding="utf-8"))
        rule = stored["settings"]["rule"]
        limit, T_min = float(rule["error_limit"]), float(settings["bound"]["T_min"])
        models = settings["models"]
        variants = [v for v in stored["variants"] if not v.endswith(settings["exclude_suffix"])]
        points, result = {}, {}
        for v in variants:
            config = stored["configs_used"][v]
            runs = {m: cached_run(args.cache_dir, v, m, config) for m in ("M0", *models)}
            P, info = variant_points(settings, rule, config, runs, models)
            points[v] = P
            result[v] = info | {"classes": class_table(P, models, limit), "bound": bound_table(P, models, T_min),
                                "upper_layer_diagnostic": upper_layer_diagnostic(runs, P)}
            note(logger, f"{v}: {P['Pe'].size} points, defined {int(np.isfinite(P['eps_M2']).sum())}")
        pooled = {k: np.concatenate([points[v][k] for v in variants]) for k in points[variants[0]]}
        label = np.concatenate([np.full(points[v]["Pe"].size, n) for n, v in enumerate(variants)])
        violations, above = [], []
        for model in models:
            e = pooled[f"eps_{model}"]
            for k in np.flatnonzero((pooled["cls"] == 0) & np.isfinite(e) & (np.abs(np.nan_to_num(e)) >= limit)):
                violations.append({"variant": variants[label[k]], "model": model, "time_day": float(pooled["time_day"][k]),
                                   "Pe_prime": float(pooled["Pe"][k]), "T": float(pooled["T"][k]), "qL_sign": int(np.sign(pooled["qL"][k])),
                                   "distance_to_well_m": float(pooled["distance_to_well_m"][k]), "eps_Delta": float(e[k])})
            use = np.isfinite(e) & (pooled["T"] >= T_min)
            for k in np.flatnonzero(use & (np.abs(np.nan_to_num(e)) > np.nan_to_num(pooled["E_2D"]))):
                above.append([model, variants[label[k]], CLASSES[pooled["cls"][k]]] + [repr(float(pooled[n][k])) for n in
                             ("time_day", "Pe", "T", "qL", "distance_to_well_m", f"eps_{model}", "E_2D")])
        times = [{"time_day": float(t), "model": m, "class": name, "points": int(s.sum()), "defined": int((s & np.isfinite(pooled[f"eps_{m}"])).sum()),
                  "max_abs_eps": float(np.nanmax(np.abs(pooled[f"eps_{m}"][s]))) if np.isfinite(pooled[f"eps_{m}"][s]).any() else None}
                 for t in np.unique(pooled["time_day"]) for m in models for c, name in enumerate(CLASSES)
                 for s in [(pooled["time_day"] == t) & (pooled["cls"] == c)]]
        summary = {
            "description": settings["description"], "indicator": settings["indicator"], "bound_definition": settings["bound"], "rule": rule,
            "variants_used": variants, "points": int(label.size),
            "defined": int(np.isfinite(pooled["eps_M2"]).sum()), "points_T_lt_1": int((pooled["T"] < T_min).sum()),
            "pooled_classes": class_table(pooled, models, limit), "pooled_bound": bound_table(pooled, models, T_min),
            "per_time": times, "violations_class_A_count": {m: sum(x["model"] == m for x in violations) for m in models},
            "violations_class_A": violations, "above_bound_file": "results/csv/t14_indicator_2d_above_bound.csv.gz",
            "above_bound_count": {m: sum(x[0] == m for x in above) for m in models}, "variants": result}
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_dir / "t14_indicator_2d_points.npz", variant=label, variant_names=np.array(variants), **pooled)
        save(args.out_dir / "t14_indicator_2d.json", summary, settings, started)
        with (args.csv_dir / "t14_indicator_2d_summary.csv").open("w", encoding="utf-8", newline="") as stream:
            rows = [{"variant": v} | r for v, t in [("all", summary["pooled_classes"])] + [(v, result[v]["classes"]) for v in variants] for r in t]
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        path = args.csv_dir / "t14_indicator_2d_above_bound.csv.gz"
        with gzip.GzipFile(path, "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["model", "variant", "class", "time_day", "Pe_prime", "T", "qL_m_per_day", "distance_to_well_m", "eps_Delta", "E_2D"])
            w.writerows(above)
        note(logger, f"class A points above {limit:g}: {summary['violations_class_A_count']}; above E_2D: {summary['above_bound_count']}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
