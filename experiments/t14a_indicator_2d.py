"""Series 14a: the 2D runs classified with the closed criterion and the background factor.

Runs: the seven variants of series 11a (its cache only, never run again) and the thin lower aquifer
of t14a_runs. Per column and output time: Pe', T (own D'_z), f = c1/(c1 - c_b) with c1(t) of M0,
eps_Delta as in series 14, E'_2D = Pe' f + sup over Phi of F4, and delta_1 = c1(M2)/c1(M0) - 1.

c1 of M0 is stored in the new runs. The cache of series 11a keeps J+ and c2 but not c1, so there c1
is recovered from J+ and c2 with the exact step and ramp responses of the aquitard column (c1, c2
linear in time between the outputs); for M2 c1 = c2 + J+ b'/(n' D'_z) is exact. The recovery is
tested on the new runs, where c1 is known (key c1_recovery).

Output: results/json/t14a_indicator_2d.json, t14a_indicator_2d_points.npz,
results/csv/t14a_indicator_2d_classes.csv, t14a_indicator_2d_validity.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from aquisalt import asymptotics as A
from aquisalt.column_background import boundary_response

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace
from .t14_indicator_2d import cached_run
from .t14a_base_models import stored_run
from .t14a_runs import thin_configs
from .t18_2d_check import column_numbers

CLASSES = ("K22_5", "K22_1", "T3_5", "T3_5_not_K22_5", "outside")


def recover_c1(config: dict[str, Any], outputs: list[dict[str, Any]]) -> np.ndarray:
    """c1 of M0 at the output times from J+, c2 and q_L, shape (time, rows, columns).

    c1 and c2 are taken piecewise linear in time between the output times, with the initial values
    of the configuration; J+ is then a sum of exact step and ramp responses of the aquitard column,
    and c1 follows time by time from a linear equation (P and D'_z of the current output time)."""
    start = config["transport"]["initial"]
    cb = float(start["cprime_g_per_l"])
    t = np.array([0.0] + [o["time_day"] for o in outputs])
    shape = outputs[0]["qL_m_per_day"].shape
    u1 = [np.full(shape, float(start["c1_g_per_l"]) - cb)]
    u2 = [np.full(shape, float(start["c2_g_per_l"]) - cb)] + [o["c2_g_per_l"] - cb for o in outputs]
    for k, o in enumerate(outputs, start=1):
        q = o["qL_m_per_day"]
        n = column_numbers(config, q)
        P, td = np.sign(q) * n["Pe"], n["td"]
        unit = float(config["transport"]["fields"]["nprime"]) * n["Dz"] / float(config["fields"]["bprime_m"])
        flux = (o["J_top_g_per_m2_day"] - q * cb) / unit                          # the uniform state c_b carries q_L c_b
        ramps = {w: [boundary_response(P, (t[k] - t[i]) / td, w, 2) for i in range(k)] + [np.zeros(shape)] for w in (1, 2)}

        def weight(w: int, i: int) -> np.ndarray:
            """Response to the linear piece that rises from 0 at t[i] to 1 at t[i+1]."""
            return (ramps[w][i] - ramps[w][i + 1]) * td / (t[i + 1] - t[i])       # noqa: B023

        known = flux - u1[0] * boundary_response(P, t[k] / td, 1, 1) + u2[0] * boundary_response(P, t[k] / td, 2, 1)
        for i in range(k):
            known = known + (u2[i + 1] - u2[i]) * weight(2, i)
            if i < k - 1:
                known = known - (u1[i + 1] - u1[i]) * weight(1, i)
        u1.append(u1[-1] + known / weight(1, k - 1))
    return np.array(u1[1:]) + cb


def points_of(settings: dict[str, Any], config: dict[str, Any], runs: dict[str, Any], c1_known: bool) -> dict[str, np.ndarray]:
    f, start = config["transport"]["fields"], config["transport"]["initial"]
    n2, b2, c1_0, cb = float(f["n2"]), float(f["b2_m"]), float(start["c1_g_per_l"]), float(start["c2_g_per_l"])
    R_v = float(f["nprime"]) * float(config["fields"]["bprime_m"]) / (n2 * b2)
    phi, c = logspace(settings["bound"]["Phi"]), settings["criterion"]
    outputs = runs["M0"]["outputs"]
    c1 = np.array([o["c1_g_per_l"] for o in outputs]) if c1_known else recover_c1(config, outputs)
    area = np.asarray(runs["M0"]["area_m2"])
    j, i = runs["M0"]["well_cells"][0]
    X, Y = np.meshgrid(runs["M0"]["x_m"], runs["M0"]["y_m"])
    distance = np.hypot(X - X[j, i], Y - Y[j, i])
    parts: dict[str, list[np.ndarray]] = {}
    for k, o in enumerate(outputs):
        q = o["qL_m_per_day"]
        n = column_numbers(config, q)
        T = o["time_day"] / n["td"]
        factor = c1[k] / (c1[k] - cb)
        load_ = n["Pe"] * factor
        value = load_ + float(c["A"]) / T
        late = T >= float(c["T_min"])
        table = np.zeros(q.shape, bool)
        for pe_max, t_min in settings["table_5_percent"]:
            table |= (load_ <= pe_max) & (T >= t_min)
        storage = np.full(T.size, np.nan)
        use = T.ravel() >= float(settings["bound"]["T_min"])
        if use.any():
            storage[use] = A.storage_error(T.ravel()[use][:, None], R_v, phi[None, :]).max(axis=1)
        delivered = n2 * b2 * (o["c2_g_per_l"] - cb) * area
        defined = delivered >= float(settings["indicator"]["undefined_fraction"]) * n2 * b2 * (c1_0 - cb) * area
        m2 = runs["M2"]["outputs"][k]
        unit = float(f["nprime"]) * n["Dz"] / float(config["fields"]["bprime_m"])
        c1_m2 = m2["c1_g_per_l"] if c1_known else m2["c2_g_per_l"] + m2["J_top_g_per_m2_day"] / unit
        row = {"time_day": np.full(q.shape, o["time_day"]), "Pe": n["Pe"], "T": T, "qL": q, "c1_M0": c1[k], "f": factor,
               "K22_5": late & (value < 0.05), "K22_1": late & (value < 0.01), "T3_5": table, "criterion_value": value,
               "E": load_ + storage.reshape(q.shape), "distance_to_well_m": distance, "delta_1": c1_m2 / c1[k] - 1.0}
        for m in settings["models"]:
            other = runs[m]["outputs"][k]
            if other["time_day"] != o["time_day"]:
                raise ValueError("output times differ between the models")
            dm = n2 * b2 * (other["c2_g_per_l"] - cb) * area
            row[f"eps_{m}"] = np.where(defined, (dm - delivered) / np.where(defined, delivered, 1.0), np.nan)
        for name, v in row.items():
            parts.setdefault(name, []).append(np.asarray(v).ravel())
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["T3_5_not_K22_5"] = out["T3_5"] & ~out["K22_5"]
    out["outside"] = ~(out["K22_5"] | out["T3_5"])
    return out


def class_rows(P: dict[str, np.ndarray], settings: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for m in settings["models"]:
        e = np.abs(P[f"eps_{m}"])
        for name in CLASSES:
            level = float(settings["class_levels"].get(name, 0.05))
            for d, pick in (("all", np.ones(e.size, bool)), ("down", P["qL"] > 0), ("up", P["qL"] < 0)):
                mask = P[name] & pick
                x = e[mask & np.isfinite(e)]
                within = e[mask & np.isfinite(e) & np.isfinite(P["E"])] <= P["E"][mask & np.isfinite(e) & np.isfinite(P["E"])]
                rows.append({"model": m, "class": name, "level": level, "direction": d, "points": int(mask.sum()), "defined": int(x.size),
                             "max_abs_eps": float(x.max()) if x.size else None, "p95_abs_eps": float(np.percentile(x, 95.0)) if x.size else None,
                             "above_level": int((x >= level).sum()), "bound_compared": int(within.size),
                             "bound_share_within": float(within.mean()) if within.size else None})
    return rows


def bound_rows(P: dict[str, np.ndarray], settings: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for m in settings["models"]:
        e = np.abs(P[f"eps_{m}"])
        use = np.isfinite(e) & np.isfinite(P["E"])
        for d, pick in (("all", use), ("down", use & (P["qL"] > 0)), ("up", use & (P["qL"] < 0))):
            x = (e - P["E"])[pick]
            rows.append({"model": m, "direction": d, "compared": int(x.size), "share_within": float((x <= 0).mean()) if x.size else None,
                         "above": int((x > 0).sum()), "max_excess_pp": float(100.0 * max(x.max(), 0.0)) if x.size else None})
    return rows


def by_time(P: dict[str, np.ndarray], settings: dict[str, Any], name: str) -> dict[str, Any]:
    """Errors of one class at every output time, and the ranges of its points above the level."""
    level, out = float(settings["class_levels"][name]), {}
    for m in settings["models"]:
        e = np.abs(P[f"eps_{m}"])
        rows = []
        for t in np.unique(P["time_day"][P[name]]):
            for d, pick in (("down", P["qL"] > 0), ("up", P["qL"] < 0)):
                k = P[name] & pick & (P["time_day"] == t) & np.isfinite(e)
                if k.any():
                    rows.append({"time_day": float(t), "direction": d, "points": int(k.sum()), "above_level": int((e[k] >= level).sum()), "max_abs_eps": float(e[k].max()),
                                 "max_E": float(P["E"][k].max()), "T_range": [float(P["T"][k].min()), float(P["T"][k].max())]})
        over = P[name] & (np.nan_to_num(e) >= level)
        ranges = {q: [float(P[q][over].min()), float(P[q][over].max())] for q in ("Pe", "T", "f", "distance_to_well_m")} if over.any() else None
        out[m] = {"rows": rows, "ranges_above_level": ranges}
    return out


def exceedances(P: dict[str, np.ndarray], settings: dict[str, Any], variant: str) -> list[dict[str, Any]]:
    rows = []
    for m in settings["models"]:
        e = P[f"eps_{m}"]
        for name in ("K22_5", "K22_1", "T3_5"):
            for k in np.flatnonzero(P[name] & (np.abs(np.nan_to_num(e)) >= float(settings["class_levels"][name]))):
                rows.append({"variant": variant, "model": m, "class": name, "time_day": float(P["time_day"][k]), "Pe_prime": float(P["Pe"][k]), "T": float(P["T"][k]),
                             "f": float(P["f"][k]), "sign": int(np.sign(P["qL"][k])), "distance_to_well_m": float(P["distance_to_well_m"][k]), "eps_Delta": float(e[k])})
    return rows


def upper_layer(P: dict[str, np.ndarray], R_1: float, quiet_Pe: float) -> dict[str, Any]:
    excess = np.abs(P["eps_M2"]) - P["E"]
    use = np.isfinite(excess) & np.isfinite(P["delta_1"])

    def rank(mask):
        if mask.sum() < 3:
            return None
        r = spearmanr(P["delta_1"][mask], excess[mask]).statistic
        return float(r) if np.isfinite(r) else None

    d = P["delta_1"]
    top = float(d.max())
    rows = []
    for t in np.unique(P["time_day"]):
        s = use & (P["time_day"] == t) & (P["Pe"] < quiet_Pe)
        if s.any():
            rows.append({"time_day": float(t), "columns": int(s.sum()), "median_delta_1": float(np.median(d[s])), "max_delta_1": float(d[s].max()),
                         "median_excess_pp": float(100 * np.median(excess[s])), "max_excess_pp": float(100 * excess[s].max()), "spearman": rank(s)})
    return {"max_delta_1": top, "min_delta_1": float(d.min()), "R_1": R_1, "max_delta_1_over_R_1": top / R_1, "compared": int(use.sum()),
            "spearman_excess_delta_1": rank(use), "spearman_quiet_columns": rank(use & (P["Pe"] < quiet_Pe)), "quiet_columns": rows}


def validity(P: dict[str, np.ndarray], config: dict[str, Any], R_1: float, settings: dict[str, Any]) -> dict[str, Any]:
    q = settings["validity"]
    f = config["transport"]["fields"]
    bp, kp, b2 = float(config["fields"]["bprime_m"]), float(config["fields"]["Kprime_m_per_day"]), float(f["b2_m"])
    R_v = float(f["nprime"]) * bp / (float(f["n2"]) * b2)
    td = bp * bp / float(f["Dprime_star_m2_per_day"])
    t_c = {f"{s:g}": bp * bp * float(s) / kp for s in q["specific_storage_1_per_m"]}
    largest = max(t_c.values())
    times = [{"time_day": float(t), "t_over_t_c_largest": float(t) / largest, "R_v_T": R_v * float(t) / td,
              "R_v_T_max_column": float(R_v * P["T"][P["time_day"] == t].max())} for t in np.unique(P["time_day"])]
    k = P["K22_5"]
    share = {s: float((P["time_day"][k] >= float(q["factor"]) * v).mean()) if k.any() else None for s, v in t_c.items()}
    split = {}
    for s, v in t_c.items():
        good = P["time_day"] >= float(q["factor"]) * v
        split[s] = {m: {"points_before_5_t_c": int((k & ~good).sum()),
                        "max_abs_eps_all": float(np.nanmax(np.abs(P[f"eps_{m}"][k]))) if (k & np.isfinite(P[f"eps_{m}"])).any() else None,
                        "max_abs_eps_after_5_t_c": float(np.nanmax(np.abs(P[f"eps_{m}"][k & good]))) if (k & good & np.isfinite(P[f"eps_{m}"])).any() else None}
                    for m in settings["models"]}
    return {"bprime_m": bp, "Kprime_m_per_day": kp, "b2_m": b2, "R_v": R_v, "R_1": R_1, "t_d_years": td / 365.0,
            "t_d_note": "with D'* (q_L = 0); T of every column uses its own D'_z", "t_c_day": t_c, "times": times, "K22_5_points": int(k.sum()),
            "K22_5_share_t_ge_5_t_c": share, "K22_5_error_split": split}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14a: 2D runs with the closed criterion.")
    parser.add_argument("--config", default="t14a_indicator_2d.json")
    parser.add_argument("--cache-dir", type=Path, required=True, help="cache of series 11a")
    parser.add_argument("--thin-cache-dir", type=Path, required=True, help="cache of t14a_runs")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14a_indicator_2d.log")
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    if [settings["class_levels"][k] for k in ("K22_5", "K22_1")] != [0.05, 0.01]:
        raise ValueError("class levels differ from the class definitions")
    logger = logger_for("t14a_2d", args.log)
    try:
        stored = json.loads((JSON_DIR / settings["source_result"]).read_text(encoding="utf-8"))
        configs = {v: stored["configs_used"][v] for v in stored["variants"] if not v.endswith(settings["exclude_suffix"])}
        old = list(configs)
        thin, _ = thin_configs(load(settings["thin_config"]))
        configs |= thin
        points, variants, recovery, listed = {}, {}, {}, []
        old_times = set(stored["configs_used"][old[0]]["time"]["output_days"])
        for v, config in configs.items():
            names = ("M0", *settings["models"])
            runs = {m: stored_run(args.thin_cache_dir, v, m, config) if v in thin else cached_run(args.cache_dir, v, m, config) for m in names}
            t = config["transport"]
            same = {"initial_lower": t["initial"]["c2_g_per_l"], "initial_aquitard": t["initial"]["cprime_g_per_l"], "lower_boundary_inflow": t["boundary_inflow_concentration_g_per_l"]["lower"]}
            b1 = float(config["initial"]["h_m"]) - float(config["fields"]["z1_m"])
            R_1 = float(t["fields"]["nprime"]) * float(config["fields"]["bprime_m"]) / (float(t["fields"]["n1"]) * b1)
            P = points_of(settings, config, runs, v in thin)
            points[v] = P
            if v in thin:
                few = [o for o in runs["M0"]["outputs"] if o["time_day"] in old_times]
                true = np.array([o["c1_g_per_l"] for o in few])
                got = recover_c1(config, few)
                cb = float(t["initial"]["c2_g_per_l"])
                recovery[v] = [{"time_day": o["time_day"], "max_relative_error_c1": float(np.abs(got[k] / true[k] - 1.0).max()),
                                "max_relative_error_f": float(np.abs(got[k] / (got[k] - cb) / (true[k] / (true[k] - cb)) - 1.0).max())} for k, o in enumerate(few)]
            listed += exceedances(P, settings, v)
            variants[v] = {"thin_lower_aquifer": v in thin, "c1_of_M0": "stored" if v in thin else "recovered from J+",
                           "background_g_per_l": same, "background_equal": len(set(same.values())) == 1, "b1_m": b1,
                           "c1_M0_range": [float(P["c1_M0"].min()), float(P["c1_M0"].max())], "f_range": [float(P["f"].min()), float(P["f"].max())],
                           "classes": class_rows(P, settings), "bound": bound_rows(P, settings), "upper_layer": upper_layer(P, R_1, float(settings["upper_layer"]["quiet_Pe"])),
                           "validity": validity(P, config, R_1, settings)}
            note(logger, f"{v}: points {P['Pe'].size}, K22_5 {int(P['K22_5'].sum())}, K22_1 {int(P['K22_1'].sum())}, T3_5 {int(P['T3_5'].sum())}")
        names = list(configs)
        pooled = {}
        for label, group in (("t18_2d_check", old), ("thin", list(thin)), ("all", names)):
            G = {k: np.concatenate([points[v][k] for v in group]) for k in points[names[0]]}
            pooled[label] = {"points": int(G["Pe"].size), "points_by_class": {c: int(G[c].sum()) for c in CLASSES}, "classes": class_rows(G, settings), "bound": bound_rows(G, settings), "K22_5_by_time": by_time(G, settings, "K22_5"),
                             "spearman_excess_delta_1": upper_layer(G, 1.0, float(settings["upper_layer"]["quiet_Pe"]))["spearman_excess_delta_1"]}
        G = {k: np.concatenate([points[v][k] for v in names]) for k in points[names[0]]}
        label = np.concatenate([np.full(points[v]["Pe"].size, n) for n, v in enumerate(names)])
        result = {"description": settings["description"], "indicator": settings["indicator"], "criterion": settings["criterion"], "class_definitions": settings["classes"],
                  "bound_definition": settings["bound"], "variants_used": names, "pooled": pooled, "exceedances_total": len(listed), "exceedances": listed[:400],
                  "exceedances_by_class": {f"{m} {c}": sum(x["model"] == m and x["class"] == c for x in listed) for m in settings["models"] for c in ("K22_5", "K22_1", "T3_5")},
                  "c1_recovery": recovery, "variants": variants}
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_dir / "t14a_indicator_2d_points.npz", variant=label, variant_names=np.array(names), thin=np.array([v in thin for v in names]), **G)
        save(args.out_dir / "t14a_indicator_2d.json", result, settings, started)
        rows = [{"variants": k} | r for k, g in [(k, pooled[k]["classes"]) for k in pooled] + [(v, variants[v]["classes"]) for v in names] for r in g]
        times = [{"variant": v, **{k: variants[v]["validity"][k] for k in ("bprime_m", "Kprime_m_per_day", "b2_m", "R_v", "R_1", "t_d_years")},
                  **{f"t_c_day_S{s}": x for s, x in variants[v]["validity"]["t_c_day"].items()}, **r} for v in names for r in variants[v]["validity"]["times"]]
        for name, table in (("classes", rows), ("validity", times)):
            with (args.csv_dir / f"t14a_indicator_2d_{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
        note(logger, f"exceedances {result['exceedances_by_class']}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
