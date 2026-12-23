"""Series 20: worst error over R resolved, tau*, limits and storage values.

Worst error at (Pe', tau): max |eps| over both leakage directions, the Phi nodes and R in [1e-3, 10].
R is resolved: 400 log-spaced nodes joined with the R nodes of the source map, then for every
(direction, Phi) a golden-section search over ln R between the two neighbours of its largest node.
Variant 'defined' excludes nodes where M0 changed the lower layer by less than 1 % of its capacity,
variant 'all' keeps them (as max_abs_eps_M2_all of t14_formula_map). tau* follows
t14_formula_map.time_limit (called) with this worst error.

a) gamma = 0 map (t14_formula_map.errors); b) background (t14a_background method); c) expected values;
d) largest Pe' at tau = 1000 (M2) and M1 limits; e) tau S(tau) (t17_storage_table.supremum);
f) Eq. (20) against M2a; g) R-resolved field on the Fig. 2a grid.

Output: results/json/t20_worst_case.json, t20_worst_case.npz. Settings: configs/t20_audit_v09.json.
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from aquisalt import asymptotics as A
from aquisalt import column_background as B
from aquisalt.column_exact import c2_exact

from . import t14c_criteria as C
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14_formula_map import errors, largest, logspace, time_limit
from .t17_storage_table import supremum as storage_supremum_P0

GOLD = (math.sqrt(5.0) - 1.0) / 2.0
CHUNK_POINTS = 120_000          # nodes per evaluation call (memory of the vectorised inversion)
SIGNS = np.array([1.0, -1.0])


# ------------------------------------------------------------------ errors
def abs_eps(kind: str, gamma: float, floor: float, P, T, R, F) -> tuple[np.ndarray, np.ndarray]:
    """(|eps|, defined) for kind 'M2' or 'M1' (gamma = 0 map) or 'background' (M2 with gamma)."""
    if kind in ("M1", "M2"):
        ln0, e = errors(P, T, R, F, (kind,))
        return np.abs(e[kind]), ln0 >= np.log(floor)
    base = c2_exact("M0", P, T, R, F)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(B.u2_quasi_steady(P, T, R, F, gamma) / base - 1.0), base >= floor


def clean(v: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(v), -1.0, v)


def golden_max(f, a: np.ndarray, b: np.ndarray, iterations: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised golden-section search for a maximum of f on [a, b]; returns (x, f(x))."""
    c, d = b - GOLD * (b - a), a + GOLD * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iterations):
        left = fc >= fd
        a, b = np.where(left, a, c), np.where(left, d, b)
        c_new = np.where(left, b - GOLD * (b - a), d)
        d_new = np.where(left, c, a + GOLD * (b - a))
        f_new = f(np.where(left, c_new, d_new))
        fc, fd = np.where(left, f_new, fd), np.where(left, fc, f_new)
        c, d = c_new, d_new
    pick = fc >= fd
    return np.where(pick, c, d), np.where(pick, fc, fd)


def worst(job: tuple) -> dict[str, dict[str, np.ndarray]]:
    """Worst |eps| at the paired points (Pe[k], T[k]) for both variants, R resolved."""
    kind, gamma, floor, Pe, T, Rg, F, iterations = job
    Pe, T = np.atleast_1d(np.asarray(Pe, float)), np.atleast_1d(np.asarray(T, float))
    n, m, k = Pe.size, Rg.size, F.size
    size = max(1, CHUNK_POINTS // (2 * m * k))
    out = {v: {"value": np.empty(n), "R": np.empty(n), "Phi": np.empty(n), "sign": np.empty(n)} for v in ("defined", "all")}
    lnR = np.log(Rg)
    for s in range(0, n, size):
        p, t = Pe[s:s + size], T[s:s + size]
        q = p.size
        P4 = SIGNS[None, :, None, None] * p[:, None, None, None]
        e, ok = abs_eps(kind, gamma, floor, P4, t[:, None, None, None], Rg[None, None, :, None], F[None, None, None, :])
        P3 = np.broadcast_to(SIGNS[None, :, None] * p[:, None, None], (q, 2, k))
        T3 = np.broadcast_to(t[:, None, None], (q, 2, k))
        F3 = np.broadcast_to(F[None, None, :], (q, 2, k))
        for variant in ("defined", "all"):
            field = clean(np.where(ok, e, 0.0) if variant == "defined" else e)       # (q, 2, m, k)
            i = np.argmax(field, axis=2)                                              # (q, 2, k)
            node = np.take_along_axis(field, i[:, :, None, :], axis=2)[:, :, 0, :]
            lo, hi = lnR[np.maximum(i - 1, 0)], lnR[np.minimum(i + 1, m - 1)]

            def f(z, variant=variant):
                v, d = abs_eps(kind, gamma, floor, P3, T3, np.exp(z), F3)
                return clean(np.where(d, v, 0.0) if variant == "defined" else v)

            z, fz = golden_max(f, lo, hi, iterations)
            better = fz > node
            value = np.where(better, fz, node)
            R_at = np.where(better, np.exp(z), Rg[i])
            flat = value.reshape(q, -1)
            j = np.argmax(flat, axis=1)
            sg, ph = np.unravel_index(j, (2, k))
            o = out[variant]
            o["value"][s:s + q] = flat[np.arange(q), j]
            o["R"][s:s + q] = R_at.reshape(q, -1)[np.arange(q), j]
            o["Phi"][s:s + q] = F[ph]
            o["sign"][s:s + q] = SIGNS[sg]
    return out


class Worst:
    """Callable worst error (one variant) for t14_formula_map.time_limit and largest."""

    def __init__(self, kind, gamma, floor, Rg, F, iterations, variant):
        self.args, self.variant = (kind, gamma, floor), variant
        self.Rg, self.F, self.iterations = Rg, F, iterations

    def full(self, Pe, T):
        Pe, T = np.broadcast_arrays(np.atleast_1d(np.asarray(Pe, float)), np.atleast_1d(np.asarray(T, float)))
        return worst((*self.args, Pe, T, self.Rg, self.F, self.iterations))[self.variant]

    def __call__(self, Pe, T):
        return self.full(Pe, T)["value"]


def star_job(job: tuple) -> dict[str, Any]:
    """tau* for one Pe' row: time_limit with the R-resolved worst error; location at tau* and at the old tau*."""
    kind, gamma, floor, Rg, F, iterations, variant, level, pe, T_nodes, sup_row, old = job
    w = Worst(kind, gamma, floor, Rg, F, iterations, variant)
    star = time_limit(level, np.array([pe]), T_nodes, sup_row[None, :], w)[0]
    row: dict[str, Any] = {"Pe_prime": pe, "T_star_new": star, "T_star_old": old,
                           "difference_percent": 100.0 * (star / old - 1.0) if star and old else None}
    if star is not None:
        at = w.full(pe, star)
        row["at_new"] = {"worst": float(at["value"][0]), "R": float(at["R"][0]), "Phi": float(at["Phi"][0]),
                         "direction": "down" if at["sign"][0] > 0 else "up"}
    if old is not None:
        at = w.full(pe, old)
        row["worst_at_old_T_star"] = {"value": float(at["value"][0]), "R": float(at["R"][0]), "Phi": float(at["Phi"][0]),
                                      "direction": "down" if at["sign"][0] > 0 else "up", "above_level": bool(at["value"][0] >= level)}
    return row


def limit_job(job: tuple) -> float:
    kind, floor, Rg, F, iterations, variant, level, T_nodes = job
    w = Worst(kind, 0.0, floor, Rg, F, iterations, variant)
    return largest(lambda x: float(w(np.full(T_nodes.size, x), T_nodes).max()) < level, 1e-4, 1.0)


# ------------------------------------------------------------------ e), f)
def supremum_with_P(settings17: dict[str, Any], q17: dict[str, Any], tau: float, P: float) -> dict[str, float]:
    """The method of t17_storage_table.supremum with P in place of 0 (that function has P = 0 fixed)."""
    s = q17["supremum"]
    R, Phi = logspace(s["R"]), np.concatenate(([0.0], logspace(s["Phi"])))

    def err(T, r, f):
        T, r, f = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (T, r, f)))
        x = {"P": np.full(T.shape, P), "T": T, "R": r, "Phi": f, "R1": 0.0, "Phi1": 0.0, "gamma": 0.0, "sigma": 1.0}
        return C.direct_errors(settings17, x)[1]["M2"]

    field = np.abs(err(tau, R[:, None], Phi[None, :]))
    defined = np.where(np.isfinite(field), field, -1.0)
    i, j = np.unravel_index(int(np.argmax(defined)), field.shape)
    low, high = np.log(R[max(i - 1, 0)]), np.log(R[min(i + 1, R.size - 1)])
    found = minimize_scalar(lambda z: -abs(float(err(tau, np.exp(z), Phi[j]))), bounds=(low, high), method="bounded", options={"xatol": s["xatol"]})
    value, at = (-found.fun, np.exp(found.x)) if -found.fun >= field[i, j] else (field[i, j], R[i])
    return {"tau": tau, "P": P, "supremum": float(value), "tau_S": float(tau * value), "R": float(at), "Phi": float(Phi[j])}


def storage_job(job: tuple) -> dict[str, Any]:
    """max over R (resolved) and Phi nodes of |Eq. (20) - exact eps of M2a| at +P and -P, one T."""
    P, t, Rg, F, iterations = job
    lnR = np.log(Rg)

    def diff(T, r, f):
        f4 = A.storage_error(T, r, f)
        ex = [errors(sign * P, T, r, f, ("M2a",))[1]["M2a"] for sign in (1.0, -1.0)]
        return clean(np.maximum(np.abs(f4 - ex[0]), np.abs(f4 - ex[1])))

    field = diff(t, Rg[:, None], F[None, :])                     # (m, k)
    i = np.argmax(field, axis=0)
    node = field[i, np.arange(F.size)]
    z, fz = golden_max(lambda z: diff(t, np.exp(z), F), lnR[np.maximum(i - 1, 0)], lnR[np.minimum(i + 1, Rg.size - 1)], iterations)
    better = fz > node
    value, R_at = np.where(better, fz, node), np.where(better, np.exp(z), Rg[i])
    j = int(np.argmax(value))
    return {"T": float(t), "max_pp": float(100.0 * value[j]), "R": float(R_at[j]), "Phi": float(F[j]),
            "max_pp_old_nodes_only": None}


# ------------------------------------------------------------------ main
def near(values: np.ndarray, target: float, tol: float) -> int | None:
    k = int(np.argmin(np.abs(np.log(values / target))))
    return k if abs(values[k] / target - 1.0) <= tol else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 20: worst error over R resolved.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t20_audit_v09.json")
    q, floor = settings["worst_case"], float(settings["undefined_fraction"])
    workers = args.workers or int(q["workers"])
    logger = logger_for("t20_worst", args.log_dir / f"{q['output']}.log")

    def say(text: str) -> None:
        note(logger, f"{text} ({time.perf_counter() - started:.0f} s)")

    try:
        it = int(q["golden_iterations"])
        src = load_json("t14_formula_map.json")
        z = np.load(JSON_DIR / "t14_formula_map.npz")
        Pe, T_all, R_old, F = z["Pe_prime"], z["T_all"], z["R"], np.asarray(q["map"]["Phi"], float)
        if not np.array_equal(F, z["Phi"]):
            raise ValueError("Phi nodes differ from the map")
        Rg = np.unique(np.concatenate((logspace(q["R"]), R_old)))
        result: dict[str, Any] = {"description": q["definition"], "R_nodes": int(Rg.size), "golden_iterations": it}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # g) field on the Fig. 2a grid (41 x 78), both variants
            jobs = [("M2", 0.0, floor, np.full(T_all.size, p), T_all, Rg, F, it) for p in Pe]
            rows = list(pool.map(worst, jobs))
            field = {v: np.stack([r[v]["value"] for r in rows]) for v in ("defined", "all")}
            where = {v: {a: np.stack([r[v][a] for r in rows]) for a in ("R", "Phi", "sign")} for v in ("defined", "all")}
            say("field 41 x 78")
            cmp = {}
            for v in ("defined", "all"):
                old = z[f"max_abs_eps_M2_{v}"]
                new = field[v]
                d = new - old
                late = T_all >= float(q["field"]["compare_T_from"])
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(old > 0, new / old, np.nan)
                finite = np.isfinite(d)
                cmp[v] = {"smallest_new_minus_old": float(np.nanmin(np.where(finite, d, np.nan))),
                          "largest_new_minus_old": float(np.nanmax(np.where(finite, d, np.nan))),
                          "largest_new_minus_old_tau_ge_5": float(np.nanmax(np.where(finite[:, late], d[:, late], np.nan))),
                          "largest_ratio": float(np.nanmax(np.where(np.isfinite(ratio), ratio, np.nan))),
                          "largest_ratio_tau_ge_5": float(np.nanmax(np.where(np.isfinite(ratio[:, late]), ratio[:, late], np.nan))),
                          "where_largest_difference_tau_ge_5": _where(np.where(finite[:, late], d[:, late], -np.inf), Pe, T_all[late])}
            result["field"] = {"keys": q["field"]["keys"], "comparison_with_t14_formula_map_npz": cmp,
                               "note": "new >= old at every node because the R nodes of the old map are among the nodes"}

            # a) tau* on the gamma = 0 map
            uni = src["rules"]["universal"]
            star_jobs, meta = [], []
            for level in q["levels"]:
                for r in uni[f"{level:g}"]["rows"]:
                    if r["T_star"] is None:
                        continue
                    k = near(Pe, r["Pe_prime"], 1e-9)
                    for v, old in (("defined", r["T_star"]), ("all", r["T_star_all_nodes"])):
                        star_jobs.append(("M2", 0.0, floor, Rg, F, it, v, level, float(Pe[k]), T_all, field[v][k], old))
                        meta.append((f"{level:g}", v))
            stars = list(pool.map(star_job, star_jobs))
            amap: dict[str, Any] = {}
            for (lv, v), row in zip(meta, stars):
                amap.setdefault(lv, {}).setdefault(v, []).append(row)
            result["map"] = {lv: {"rows": d["defined"], "rows_all_nodes": d["all"]} for lv, d in amap.items()}
            say("a) tau* on the map")

            # b) background
            bg = q["background"]
            t14a = load_json("t14a_background.json")
            ax = t14a["axes"]
            Tb = np.asarray(ax["T"], float)
            Tb = Tb[Tb >= float(bg["T_from"])]
            Pb = np.asarray(ax["Pe_prime"], float)
            Fb = np.asarray(bg["Phi"], float)
            if not np.array_equal(Fb, np.asarray(ax["Phi"], float)):
                raise ValueError("Phi nodes differ from t14a")
            Rb = np.unique(np.concatenate((logspace(q["R"]), np.asarray(ax["R"], float))))
            old_rows = [r for r in t14a["time_limits"]["rows"] if r["T_star"] is not None]
            needed = sorted({(float(r["gamma"]), near(Pb, r["Pe_prime"], 1e-9)) for r in old_rows})
            sup_jobs = [("background", g, floor, np.full(Tb.size, Pb[k]), Tb, Rb, Fb, it) for g, k in needed]
            sups = {key: r["defined"]["value"] for key, r in zip(needed, pool.map(worst, sup_jobs))}
            say("b) background field")
            jobs_b = [("background", float(r["gamma"]), floor, Rb, Fb, it, "defined", float(r["level"]), float(Pb[near(Pb, r["Pe_prime"], 1e-9)]),
                       Tb, sups[(float(r["gamma"]), near(Pb, r["Pe_prime"], 1e-9))], r["T_star"]) for r in old_rows]
            rows_b = list(pool.map(star_job, jobs_b))
            A_c = float(bg["criterion_A"])
            table_b, ranges = [], {}
            for r, new in zip(old_rows, rows_b):
                g, lv = float(r["gamma"]), float(r["level"])
                room = lv - new["Pe_prime"] / (1.0 - g)
                crit = A_c / room if room > 0 else None
                new |= {"level": lv, "gamma": g, "T_criterion": crit, "criterion_over_exact_new": crit / new["T_star_new"] if crit and new["T_star_new"] else None,
                        "criterion_over_exact_old": r["criterion_over_exact"]}
                table_b.append(new)
            for lv in q["levels"]:
                use = [x for x in table_b if x["level"] == lv and x["criterion_over_exact_new"] is not None]
                lo = min(use, key=lambda x: x["criterion_over_exact_new"])
                hi = max(use, key=lambda x: x["criterion_over_exact_new"])
                ranges[f"{lv:g}"] = {"new": [lo["criterion_over_exact_new"], hi["criterion_over_exact_new"]],
                                     "old": bg["old_ratio_ranges"][f"{lv:g}"],
                                     "old_from_file": [min(x["criterion_over_exact_old"] for x in use), max(x["criterion_over_exact_old"] for x in use)],
                                     "smallest_at": {"gamma": lo["gamma"], "Pe_prime": lo["Pe_prime"]}, "largest_at": {"gamma": hi["gamma"], "Pe_prime": hi["Pe_prime"]},
                                     "rows": len(use)}
            result["background"] = {"T_nodes_from": bg["T_from"], "R_nodes": int(Rb.size), "rows": table_b, "criterion_over_exact_ranges": ranges}
            say("b) tau* with background")

            # d) limits
            T_end = float(q["limits"]["T_end"])
            m1_T = T_all[T_all >= float(q["limits"]["M1_T_min"])]
            lim_jobs = [("M2", floor, Rg, F, it, "defined", lv, np.array([T_end])) for lv in q["levels"]]
            lim_jobs += [("M1", floor, Rg, F, it, v, lv, m1_T) for lv in q["levels"] for v in ("defined", "all")]
            lims = list(pool.map(limit_job, lim_jobs))
            n = len(q["levels"])
            result["limits"] = {"T_end": T_end, "M1_T_nodes": int(m1_T.size),
                                "M2_Pe_max_at_T_end": {f"{lv:g}": {"new": lims[i], "old": uni[f"{lv:g}"]["Pe_max_at_T_end"]} for i, lv in enumerate(q["levels"])},
                                "M1": {f"{lv:g}": {"defined": lims[n + 2 * i], "all": lims[n + 2 * i + 1], "old": src["rules"]["M1"]["limits"][f"{lv:g}"]}
                                       for i, lv in enumerate(q["levels"])},
                                "ln_1_plus_level": {f"{lv:g}": math.log1p(lv) for lv in q["levels"]}}
            say("d) limits")

            # f) storage part
            sp = q["storage_part"]
            T_sp = z["T"][z["T"] >= 1.0]
            sp_rows = list(pool.map(storage_job, [(float(sp["P"]), float(t), Rg, F, it) for t in T_sp]))
        old_sp = src["storage_part"]
        by_T_old = {round(r["T"], 12): r["max_pp"] for r in old_sp["max_difference_by_T"]}
        for r in sp_rows:
            r["max_pp_old_nodes_only"] = by_T_old.get(round(r["T"], 12))
        result["storage_part"] = {"P": sp["P"], "rows": sp_rows, "maxima": {}}
        for key, article in sp["article_pp"].items():
            use = [r for r in sp_rows if r["T"] >= float(key)]
            best = max(use, key=lambda r: r["max_pp"])
            result["storage_part"]["maxima"][key] = {"new": best, "old_pp": max(r["max_pp_old_nodes_only"] for r in use), "article_pp": article}
        result["storage_part"]["old_max_difference"] = old_sp["max_difference"]
        say("f) storage part")

        # e) tau S(tau)
        s17 = load("t17_audit_checks.json")
        q17 = s17["storage_table"]
        ss = q["storage_supremum"]
        e_rows = [storage_supremum_P0(s17, q17, float(t)) | {"P": 0.0} for t in ss["tau_P0"]]
        for r in e_rows:
            r["tau_S"] = r["tau"] * r["supremum"]
        e_rows += [supremum_with_P(s17, q17, float(ss["tau_leakage"]), float(p)) for p in ss["P_leakage"]]
        result["storage_supremum"] = {"rows": e_rows, "expected": ss["expected"], "article": ss["article"], "old_source_0.2930": ss["old_source_0.2930"],
                                      "old_value_0.2930": load_json("t14b_two_reservoir.json")["H1"]["S_exact"][10]}
        say("e) tau S")

        # c) expected values
        ex, tol = q["expected"], float(q["expected"]["tolerance_relative"])
        checks = []
        for lv, pts in ex["map"].items():
            for p, value in pts.items():
                row = next((r for r in result["map"][lv]["rows"] if abs(r["Pe_prime"] / float(p) - 1.0) <= float(ex["Pe_match_relative"])), None)
                checks.append(_check(f"map {lv}, Pe' {p}", row, value, tol, ex["article"][lv][p]))
        for g, value in ex["background_0.05_Pe_0.0158"].items():
            row = next((r for r in table_b if r["level"] == 0.05 and r["gamma"] == float(g) and abs(r["Pe_prime"] / 0.0158 - 1.0) <= float(ex["Pe_match_relative"])), None)
            checks.append(_check(f"background 0.05, gamma {g}, Pe' 0.0158", row, value, tol, ex["article"]["background"][g]))
        dense = {"0.05_Pe_0.01": ("0.05", 0.01), "0.01_Pe_0.001": ("0.01", 0.001)}
        for key, (lv, p) in dense.items():
            row = next(r for r in result["map"][lv]["rows"] if abs(r["Pe_prime"] / p - 1.0) <= 1e-9)
            checks.append({"item": f"rules/table {key}", "new": row["T_star_new"], "dense_rules_table": ex["dense_rules_table"][key],
                           "relative_difference": row["T_star_new"] / ex["dense_rules_table"][key] - 1.0})
        result["expected_check"] = checks
        np.savez_compressed(args.out_dir / f"{q['output']}.npz", Pe_prime=Pe, T_all=T_all, R_nodes=Rg, Phi=F,
                            max_abs_eps_M2_all=field["all"], max_abs_eps_M2_defined=field["defined"],
                            **{f"{a}_at_max_{v}": where[v][a] for v in ("all", "defined") for a in ("R", "Phi", "sign")},
                            old_max_abs_eps_M2_all=z["max_abs_eps_M2_all"], old_max_abs_eps_M2_defined=z["max_abs_eps_M2_defined"])
        save(args.out_dir / f"{q['output']}.json", result, settings, started)
        for c in checks:
            note(logger, str(c))
        say("written")
    finally:
        close_logger(logger)


def load_json(name: str) -> dict[str, Any]:
    import json
    return json.loads((JSON_DIR / name).read_text(encoding="utf-8"))


def _where(field: np.ndarray, Pe: np.ndarray, T: np.ndarray) -> dict[str, float]:
    i, j = np.unravel_index(int(np.argmax(field)), field.shape)
    return {"value": float(field[i, j]), "Pe_prime": float(Pe[i]), "T": float(T[j])}


def _check(item: str, row: dict[str, Any] | None, expected: float, tol: float, article: float) -> dict[str, Any]:
    if row is None:
        return {"item": item, "found": False}
    new = row["T_star_new"]
    return {"item": item, "Pe_prime": row["Pe_prime"], "new": new, "old": row["T_star_old"], "expected": expected, "article": article,
            "relative_difference_to_expected": new / expected - 1.0 if new else None,
            "within_tolerance": bool(new and abs(new / expected - 1.0) <= tol)}


if __name__ == "__main__":
    main()
