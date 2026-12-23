"""Series 14: exact column solution, closed formulas and the rules.

Dimensionless column problem of T6 (aquisalt.column_exact, aquisalt.asymptotics). Parts:
  control     inversion against mpmath de Hoog (30 digits) at random, forced and field points
  long_time   exact solution at T = 200 / min(1, R + Phi) against F1
  t6          finite-volume map (t6_error_map.json) against the exact solution
  first_order, storage, S_of_T, bound_test: F2, F3-F4, S(T), F5
  rules       old rule (Pe' < 0.02, T > 6), universal limits T*(Pe'), M1 limits, rule table
  field       field points and the base scenario (water-only run); elastic time t_c

Errors are formed from logarithms, eps = exp(ln c2_model - ln c2_M0) - 1, so that they stay
defined where c2 of M0 underflows.

Output: results/json/t14_formula_map.json, t14_formula_map.npz,
results/csv/t14_bound_failures.csv.gz. Settings: configs/t14_formula_map.json.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import asymptotics as A
from aquisalt.column_exact import SADDLE_LIMIT, log_c2_exact

from ._common import JSON_DIR, LOG_DIR, ROOT, cached_call, close_logger, load, logger_for, note, save
from .t18_2d_check import column_numbers, model_config, water_only

LN10 = np.log(10.0)


# ------------------------------------------------------------------ basic fields
def log_c2(model: str, P, T, R, Phi) -> np.ndarray:
    if model in ("M0", "M1"):
        return log_c2_exact(model, P, T, R, Phi)
    return np.log(A.c2_no_storage(model, P, T, R, Phi))


def errors(P, T, R, Phi, models=("M1", "M2", "M2a")) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(ln c2 of M0, signed eps of every model); eps = inf where it exceeds the double range."""
    base = log_c2("M0", P, T, R, Phi)
    with np.errstate(over="ignore"):
        return base, {m: np.expm1(log_c2(m, P, T, R, Phi) - base) for m in models}


def logspace(d: dict[str, Any]) -> np.ndarray:
    values = np.geomspace(float(d["min"]), float(d["max"]), int(d["points"]))
    return np.concatenate(([0.0], values)) if d.get("with_zero") else values


def where_max(field: np.ndarray, axes: dict[str, np.ndarray]) -> dict[str, float] | None:
    """Largest entry (nan skipped) and its location; axes in index order."""
    if np.isnan(field).all():
        return None
    k = np.unravel_index(int(np.nanargmax(field)), field.shape)
    return {"value": float(field[k])} | {name: float(a[i]) for (name, a), i in zip(axes.items(), k)}


# ------------------------------------------------------------------ section 3: control of the inversion
def _mp_point(job: tuple) -> dict[str, Any]:
    import mpmath as mp

    model, P, T, R, Phi, digits, second = job

    def value(method: str, dps: int) -> float:
        with mp.workdps(dps):
            p, t, r, f = mp.mpf(P), mp.mpf(T), mp.mpf(R), mp.mpf(Phi)
            pa = p if model == "M0" else mp.mpf(0)
            out = max(p, mp.mpf(0))

            def F(s):
                beta = mp.sqrt(pa * pa / 4 + s)
                e = mp.exp(-2 * beta)
                return 2 * beta * mp.exp(pa / 2 - beta) / ((1 - e) * s * (
                    (s + f) / r + out - pa / 2 + beta * (1 + e) / (1 - e)))

            return float(mp.re(mp.invertlaplace(F, t, method=method)))

    return {"dehoog": value("dehoog", digits), "dehoog_second": value("dehoog", second),
            "talbot_second": value("talbot", second)}


def _mp_saddle_line(job: tuple) -> float | None:
    """ln c2 by mpmath quadrature along the vertical line through the saddle point of exp(sT - beta).

    Reference for c2 far below the absolute accuracy of de Hoog; None unless |Pa| T < 1 (saddle at s > 0)."""
    import mpmath as mp

    model, P, T, R, Phi, digits, _ = job
    with mp.workdps(digits):
        p, t, r, f = mp.mpf(P), mp.mpf(T), mp.mpf(R), mp.mpf(Phi)
        pa, out = (p if model == "M0" else mp.mpf(0)), max(p, mp.mpf(0))
        b0 = 1 / (2 * t)
        s0 = b0 * b0 - pa * pa / 4
        if s0 <= 0:
            return None

        def G(y):
            s = mp.mpc(s0, y)
            beta = mp.sqrt(pa * pa / 4 + s)
            e = mp.exp(-2 * beta)
            return mp.re(2 * beta * mp.exp(mp.mpc(0, y) * t + b0 - beta) / ((1 - e) * s * (
                (s + f) / r + out - pa / 2 + beta * (1 + e) / (1 - e))))

        width = 1 / mp.sqrt(2 * t ** 3)
        drop = mp.mpf(digits) * mp.log(10)
        end = 2 * (b0 + drop) * mp.sqrt(2 * b0 * drop + drop * drop)       # exp(b0 - Re beta) = 10^-digits
        panels = int(mp.ceil(end / width))
        total = mp.quad(G, [k * width for k in range(panels + 1)]) / mp.pi
        return float(mp.log(total) + s0 * t + pa / 2 - b0)


def control(settings: dict[str, Any], field: list[dict[str, Any]], workers: int) -> dict[str, Any]:
    c, g = settings["inversion_control"], settings["grid"]
    rng = np.random.default_rng(int(c["seed"]))
    points = []
    for k in range(int(c["random_points"])):
        u = rng.random(6)
        pe = g["Pe_prime"]["min"] * (g["Pe_prime"]["max"] / g["Pe_prime"]["min"]) ** u[0]
        t = g["T"]["min"] * (g["T"]["max"] / g["T"]["min"]) ** u[1]
        r = g["R"][0] * (g["R"][-1] / g["R"][0]) ** u[2]
        f = 0.0 if u[4] < 0.2 else g["Phi"][1] * (g["Phi"][-1] / g["Phi"][1]) ** u[3]
        points.append(("random", "M0" if k % 2 == 0 else "M1", float(pe if u[5] < 0.5 else -pe), float(t), float(r), float(f)))
    for q in c["forced_points"]:
        points.append(("forced", "M0", q["P"], q["T"], q["R"], q["Phi"]))
    for q in field:
        for sign in (1.0, -1.0):
            points.append(("field", "M0", sign * q["Pe_prime"], q["t_over_td"], 0.45, 1.0))
    jobs = [p[1:] + (int(c["digits"]), int(c["second_digits"])) for p in points]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reference = list(pool.map(_mp_point, jobs, chunksize=8))
        tiny = [k for k, p in enumerate(points) if log_c2_exact(*p[1:]).item() < np.log(1e-12)]
        line = dict(zip(tiny, pool.map(_mp_saddle_line, [jobs[k] for k in tiny], chunksize=2)))
    limit, floor = float(c["relative_limit"]), float(settings["undefined_fraction"])
    rows = []
    for k, (p, ref) in enumerate(zip(points, reference)):
        ln = log_c2_exact(*p[1:]).item()
        ours = float(np.exp(ln))
        rel = {name: abs(ours / x - 1.0) if x != 0.0 else None for name, x in ref.items()}
        rows.append({"kind": p[0], "model": p[1], "P": p[2], "T": p[3], "R": p[4], "Phi": p[5], "c2": ours,
                     "log10_c2": ln / LN10, "reference": ref, "relative_difference": rel["dehoog"],
                     "relative_difference_dehoog_second": rel["dehoog_second"],
                     "relative_difference_talbot_second": rel["talbot_second"],
                     "absolute_difference": abs(ours - ref["dehoog"]),
                     "relative_difference_saddle_line": abs(float(np.expm1(ln - line[k]))) if line.get(k) is not None else None})
    groups = {}
    for name, lo, hi in (("c2_ge_0.01", floor, np.inf), ("c2_1e-12_to_0.01", 1e-12, floor), ("c2_lt_1e-12", -1.0, 1e-12)):
        sel = [r for r in rows if lo <= r["c2"] < hi]
        val = [r["relative_difference"] for r in sel if r["relative_difference"] is not None]
        best = [min(x for x in (r["relative_difference"], r["relative_difference_dehoog_second"],
                                r["relative_difference_talbot_second"]) if x is not None)
                for r in sel if r["relative_difference"] is not None]
        groups[name] = {"points": len(sel), "max_relative_difference": max(val, default=None),
                        "above_limit": sum(v > limit for v in val),
                        "max_relative_difference_best_reference": max(best, default=None),
                        "above_limit_best_reference": sum(v > limit for v in best),
                        "max_absolute_difference": max((r["absolute_difference"] for r in sel), default=None)}
    small = [r for r in rows if r["c2"] < 1e-12]
    lined = [r["relative_difference_saddle_line"] for r in small if r["relative_difference_saddle_line"] is not None]
    unresolved = [r for r in small if (r["relative_difference"] is None or r["relative_difference"] > limit)
                  and (r["relative_difference_saddle_line"] is None or r["relative_difference_saddle_line"] > limit)]
    saddle = {"note": "c2 < 1e-12: mpmath quadrature along the vertical line through the saddle point, compared through ln c2",
              "points": len(small), "points_compared": len(lined), "max_relative_difference": max(lined, default=None),
              "above_limit": sum(v > limit for v in lined), "points_confirmed_by_neither_reference": len(unresolved)}
    return {"limit": limit, "points": len(rows), "groups": groups, "saddle_line_reference": saddle,
            "above_limit": [r for r in rows if r["relative_difference"] is None or r["relative_difference"] > limit],
            "field_points": [r for r in rows if r["kind"] == "field"], "forced_points": [r for r in rows if r["kind"] == "forced"]}


def long_time(settings: dict[str, Any], P: np.ndarray, R: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    q = settings["long_time"]
    p, r, f = P[:, None, None], R[None, :, None], F[None, None, :]
    T = float(q["factor"]) / np.minimum(1.0, r + f)
    ax = {"P": P, "R": R, "Phi": F}
    d0 = np.abs(np.exp(log_c2("M0", p, T, r, f)) / A.steady_c2_full(p, r, f) - 1.0)
    d1 = np.abs(np.exp(log_c2("M1", p, T, r, f)) / A.steady_c2_diffusive(p, r, f) - 1.0)
    _, e = errors(p, T, r, f, ("M2",))
    steady = A.steady_error(p, r, f)
    T10 = float(q["T_compare"])
    _, e10 = errors(p, T10, r, f, ("M1", "M2"))
    small = np.abs(P) <= float(settings["bound_test"]["Pe_max"])
    gap2, gap1 = (100.0 * np.abs(e10[m] - steady)[small].max(axis=0) for m in ("M2", "M1"))
    table = [{"R": float(R[i]), "Phi": float(F[j]), "max_gap_M2_pp": float(gap2[i, j]), "max_gap_M1_pp": float(gap1[i, j])}
             for i in range(R.size) for j in range(F.size)]
    return {"M0_relative_difference_to_F1": where_max(d0, ax), "M1_relative_difference_to_F1": where_max(d1, ax),
            "eps_M2_difference_to_F1_over_1_plus_eps": where_max(np.abs(e["M2"] - steady) / (1.0 + np.abs(steady)), ax),
            "T_compare": T10, "T_compare_note": "gap |eps(T_compare) - F1| in percentage points, maximum over Pe' <= 0.1 and both directions",
            "T_compare_table": table, "pairs": len(table),
            "pairs_M2_gap_above_0.1pp": int((gap2 > 0.1).sum()), "pairs_M2_gap_above_1pp": int((gap2 > 1.0).sum())}


# ------------------------------------------------------------------ 4.1 finite-volume map of T6
def compare_t6(settings: dict[str, Any]) -> dict[str, Any]:
    t6 = json.loads((JSON_DIR / "t6_error_map.json").read_text(encoding="utf-8"))
    sg, R, F = (np.asarray(t6[k], dtype=float) for k in ("qL_signs", "R_values", "Phi_values"))
    T, Pe = np.asarray(t6["t_over_td"]), np.asarray(t6["peclet"])
    S_, R_, F_, T_, P_ = np.meshgrid(sg, R, F, T, Pe, indexing="ij")
    ln0, eps = errors(S_ * P_, T_, R_, F_)
    c20 = np.exp(ln0)
    aq = load("t6_error_map.json")["aquitard"]
    water = aq["nprime"] * aq["bprime_m"] / R_
    m0 = np.asarray(t6["M0_lower_mass_g_per_m2"], dtype=float)
    defined = c20 >= float(settings["undefined_fraction"])
    rule, z = settings["rules"]["old_rule"], settings["T6_comparison"]
    regions = {"rule_region": (P_ < rule["Pe_max"]) & (T_ > rule["T_min"]),
               "T_ge_1": T_ >= z["T_late"],
               "T_lt_0.1_and_Pe_gt_1": (T_ < z["T_early"]) & (P_ > z["Pe_high"]),
               "all": np.ones_like(defined)}
    ax = {"sign": sg, "R": R, "Phi": F, "T": T, "Pe_prime": Pe}
    out: dict[str, Any] = {"note": "defined nodes only (c2 of M0 >= 0.01 c1)", "regions": {}, "nodes": int(defined.size), "defined": int(defined.sum())}
    fv = {m: np.array(t6["errors"][m], dtype=float) for m in ("M1", "M2", "M2a")}
    for name, mask in regions.items():
        use = mask & defined
        row: dict[str, Any] = {"nodes": int(mask.sum()), "defined": int(use.sum())}
        for m in fv:
            d = np.where(use, np.abs(fv[m] - eps[m]), np.nan)
            row[m] = where_max(d, ax)
            if row[m] is not None:
                row[m]["eps_exact_there"] = float(eps[m].ravel()[int(np.nanargmax(d))])
        row["M0_mass_relative_difference"] = where_max(np.where(use, np.abs(m0 / (water * c20) - 1.0), np.nan), ax)
        out["regions"][name] = row
    out["closed_form_against_finite_volume"] = {}
    for m in ("M2", "M2a"):
        with np.errstate(over="ignore", invalid="ignore"):
            rel = np.abs(m0 * (1.0 + fv[m]) / (water * A.c2_no_storage(m, S_ * P_, T_, R_, F_)) - 1.0)
        rel = np.where(defined, rel, np.nan)
        out["closed_form_against_finite_volume"][m] = {"defined": where_max(rel, ax),
                                                       "defined_T_ge_1": where_max(np.where(T_ >= z["T_late"], rel, np.nan), ax)}
    # one indicator: c2(0) = 0, so the error of the delivered mass is eps itself
    for m in fv:
        start = 0.0
        dm0, dmk = m0 - start, m0 * (1.0 + fv[m]) - start
        assert np.allclose((dmk[defined] - dm0[defined]) / dm0[defined], fv[m][defined], rtol=1e-12, atol=1e-13)
    out["eps_Delta_equals_eps"] = True
    out["T6_refinement_check"] = t6["refinement_check"]
    return out


# ------------------------------------------------------------------ 4.3 range of F2
def first_order_range(settings: dict[str, Any], R: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    tol = float(settings["F2_accuracy"])
    r, f = R[:, None], F[None, :]
    fine = np.geomspace(1e-4, 100.0, 1201)
    deviation = lambda p: np.abs(A.advective_error(p, r, f) / A.steady_error(p, r, f) - 1.0)  # noqa: E731
    rows, out = [], {"accuracy": tol}
    for sign, name in ((1.0, "down"), (-1.0, "up")):
        bad = deviation(sign * fine[:, None, None]) > tol
        first = np.argmax(bad, axis=0)
        never = ~bad.any(axis=0)
        lo, hi = fine[np.maximum(first - 1, 0)], fine[first]
        for _ in range(60):
            mid = np.sqrt(lo * hi)
            b = deviation(sign * mid) > tol
            lo, hi = np.where(b, lo, mid), np.where(b, mid, hi)
        lo = np.where(never, np.nan, lo)
        rows += [{"direction": name, "R": float(R[i]), "Phi": float(F[j]), "Pe_limit": float(lo[i, j])}
                 for i in range(R.size) for j in range(F.size)]
        out[f"Pe_limit_range_{name}"] = [float(np.nanmin(lo)), float(np.nanmax(lo))]
        out[f"pairs_never_above_{name}"] = int(never.sum())
    return out | {"rows": rows}


# ------------------------------------------------------------------ 4.4 storage part
def storage_part(settings: dict[str, Any], T: np.ndarray, R: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    q = settings["storage_part"]
    t = T[T >= float(q["T_min"])]
    t_, r_, f_ = t[:, None, None], R[None, :, None], F[None, None, :]
    exact = [errors(sign * float(q["P"]), t_, r_, f_, ("M2a",))[1]["M2a"] for sign in (1.0, -1.0)]
    f4 = A.storage_error(t_, r_, f_)
    f3 = np.broadcast_to(A.storage_error_early(t_), f4.shape)
    diff = np.maximum(np.abs(f4 - exact[0]), np.abs(f4 - exact[1]))
    low = f3 <= np.minimum(exact[0], exact[1])
    ax = {"T": t, "R": R, "Phi": F}
    table = [{"R": float(R[i]), "Phi": float(F[j]), "max_abs_F4_minus_exact_pp": float(100.0 * diff[:, i, j].max()),
              "at_T": float(t[int(np.argmax(diff[:, i, j]))]), "F3_below_exact_share_of_T": float(low[:, i, j].mean())}
             for i in range(R.size) for j in range(F.size)]
    share = np.array([x["F3_below_exact_share_of_T"] for x in table])
    return {"P": q["P"], "T_nodes": t, "pairs": len(table), "table": table, "max_difference": where_max(diff, ax),
            "max_difference_by_T": [{"T": float(v), "max_pp": float(100.0 * diff[k].max())} for k, v in enumerate(t)],
            "max_difference_R_le_2": where_max(diff[:, R <= 2.0], {"T": t, "R": R[R <= 2.0], "Phi": F}),
            "max_exact_above_F4": where_max(np.maximum(exact[0], exact[1]) - f4, ax),
            "F3_below_exact_share": float(low.mean()), "F3_always_below_pairs": int((share == 1.0).sum()),
            "F3_never_below_pairs": int((share == 0.0).sum())}


# ------------------------------------------------------------------ 4.5 supremum
def supremum(settings: dict[str, Any], R: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    q = settings["S_of_T"]
    T = np.asarray(q["T"], dtype=float)
    S, at_r, at_f = A.storage_supremum(T, logspace(q["R"]), logspace(q["Phi"]))
    coarse, _, _ = A.storage_supremum(T, R, F)
    rows = []
    for k, t in enumerate(T):
        _, e = errors(float(settings["storage_part"]["P"]), t, R[:, None], F[None, :], ("M2a",))
        w = where_max(e["M2a"], {"R": R, "Phi": F})
        rows.append({"T": float(t), "S": float(S[k]), "T_S": float(t * S[k]), "R_at_S": float(at_r[k]), "Phi_at_S": float(at_f[k]),
                     "S_coarse_grid": float(coarse[k]), "exact_sup_coarse_grid": w["value"], "exact_R": w["R"], "exact_Phi": w["Phi"],
                     "exact_minus_F4_coarse_pp": float(100.0 * (w["value"] - coarse[k]))})
    return {"rows": rows, "T_S_range": [float((T * S).min()), float((T * S).max())]}


# ------------------------------------------------------------------ 4.6 bound
def bound_test(settings: dict[str, Any], grid: dict[str, np.ndarray], eps2: np.ndarray, ln0: np.ndarray,
               S: np.ndarray, csv_path: Path) -> dict[str, Any]:
    q = settings["bound_test"]
    sg, Pe, T, R, F = (grid[k] for k in ("sign", "Pe_prime", "T", "R", "Phi"))
    ip, it = Pe <= float(q["Pe_max"]) * (1.0 + 1e-12), T >= float(q["T_min"])
    e = np.abs(eps2[:, ip][:, :, it])
    defined = (ln0 >= np.log(float(settings["undefined_fraction"])))[:, ip][:, :, it]
    p, t, r, f = Pe[ip][:, None, None, None], T[it][None, :, None, None], R[None, None, :, None], F[None, None, None, :]
    bounds = {"E": A.combined_bound(p, t, r, f)[None], "E_u": A.universal_bound(p, S[it][None, :, None, None])[None]}
    ax = {"sign": sg, "Pe_prime": Pe[ip], "T": T[it], "R": R, "Phi": F}
    out: dict[str, Any] = {"nodes": int(e.size), "defined": int(defined.sum())}
    rows = []
    for name, b in bounds.items():
        excess = e - b
        entry: dict[str, Any] = {}
        for label, pick in (("both", slice(None)), ("down", slice(0, 1)), ("up", slice(1, 2))):
            x, d = excess[pick], defined[pick]
            entry[label] = {"share_all": float(np.mean(x <= 0)), "share_defined": float(np.mean(x[d] <= 0)),
                            "failures_all": int((x > 0).sum()), "failures_defined": int((x[d] > 0).sum()),
                            "max_excess_pp_all": float(100.0 * max(x.max(), 0.0)),
                            "max_excess_pp_defined": float(100.0 * max(x[d].max(), 0.0))}
        for label, mask in (("worst_all", np.ones_like(defined)), ("worst_defined", defined)):
            w = where_max(np.where(mask, excess, np.nan), ax)
            k = int(np.nanargmax(np.where(mask, excess, np.nan)))
            w["abs_eps"], w["bound"] = float(e.ravel()[k]), float(np.broadcast_to(b, e.shape).ravel()[k])
            entry[label] = w
        entry["failures_above_0.1pp"] = int((excess > 1e-3).sum())
        entry["max_excess_by_T"] = [{"T": float(v), "down_pp": float(100.0 * max(excess[0, :, k].max(), 0.0)),
                                     "up_pp": float(100.0 * max(excess[1, :, k].max(), 0.0))} for k, v in enumerate(T[it])]
        entry["max_ratio_defined"] = where_max(np.where(defined, e / b, np.nan), ax)
        bad = np.argwhere(excess > 0)
        full = np.broadcast_to(b, e.shape)
        for k in map(tuple, bad):
            rows.append([name] + [repr(float(a[i])) for a, i in zip(ax.values(), k)]
                        + [repr(float(e[k])), repr(float(full[k])), repr(float(100.0 * excess[k])), int(defined[k])])
        if len(bad):
            entry["failure_extent"] = {a: [float(v[bad[:, i]].min()), float(v[bad[:, i]].max())] for i, (a, v) in enumerate(ax.items())}
            entry["failures_by_R"] = {f"{v:g}": int((bad[:, 3] == i).sum()) for i, v in enumerate(R)}
            entry["failures_by_Phi"] = {f"{v:g}": int((bad[:, 4] == i).sum()) for i, v in enumerate(F)}
        out[name] = entry
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(csv_path, "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["bound", *ax, "abs_eps_M2", "bound_value", "excess_percentage_points", "defined"])
        w.writerows(rows)
    out["failures_file"] = "results/csv/" + csv_path.name
    return out


# ------------------------------------------------------------------ 4.7 rules
def region_max(Pe: np.ndarray, T: np.ndarray, R: np.ndarray, F: np.ndarray, floor: float) -> dict[str, Any]:
    """max |eps_M2| over a product grid and both directions, for defined nodes and for all nodes."""
    sg = np.array([1.0, -1.0])
    ax = {"sign": sg, "Pe_prime": Pe, "T": T, "R": R, "Phi": F}
    S_, P_, T_, R_, F_ = np.meshgrid(*ax.values(), indexing="ij")
    ln0, e = errors(S_ * P_, T_, R_, F_, ("M2",))
    e = np.abs(e["M2"])
    d = np.where(ln0 >= np.log(floor), e, np.nan)
    rest = {a: v for a, v in ax.items() if a != "sign"}
    return {"nodes": int(e.size), "defined": int(np.isfinite(d).sum()), "defined_max": where_max(d, ax), "all_max": where_max(e, ax),
            "defined_max_down": where_max(d[0], rest), "defined_max_up": where_max(d[1], rest)}


def sup_error(model: str, P: np.ndarray, T: np.ndarray, R: np.ndarray, F: np.ndarray, floor: float, defined_only: bool) -> np.ndarray:
    """max over R, Phi and both directions of |eps| at the paired points (P[k], T[k])."""
    worst = np.zeros(P.size)
    for sign in (1.0, -1.0):
        ln0, e = errors(sign * P[:, None, None], T[:, None, None], R[None, :, None], F[None, None, :], (model,))
        e = np.abs(e[model])
        if defined_only:
            e = np.where(ln0 >= np.log(floor), e, 0.0)
        worst = np.maximum(worst, e.reshape(P.size, -1).max(axis=1))
    return worst


def time_limit(level: float, Pe: np.ndarray, T: np.ndarray, sup_nodes: np.ndarray, evaluate) -> list[float | None]:
    """Smallest T* with sup|eps| < level at every later node; refined by bisection with the exact solution."""
    bad = sup_nodes >= level                                   # (Pe, T)
    last = np.where(bad.any(axis=1), T.size - 1 - np.argmax(bad[:, ::-1], axis=1), -1)
    k = np.flatnonzero((last >= 0) & (last < T.size - 1))
    result: list[float | None] = [None] * Pe.size
    if k.size:
        lo, hi = T[last[k]].copy(), T[last[k] + 1].copy()
        for _ in range(40):
            mid = np.sqrt(lo * hi)
            b = evaluate(Pe[k], mid) >= level
            lo, hi = np.where(b, mid, lo), np.where(b, hi, mid)
        for i, v in zip(k, hi):
            result[i] = float(v)
    return result


def bound_time_limit(level: float, Pe: float, Rd: np.ndarray, Fd: np.ndarray, T_max: float) -> float | None:
    """T with Pe' + S(T) = level (F5, universal)."""
    S = lambda t: float(A.storage_supremum(t, Rd, Fd)[0][0])     # noqa: E731
    if Pe + S(T_max) >= level:
        return None
    lo, hi = 0.2, T_max
    for _ in range(40):
        mid = float(np.sqrt(lo * hi))
        lo, hi = (mid, hi) if Pe + S(mid) >= level else (lo, mid)
    return hi


def largest(ok, lo: float, hi: float) -> float:
    """Largest argument with ok(x) true between lo (true) and hi (false); geometric bisection."""
    for _ in range(40):
        mid = float(np.sqrt(lo * hi))
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def rules(settings: dict[str, Any], grid: dict[str, np.ndarray], T_all: np.ndarray, sup2: dict[str, np.ndarray],
          eps1: np.ndarray, ln0: np.ndarray) -> dict[str, Any]:
    q, floor = settings["rules"], float(settings["undefined_fraction"])
    Pe, T, R, F = (grid[k] for k in ("Pe_prime", "T", "R", "Phi"))
    old, dense = q["old_rule"], q["dense_search"]
    box_r, box_f = q["T6_box"]["R"], q["T6_box"]["Phi"]
    Td, Pd = np.asarray(dense["T"], dtype=float), np.asarray(dense["Pe_prime"], dtype=float)
    n_r, n_f = int(dense["R_points"]), int(dense["Phi_points"])
    R_all = np.unique(np.concatenate((np.geomspace(R[0], R[-1], n_r), R)))
    F_all = np.unique(np.concatenate(([0.0], np.geomspace(F[1], F[-1], n_f), F)))
    in_r, in_f = (R >= box_r[0]) & (R <= box_r[1]), (F >= box_f[0]) & (F <= box_f[1])
    ip, it = Pe < old["Pe_max"], T > old["T_min"]
    record = dict(old)
    record["dense_note"] = "dense search on the closed region Pe' <= 0.02, T >= 6 (supremum of the open region)"
    record["T6_box_dense"] = region_max(Pd, Td, np.geomspace(*box_r, n_r), np.geomspace(*box_f, n_f), floor)
    record["all_dense"] = region_max(Pd, Td, R_all, F_all, floor)
    record["T6_box_map_nodes"] = region_max(Pe[ip], T[it], R[in_r], F[in_f], floor)
    record["all_map_nodes"] = region_max(Pe[ip], T[it], R, F, floor)
    for key in ("T6_box_dense", "all_dense", "T6_box_map_nodes", "all_map_nodes"):
        record[key]["holds"] = record[key]["defined_max"]["value"] < old["error_limit"]
    out: dict[str, Any] = {"old_rule": record, "universal": {}}
    qs = settings["S_of_T"]
    Rd, Fd = logspace(qs["R"]), logspace(qs["Phi"])
    tail = np.array([T_all[-1]])
    for level in q["error_levels"]:
        stars = {name: time_limit(level, Pe, T_all, sup2[name], lambda p, t, fl=flag: sup_error("M2", p, t, R, F, floor, fl))
                 for name, flag in (("defined", True), ("all", False))}
        bound = [bound_time_limit(level, float(p), Rd, Fd, float(T_all[-1])) for p in Pe]
        rows = [{"Pe_prime": float(p), "T_star": a, "T_star_all_nodes": b, "T_bound": c,
                 "bound_over_exact": c / a if a and c else None} for p, a, b, c in zip(Pe, stars["defined"], stars["all"], bound)]
        both = [x["bound_over_exact"] for x in rows if x["bound_over_exact"] is not None]
        out["universal"][f"{level:g}"] = {
            "rows": rows, "T_end": float(T_all[-1]), "bound_over_exact_range": [min(both), max(both)] if both else None,
            "Pe_max_at_T_end": largest(lambda x, lv=level: sup_error("M2", np.array([x]), tail, R, F, floor, True)[0] < lv, 1e-4, 1.0)}
    m = q["M1"]
    ip, it = Pe <= m["Pe_max"] * (1.0 + 1e-12), T >= m["T_min"]
    ax = {"sign": grid["sign"], "Pe_prime": Pe[ip], "T": T[it], "R": R, "Phi": F}
    ratio = np.abs(eps1)[:, ip][:, :, it] / Pe[ip][None, :, None, None, None]
    d = ln0[:, ip][:, :, it] >= np.log(floor)
    out["M1"] = {"sup_ratio_defined": where_max(np.where(d, ratio, np.nan), ax), "sup_ratio_all": where_max(ratio, ax), "limits": {}}
    t_m1 = T_all[T_all >= m["T_min"]]
    for level in q["error_levels"]:
        out["M1"]["limits"][f"{level:g}"] = {
            name: largest(lambda x, lv=level, fl=flag: sup_error("M1", np.full(t_m1.size, x), t_m1, R, F, floor, fl).max() < lv, 1e-4, 1.0)
            for name, flag in (("defined", True), ("all", False))}
    # rule table: T threshold rounded up to an integer, then the maximum error of that region (dense R, Phi)
    table = [{"model": "M2", "range": name, "Pe_max": old["Pe_max"], "T_min": old["T_min"], "level": old["error_limit"],
              "max_error": record[key]["defined_max"]["value"]} for name, key in (("T6 box", "T6_box_dense"), ("all", "all_dense"))]
    late = T_all[T_all >= 1.0]
    for level in q["error_levels"]:
        for p in q["table_Pe_prime"][f"{level:g}"]:
            evaluate = lambda a, t: sup_error("M2", a, t, R_all, F_all, floor, True)  # noqa: E731
            nodes = evaluate(np.full(late.size, p), late)[None, :]
            star = time_limit(level, np.array([p]), late, nodes, evaluate)[0]
            row = {"model": "M2", "range": "all", "Pe_max": p, "T_star": star, "T_min": None, "level": level, "max_error": None}
            if star is not None:
                row["T_min"] = float(np.ceil(star))
                later = np.concatenate(([row["T_min"]], T_all[T_all > row["T_min"]]))
                row["max_error"] = max(float(evaluate(np.full(later.size, x), later).max()) for x in (*Pd[Pd < p], p))
            table.append(row)
    for level in q["error_levels"]:
        p = out["M1"]["limits"][f"{level:g}"]["defined"]
        table.append({"model": "M1", "range": "all (14 x 10 nodes)", "Pe_max": p, "T_min": m["T_min"], "level": level,
                      "max_error": float(sup_error("M1", np.full(t_m1.size, p), t_m1, R, F, floor, True).max())})
    out["table"] = table
    return out


# ------------------------------------------------------------------ 4.8 field points, 4.9 elastic time
def error_range(Pe: float, T: float, R: np.ndarray, F: np.ndarray, floor: float) -> dict[str, Any]:
    """Range of |eps| over all pairs R, Phi (logarithms where eps leaves the double range)."""
    out: dict[str, Any] = {}
    for sign, name in ((1.0, "down"), (-1.0, "up")):
        r, f = R[:, None], F[None, :]
        ln0 = log_c2("M0", sign * Pe, T, r, f)
        row: dict[str, Any] = {"pairs": int(ln0.size), "pairs_defined": int((ln0 >= np.log(floor)).sum()),
                               "log10_c2_M0_range": [float(ln0.min() / LN10), float(ln0.max() / LN10)]}
        for m in ("M1", "M2"):
            gap = log_c2(m, sign * Pe, T, r, f) - ln0
            with np.errstate(over="ignore"):
                e = np.abs(np.expm1(gap))
            log = np.where(gap > 30.0, gap / LN10, np.log10(e))
            row[m] = {"abs_eps_min": float(e.min()), "abs_eps_max": float(e.max()),
                      "log10_abs_eps_min": float(log.min()), "log10_abs_eps_max": float(log.max())}
        out[name] = row
    return out


def field_and_base(settings: dict[str, Any], R: np.ndarray, F: np.ndarray, cache_dir: str | None) -> dict[str, Any]:
    floor = float(settings["undefined_fraction"])
    source = json.loads((JSON_DIR / "t18_rule.json").read_text(encoding="utf-8"))["field_points"]
    points = [{k: p[k] for k in ("source", "key", "V_pore_m_per_year", "De_m2_per_s", "t_year", "Pe_prime", "t_over_td")}
              | {"errors": error_range(p["Pe_prime"], p["t_over_td"], R, F, floor)} for p in source["points"]]
    b = settings["base_scenario"]
    config = model_config(load(b["salt_config"]))
    run = cached_call(cache_dir, "t14_base_water", water_only, config)
    last = [o for o in run["outputs"] if o["time_day"] == b["time_day"]][0]
    q = last["qL_m_per_day"]
    num = column_numbers(config, q)
    t = b["time_day"] / num["td"]
    pct = [float(x) for x in b["percentiles"]]
    f = config["transport"]["fields"]
    bp, kp, dz = float(config["fields"]["bprime_m"]), float(config["fields"]["Kprime_m_per_day"]), float(f["Dprime_star_m2_per_day"])
    r_base = float(f["nprime"]) * bp / (float(f["n2"]) * float(f["b2_m"]))
    base = {"source": "water-only run of base_wide10 with the T5 settings (no JSON key holds Pe' and t/t_d of every column)",
            "columns": int(q.size), "columns_down_share": float(np.mean(q > 0)), "percentiles": pct,
            "Pe_prime": [float(x) for x in np.percentile(num["Pe"], pct)], "t_over_td": [float(x) for x in np.percentile(t, pct)],
            "percentile_note": "over columns, not area-weighted; a percentile is not a limit",
            "Pe_prime_min_max": [float(num["Pe"].min()), float(num["Pe"].max())], "R": r_base,
            "max_water_relative_residual": run["max_water_relative_residual"]}
    mid = pct.index(50.0)
    base["errors_at_median"] = error_range(base["Pe_prime"][mid], base["t_over_td"][mid], R, F, floor)
    base["errors_at_median_base_R"] = error_range(base["Pe_prime"][mid], base["t_over_td"][mid], np.array([r_base]), F, floor)
    td = bp * bp / dz
    elastic = {"definition": settings["elastic_time"]["definition"], "bprime_m": bp, "Kprime_m_per_day": kp, "t_d_day": td,
               "rows": [{"specific_storage_1_per_m": s, "t_c_day": bp * bp * s / kp, "t_c_over_t_d": bp * bp * s / kp / td,
                         "t_c_over_20_years": bp * bp * s / kp / float(b["time_day"])}
                        for s in settings["elastic_time"]["specific_storage_1_per_m"]]}
    return {"field_points": points, "base_scenario": base, "elastic_time": elastic}


def figure_curves(settings: dict[str, Any], Pe: np.ndarray, T_all: np.ndarray) -> dict[str, Any]:
    q, qs = settings["figure"], settings["S_of_T"]
    T = logspace(q["storage_T"])
    steady = [{"R": r, "Phi": f, "down": A.steady_error(Pe, r, f), "up": A.steady_error(-Pe, r, f)} for r, f in q["steady_pairs"]]
    store = []
    for r, f in q["storage_pairs"]:
        _, e = errors(float(settings["storage_part"]["P"]), T, r, f, ("M2a",))
        store.append({"R": r, "Phi": f, "exact": e["M2a"], "F4": A.storage_error(T, r, f)})
    late = T_all[T_all > 1.0]
    S_late = A.storage_supremum(late, logspace(qs["R"]), logspace(qs["Phi"]))[0]
    return {"E_u_T": late, "E_u_S": S_late, "E_u_note": "curve Pe' + S(T) = e drawn as Pe' = e - S(T) at the computed T nodes",
            "Pe_prime": Pe, "steady": steady, "T": T, "storage": store, "F3": A.storage_error_early(T),
            "S": A.storage_supremum(T, logspace(qs["R"]), logspace(qs["Phi"]))[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14: formulas F1-F6 against the exact column solution.")
    parser.add_argument("--config", default="t14_formula_map.json")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR, help="directory of the JSON and NPZ files")
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14_formula_map.log")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-dir", default=None, help="keeps the water-only run of the base scenario")
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    logger = logger_for("t14_map", args.log)

    def say(text: str) -> None:
        note(logger, f"{text} ({time.perf_counter() - started:.0f} s)")

    try:
        g, floor = settings["grid"], float(settings["undefined_fraction"])
        Pe, T = logspace(g["Pe_prime"]), logspace(g["T"])
        T_all = np.concatenate((T, np.geomspace(T[-1], float(g["T_extension"]["max"]), int(g["T_extension"]["points"]) + 1)[1:]))
        R, F, sg = (np.asarray(g[k], dtype=float) for k in ("R", "Phi", "signs"))
        grid = {"sign": sg, "Pe_prime": Pe, "T": T, "R": R, "Phi": F}
        S_, P_, T_, R_, F_ = np.meshgrid(sg, Pe, T_all, R, F, indexing="ij")
        ln0_all, eps_all = errors(S_ * P_, T_, R_, F_, ("M1", "M2"))
        if not np.isfinite(ln0_all).all():
            raise FloatingPointError("ln c2 of M0 is not finite at some node")
        n = T.size
        ln0, eps = ln0_all[:, :, :n], {m: v[:, :, :n] for m, v in eps_all.items()}
        a2, defined = np.abs(eps_all["M2"]), ln0_all >= np.log(floor)
        sup2 = {"all": a2.max(axis=(0, 3, 4)), "defined": np.where(defined, a2, 0.0).max(axis=(0, 3, 4))}
        ok = defined[:, :, :n]
        say(f"map: {ln0_all.size} nodes, defined {defined.mean():.3f}")
        start = 0.0                                                             # c2(0) = 0
        dm0, dmk = np.exp(ln0[ok]) - start, np.exp(ln0[ok]) * (1.0 + eps["M2"][ok]) - start
        assert np.allclose((dmk - dm0) / dm0, eps["M2"][ok], rtol=1e-12, atol=1e-13)
        result: dict[str, Any] = {
            "description": settings["description"], "definitions": settings["definitions"], "axes": grid | {"T_all": T_all},
            "map": {"nodes": int(ln0.size), "nodes_with_extension": int(ln0_all.size), "defined_share": float(ok.mean()),
                    "eps_Delta_equals_eps": True, "index_order": "[sign][Pe'][T][R][Phi]", "saddle_contour_limit": SADDLE_LIMIT}}
        field = field_and_base(settings, R, F, args.cache_dir)
        say("field points, base scenario")
        result["inversion_control"] = control(settings, field["field_points"], args.workers)
        say(f"inversion control {result['inversion_control']['groups']}")
        result["long_time"] = long_time(settings, np.concatenate((-Pe[::-1], Pe)), R, F)
        result["t6_comparison"] = compare_t6(settings)
        result["first_order"] = first_order_range(settings, R, F)
        result["storage_part"] = storage_part(settings, T, R, F)
        result["S_of_T"] = supremum(settings, R, F)
        say("formulas")
        qs = settings["S_of_T"]
        S, _, _ = A.storage_supremum(T, logspace(qs["R"]), logspace(qs["Phi"]))
        result["bound_test"] = bound_test(settings, grid, eps["M2"], ln0, S, args.csv_dir / "t14_bound_failures.csv.gz")
        say("bound test")
        result["rules"] = rules(settings, grid, T_all, sup2, eps["M1"], ln0)
        say("rules")
        result |= field
        result["figure_curves"] = figure_curves(settings, Pe, T_all)
        result["npz_note"] = "ln c2 of M0 and M1 (exact); M2 and M2a follow from F6 (aquisalt.asymptotics.c2_no_storage)"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_dir / "t14_formula_map.npz", sign=sg, Pe_prime=Pe, T=T, T_all=T_all, R=R, Phi=F,
                            ln_c2_M0=ln0, ln_c2_M1=log_c2("M1", S_ * P_, T_, R_, F_)[:, :, :n],
                            max_abs_eps_M2_defined=sup2["defined"], max_abs_eps_M2_all=sup2["all"],
                            defined_share=defined.mean(axis=(0, 3, 4)))
        save(args.out_dir / "t14_formula_map.json", result, settings, started)
        say("written")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
