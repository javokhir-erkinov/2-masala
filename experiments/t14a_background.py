"""Series 14a: the column problem with a background concentration c_b.

gamma = c_b / c1, Delta = c1 - c_b; dm2 = n2 b2 (c2 - c_b); eps = (dm2_model - dm2_M0) / dm2_M0.
  finite_volumes  relations (a) M0 shift, (b) M2, (c) M1 transform against aquisalt.reduced.column_problem
  relation_b      closed M2 solution of the c2 equation against (b) on the whole grid
  criterion       max |eps| where Pe'/(1 - gamma) + A/T < e, T >= T_min; list of violations
  boundary        the same on the limit of the criterion (dense R, Phi)
  first_order     range of the first-order advective error (d)
  time_limits     T*(Pe', gamma) beside T = A/(e - Pe'/(1 - gamma))

Output: results/json/t14a_background.json, t14a_background.npz,
results/csv/t14a_background_violations.csv. Settings: configs/t14a_background.json.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import asymptotics as A
from aquisalt import column_background as B
from aquisalt.column_exact import c2_exact
from aquisalt.reduced import column_problem

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace, time_limit, where_max

NPRIME, BPRIME, DSTAR = 0.45, 1.0, 1.0      # scale only: the column problem depends on P, T, R, Phi


def background_errors(base: np.ndarray, diffusive: np.ndarray, response: np.ndarray, P, T, R, Phi, gamma: float) -> dict[str, np.ndarray]:
    """eps of M1 and M2 from the gamma-independent parts (u2 of M0, M1 at gamma = 0, outflow response)."""
    factor = gamma / (1.0 - gamma)
    return {"M1": (diffusive - P * factor * response) / base - 1.0,
            "M2": B.u2_quasi_steady(P, T, R, Phi, gamma) / base - 1.0}


def finite_volumes(settings: dict[str, Any]) -> dict[str, Any]:
    q = settings["finite_volume_check"]
    rng = np.random.default_rng(int(q["seed"]))
    n = int(q["points"])
    nodes = np.geomspace(float(q["T_first"]), float(q["T_range"][1]), int(q["T_nodes"]))
    late = np.flatnonzero(nodes >= float(q["T_range"][0]) * (1.0 - 1e-12))
    pick = late[rng.integers(0, late.size, n)]

    def log_uniform(limits):
        return limits[0] * (limits[1] / limits[0]) ** rng.random(n)

    P = log_uniform(q["Pe_prime"]) * np.where(rng.random(n) < 0.5, 1.0, -1.0)
    R, Phi = log_uniform(q["R"]), log_uniform(q["Phi"])
    gamma = q["gamma"][0] + (q["gamma"][1] - q["gamma"][0]) * rng.random(n)
    T = nodes[pick]
    water = NPRIME * BPRIME / R
    td = BPRIME**2 / DSTAR
    exact = {"M0": c2_exact("M0", P, T, R, Phi), "M1": B.u2_diffusive_storage(P, T, R, Phi, gamma),
             "M2": B.u2_quasi_steady(P, T, R, Phi, gamma)}
    defined = exact["M0"] >= float(settings["undefined_fraction"])
    out: dict[str, Any] = {"points": n, "defined": int(defined.sum()), "T_nodes_used": nodes[late],
                           "definition": "difference = |c2 of the finite volumes - (c_b + Delta u2)| / Delta"}
    ax = {"P": P, "T": T, "R": R, "Phi": Phi, "gamma": gamma}
    for name, sub, M in (("base", q["substeps"], q["sublayers"]), ("refined", q["refined_substeps"], q["refined_sublayers"])):
        row: dict[str, Any] = {"substeps": sub, "sublayers": M}
        for model in ("M0", "M1", "M2"):
            run = column_problem(model, P * NPRIME * DSTAR / BPRIME, NPRIME, BPRIME, DSTAR, water, Phi * water / td,
                                 nodes * td, int(sub), int(M), initial=gamma, lateral=gamma)
            c2 = run["lower_mass_g_per_m2"][pick, np.arange(n)] / water
            u = (c2 - gamma) / (1.0 - gamma)
            d = np.abs(u - exact[model])
            k = int(np.argmax(d))
            rel = np.abs(u / exact[model] - 1.0)
            row[model] = {"max_difference_over_Delta": float(d[k]), "at": {a: float(v[k]) for a, v in ax.items()},
                          "max_relative_difference_of_dm2_defined": float(rel[defined].max())}
        out[name] = row
    return out


def criterion_tables(settings: dict[str, Any], axes: dict[str, np.ndarray], defined: np.ndarray, eps: dict[float, dict[str, np.ndarray]]):
    q = settings["criterion"]
    const, t_min = float(q["A"]), float(q["T_min"])
    Pe, T = axes["Pe_prime"], axes["T"]
    early = settings["early_band_T"]
    rows, bad = [], []
    for g, fields in eps.items():
        for level in settings["error_levels"]:
            value = Pe[:, None] / (1.0 - g) + const / T[None, :]
            for band, when in (("T_ge_5", T >= t_min * (1 - 1e-12)), ("T_3_to_5", (T >= early[0] * (1 - 1e-12)) & (T < early[1] * (1 - 1e-12)))):
                mask = ((value < level) & when[None, :])[None, :, :, None, None]
                for model in ("M2", "M1"):
                    e = np.abs(fields[model])
                    inside = np.where(mask, e, np.nan)
                    d = np.where(defined, inside, np.nan)
                    rows.append({"gamma": g, "level": level, "band": band, "model": model, "nodes": int(np.isfinite(inside).sum()),
                                 "defined": int(np.isfinite(d).sum()), "max_defined": where_max(d, axes), "max_all_nodes": where_max(inside, axes),
                                 "violations_defined": int((d >= level).sum()), "violations_all_nodes": int((inside >= level).sum())})
                    for k in map(tuple, np.argwhere(inside >= level)):
                        bad.append({"band": band, "model": model, "gamma": g, "level": level, "Pe_prime": float(Pe[k[1]]), "T": float(T[k[2]]),
                                    "R": float(axes["R"][k[3]]), "Phi": float(axes["Phi"][k[4]]), "sign": int(axes["sign"][k[0]]),
                                    "eps": float(fields[model][k]), "excess_pp": float(100.0 * (e[k] - level)), "defined": bool(defined[k])})
    return rows, bad


def boundary(settings: dict[str, Any]) -> list[dict[str, Any]]:
    q, c = settings["boundary_check"], settings["criterion"]
    T, R, Phi = logspace(q["T"]), logspace(q["R"]), logspace(q["Phi"])
    sg = np.asarray(settings["grid"]["signs"], dtype=float)
    floor = float(settings["undefined_fraction"])
    rows = []
    for level in settings["error_levels"]:
        for g in settings["grid"]["gamma"]:
            pe_all = (1.0 - g) * (level - float(c["A"]) / T)
            t, pe = T[pe_all > 0.0], pe_all[pe_all > 0.0]
            s_, t_, r_, f_ = np.meshgrid(sg, t, R, Phi, indexing="ij")
            p_ = s_ * pe[None, :, None, None]
            base = c2_exact("M0", p_, t_, r_, f_)
            e = background_errors(base, c2_exact("M1", p_, t_, r_, f_), B.outflow_response(p_, t_, r_, f_), p_, t_, r_, f_, g)
            ax = {"sign": sg, "T": t, "R": R, "Phi": Phi}
            for model in ("M2", "M1"):
                d = np.where(base >= floor, np.abs(e[model]), np.nan)
                w = where_max(d, ax)
                w["Pe_prime"] = float(np.interp(w["T"], t, pe))
                by_t = np.nanmax(d, axis=(0, 2, 3))
                above = t[by_t >= level]
                rows.append({"gamma": g, "level": level, "model": model, "nodes": int(d.size), "defined": int(np.isfinite(d).sum()),
                             "max_defined": w, "excess_pp": float(100.0 * (w["value"] - level)),
                             "max_down": float(np.nanmax(d[0])), "max_up": float(np.nanmax(d[1])),
                             "nodes_above_level": int((d >= level).sum()),
                             "T_range_above_level": [float(above.min()), float(above.max())] if above.size else None,
                             "max_all_nodes": where_max(np.abs(e[model]), ax)})
    return rows


def steady_error_background(P, R, Phi, gamma: float):
    """Steady eps of M2 (and M1) with background, exact."""
    P = np.asarray(P, dtype=float)
    return (1.0 - P * gamma / (1.0 - gamma)) * (1.0 + A.steady_error(P, R, Phi)) - 1.0


def first_order(settings: dict[str, Any], R: np.ndarray, Phi: np.ndarray) -> list[dict[str, Any]]:
    tol = float(settings["first_order_accuracy"])
    r, f = R[:, None], Phi[None, :]
    fine = np.geomspace(1e-4, 10.0, 1001)
    rows = []
    for g in settings["grid"]["gamma"]:
        for sign, name in ((1.0, "down"), (-1.0, "up")):
            def off(p):
                return np.abs(B.advective_error(sign * p, r, f, g) / steady_error_background(sign * p, r, f, g) - 1.0) > tol  # noqa: B023
            bad = off(fine[:, None, None])
            first = np.argmax(bad, axis=0)
            never = ~bad.any(axis=0)
            lo, hi = fine[np.maximum(first - 1, 0)], fine[first]
            for _ in range(60):
                mid = np.sqrt(lo * hi)
                b = off(mid)
                lo, hi = np.where(b, lo, mid), np.where(b, mid, hi)
            lo = np.where(never, np.nan, lo)
            i, j = np.unravel_index(int(np.nanargmin(lo)), lo.shape)
            rows.append({"gamma": g, "direction": name, "accuracy": tol, "Pe_limit_min": float(lo[i, j]), "at_R": float(R[i]), "at_Phi": float(Phi[j]),
                         "Pe_limit_max": float(np.nanmax(lo)), "pairs_never_above": int(never.sum()),
                         "max_abs_first_order_over_Pe": float(np.abs(B.advective_error(sign, r, f, g)).max()), "bound_over_Pe": 1.0 / (1.0 - g)})
    return rows


def time_limits(settings: dict[str, Any], axes: dict[str, np.ndarray], defined: np.ndarray, eps) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    floor, c = float(settings["undefined_fraction"]), settings["criterion"]
    Pe, T, R, Phi = (axes[k] for k in ("Pe_prime", "T", "R", "Phi"))
    rows, summary = [], {}
    for level in settings["error_levels"]:
        for g, fields in eps.items():
            def evaluate(p, t):
                worst = np.zeros(p.size)
                for sign in (1.0, -1.0):
                    a = (sign * p[:, None, None], t[:, None, None], R[None, :, None], Phi[None, None, :])
                    base = c2_exact("M0", *a)
                    e = np.abs(B.u2_quasi_steady(*a, g) / base - 1.0)  # noqa: B023
                    worst = np.maximum(worst, np.where(base >= floor, e, 0.0).reshape(p.size, -1).max(axis=1))
                return worst

            sup = np.where(defined, np.abs(fields["M2"]), 0.0).max(axis=(0, 3, 4))
            star = time_limit(level, Pe, T, sup, evaluate)
            ratios = []
            for p, t in zip(Pe, star):
                room = level - p / (1.0 - g)
                crit = float(c["A"]) / room if room > 0.0 else None
                used = None if crit is None else max(crit, float(c["T_min"]))
                ratio = crit / t if crit is not None and t is not None else None
                rows.append({"level": level, "gamma": g, "Pe_prime": float(p), "T_star": t, "T_criterion": crit, "T_criterion_with_T_min": used,
                             "criterion_over_exact": ratio, "with_T_min_over_exact": used / t if ratio is not None else None})
                if ratio is not None:
                    ratios.append((ratio, used / t, crit, t, float(p)))
            a = np.array(ratios)
            low = a[int(np.argmin(a[:, 1]))]
            summary[f"{level:g}_gamma_{g:g}"] = {"compared": len(ratios), "ratio_range": [float(a[:, 0].min()), float(a[:, 0].max())],
                                                  "ratio_with_T_min_range": [float(a[:, 1].min()), float(a[:, 1].max())],
                                                  "smallest_ratio_at_Pe_prime": float(low[4]), "T_star_there": float(low[3]),
                                                  "largest_Pe_with_T_star": float(max(p for p, t in zip(Pe, star) if t is not None))}
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14a: column problem with background concentration.")
    parser.add_argument("--config", default="t14a_background.json")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14a_background.log")
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    logger = logger_for("t14a_background", args.log)

    def say(text: str) -> None:
        note(logger, f"{text} ({time.perf_counter() - started:.0f} s)")

    try:
        g = settings["grid"]
        T = np.unique(np.concatenate((logspace(g["T"]), np.asarray(g["T_extra"], dtype=float))))
        T = T[np.concatenate(([True], np.diff(T) > 1e-9 * T[1:]))]
        axes = {"sign": np.asarray(g["signs"], dtype=float), "Pe_prime": logspace(g["Pe_prime"]), "T": T,
                "R": np.asarray(g["R"], dtype=float), "Phi": np.asarray(g["Phi"], dtype=float)}
        missing = [t for t in g["T_extra"] if t not in T]
        if missing:
            raise ValueError(f"T nodes {missing} are not on the grid")
        S_, P_, T_, R_, F_ = np.meshgrid(*axes.values(), indexing="ij")
        P_ = S_ * P_
        result: dict[str, Any] = {"description": settings["description"], "definitions": settings["definitions"], "axes": axes,
                                  "finite_volumes": finite_volumes(settings)}
        say("finite volumes")
        base, diffusive, response = c2_exact("M0", P_, T_, R_, F_), c2_exact("M1", P_, T_, R_, F_), B.outflow_response(P_, T_, R_, F_)
        defined = base >= float(settings["undefined_fraction"])
        eps = {float(v): background_errors(base, diffusive, response, P_, T_, R_, F_, float(v)) for v in g["gamma"]}
        say(f"grid: {base.size} nodes, defined {defined.mean():.3f}")
        relation = []
        clean = A.c2_no_storage("M2", P_, T_, R_, F_)
        for v in eps:
            by_formula = (1.0 - P_ * v / (1.0 - v)) * clean / base - 1.0
            gap = np.abs(eps[v]["M2"] - by_formula)
            relation.append({"gamma": v, "max_abs_difference_of_eps_defined": float(gap[defined].max()),
                             "max_relative_difference_of_dm2_all": float(np.abs(
                                 (B.u2_quasi_steady(P_, T_, R_, F_, v) - (1.0 - P_ * v / (1.0 - v)) * clean) / clean).max())})
        result["grid"] = {"nodes_per_gamma": int(base.size), "defined_share": float(defined.mean())}
        result["relation_b"] = relation
        rows, bad = criterion_tables(settings, axes, defined, eps)
        result["criterion"] = {"definition": settings["criterion"], "table": rows, "violations": bad[:200], "violations_total": len(bad),
                               "violations_file": "results/csv/t14a_background_violations.csv"}
        say(f"criterion: {len(bad)} violations on the grid")
        result["boundary"] = boundary(settings)
        say("limit of the criterion")
        result["first_order"] = first_order(settings, axes["R"], axes["Phi"])
        limits, summary = time_limits(settings, axes, defined, eps)
        result["time_limits"] = {"definition": "smallest T after which |eps_M2| < e for every later T, all R, Phi of the grid and both directions (defined nodes)",
                                 "summary": summary, "rows": limits}
        say("time limits")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        steady_P = axes["Pe_prime"]
        steady = {f"steady_{n}_g{v:g}": np.abs(steady_error_background(s * steady_P[:, None, None], axes["R"][None, :, None], axes["Phi"][None, None, :], v)).max(axis=(1, 2))
                  for v in eps for s, n in ((1.0, "down"), (-1.0, "up"))}
        np.savez_compressed(args.out_dir / "t14a_background.npz", **axes, u2_M0=base, u2_M1_gamma0=diffusive, outflow_response=response, **steady,
                            **{f"sup_eps_M2_g{v:g}": np.where(defined, np.abs(e["M2"]), 0.0).max(axis=(0, 3, 4)) for v, e in eps.items()})
        with (args.csv_dir / "t14a_background_violations.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=["band", "model", "gamma", "level", "Pe_prime", "T", "R", "Phi", "sign", "eps", "excess_pp", "defined"])
            w.writeheader()
            w.writerows(bad)
        save(args.out_dir / "t14a_background.json", result, settings, started)
        say("written")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
