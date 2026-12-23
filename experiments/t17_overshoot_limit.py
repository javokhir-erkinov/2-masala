"""Series 17: the limit R -> 0 of the two-reservoir column and the overshoot.

Case R1 = 0, Phi = 0, upward leakage (P = -Pe'), x = R tau and y = Phi1 tau fixed while R -> 0. The
aquitard is quasi-steady and the source is u1 = u_s + (1 - u_s) e^(-y):

    M1, M2:  du2/dtau = R (u1 - u2) + R Pe' g,                 g = gamma/(1 - gamma)
    M0:      du2/dtau = R [B(Pe') u1 - B(-Pe') u2],            B(z) = z/(e^z - 1)

Points, ranges and methods: configs/t17_audit_checks.json (committed before the runs). The exact values
come from t14c_criteria.direct_errors, the estimate of Eq. (29) from t14d_criterion.df_estimates.

Output: results/json/t17_overshoot_limit.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize

from aquisalt import column_two_reservoir as W
from aquisalt.column_exact import SADDLE_LIMIT
from aquisalt.reference import laplace

from . import t14c_criteria as C
from . import t14d_criterion as D
from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace
from .t14d_bracket import linear


def decaying_part(rate_time, y, series_below: float = 1e-6) -> np.ndarray:
    """a (e^-y - e^-a)/(a - y) for a = rate_time; the limit a -> y is a e^-y."""
    a, y = np.broadcast_arrays(np.asarray(rate_time, dtype=float), np.asarray(y, dtype=float))
    d = np.abs(a - y)
    near = d < series_below
    safe = np.where(near, 1.0, d)
    mean = np.where(near, 1.0 - d / 2.0 + d * d / 6.0, -np.expm1(-safe) / safe)
    return a * np.exp(-np.minimum(a, y)) * mean


def limit_concentrations(Pe, u_s, x, y, g=0.0, series_below: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """(u2 of M2, u2 of M0) for R -> 0; g = 0 gives the two formulas of the task text."""
    beta = W._bernoulli(-np.asarray(Pe, dtype=float))
    bx = beta * np.asarray(x, dtype=float)
    diffusive = -np.asarray(u_s + Pe * g) * np.expm1(-np.asarray(x, dtype=float)) + (1.0 - u_s) * decaying_part(x, y, series_below)
    full = np.exp(-np.asarray(Pe, dtype=float)) * (-np.asarray(u_s) * np.expm1(-bx) + (1.0 - u_s) * decaying_part(bx, y, series_below))
    return diffusive, full


def limit_error(Pe, u_s, x, y, g=0.0, series_below: float = 1e-6) -> np.ndarray:
    diffusive, full = limit_concentrations(Pe, u_s, x, y, g, series_below)
    return diffusive / full - 1.0


def maximum(q: dict[str, Any], Pe: float, u_s: float, g: float = 0.0) -> dict[str, Any]:
    """Largest limit error over x and y: log grid, then Nelder-Mead in the logarithms."""
    m, small = q["maximum"], float(q["division_branch"]["series_below"])
    x, y = logspace(m["x"]), logspace(m["y"])
    field = limit_error(Pe, u_s, x[:, None], y[None, :], g, small)
    i, j = np.unravel_index(int(np.argmax(field)), field.shape)
    low, high = np.log([x[0], y[0]]), np.log([x[-1], y[-1]])

    def negative(z):
        if np.any(z < low) or np.any(z > high):
            return np.inf
        return -float(limit_error(Pe, u_s, np.exp(z[0]), np.exp(z[1]), g, small))

    found = minimize(negative, np.log([x[i], y[j]]), method="Nelder-Mead", options={"xatol": m["xatol"], "fatol": m["fatol"], "maxiter": m["maxiter"], "maxfev": m["maxiter"]})
    best = found.x if -found.fun >= field[i, j] else np.log([x[i], y[j]])
    return {"max_error": max(float(-found.fun), float(field[i, j])), "x": float(np.exp(best[0])), "y": float(np.exp(best[1])), "grid_error": float(field[i, j]),
            "on_grid_edge": bool(i in (0, x.size - 1) or j in (0, y.size - 1))}


def estimate(confirm, source, share: float, Pe, tau, Phi1, gamma, u_s) -> np.ndarray:
    """Eq. (29), left side, for upward leakage and R1 = 0."""
    return D.df_estimates(confirm, source, -np.asarray(Pe, dtype=float), tau, 0.0, Phi1, gamma, gamma + u_s * (1.0 - gamma))[share]


def velocity_from_estimate(confirm, source, share, target, tau, Phi1, gamma, u_s) -> float:
    return float(brentq(lambda Pe: float(estimate(confirm, source, share, Pe, tau, Phi1, gamma, u_s)) - target, 1e-6, 0.2, xtol=1e-15))


def exact_errors(confirm, x: dict[str, float]) -> dict[str, float]:
    base, eps = C.direct_errors(confirm, {k: np.array([x[k]]) for k in C.COORDINATES})
    return {"u2_M0": float(base[0]), **{m: float(v[0]) for m, v in eps.items()}}


def by_inversion(x: dict[str, float], models, methods) -> dict[str, dict[str, float] | None]:
    """Errors again with M0 and M1 inverted by one method only (as in t14d_excess); None outside the range of the saddle contour."""
    values, out = [x[k] for k in C.COORDINATES], {}
    for method in methods:
        if method == "saddle" and (abs(x["P"]) * x["T"] - 1.0) / np.sqrt(x["T"]) > SADDLE_LIMIT:
            out[method] = None
            continue
        if method == "dehoog":
            _, (P, T, *rest) = W._prepare(*values)
            u2 = {m: float(laplace.dehoog(lambda s: W.transforms(m, s[:, None], P, *rest)[1], float(T[0]))[0]) for m in ("M0", *models)}  # noqa: B023
            out[method] = {m: u2[m] / u2["M0"] - 1.0 for m in models}
            continue
        base = float(W.lower_concentration("M0", *values, method=method))
        out[method] = {m: float(W.lower_concentration(m, *values, method=method if m == "M1" else "inversion")) / base - 1.0 for m in models}
    return out


def column_point(Pe, tau, R, Phi1, gamma, u_s) -> dict[str, float]:
    return {"P": -Pe, "T": tau, "R": R, "Phi": 0.0, "R1": 0.0, "Phi1": Phi1, "gamma": gamma, "sigma": gamma + u_s * (1.0 - gamma)}


def exact_points(q, confirm, source, share, models, table) -> list[dict[str, Any]]:
    e, added, rows = q["exact"], q["added_after_first_run"], []
    for p in [*e["points"], *added["points"]]:
        tau = float(p["tau"])
        x, y = e["R"] * e["tau_of_x_y"], e["Phi1"] * e["tau_of_x_y"]
        if p["fixed"].endswith("maximum"):
            x, y = next((r["x"], r["y"]) for r in table if r["level"] == p["level"] and r["u_s"] == e["u_s"])
        R, Phi1 = (e["R"], e["Phi1"]) if p["fixed"] == "R, Phi1" else (x / tau, y / tau)
        Pe = p["Pe_prime"]
        if isinstance(Pe, str):
            Pe = velocity_from_estimate(confirm, source, share, e["level_fraction"] * p["level"], tau, Phi1, e["gamma"], e["u_s"])
        at = column_point(Pe, tau, R, Phi1, e["gamma"], e["u_s"])
        rows.append({"level": p["level"], "fixed": p["fixed"], "Pe_prime_source": "given" if not isinstance(p["Pe_prime"], str) else p["Pe_prime"], "at": at, "x": R * tau, "y": Phi1 * tau,
                     "estimate": float(estimate(confirm, source, share, Pe, tau, Phi1, e["gamma"], e["u_s"])), "error": exact_errors(confirm, at),
                     "limit_error": float(limit_error(Pe, e["u_s"], R * tau, Phi1 * tau)), "error_by_inversion": by_inversion(at, models, [*q["inversions"], *added["inversions"]])})
        row = rows[-1]
        row["violated"] = {m: bool(row["estimate"] < p["level"] <= row["error"][m]) for m in models}
        row["largest_inversion_difference"] = max(abs(row["error_by_inversion"][a][m] - row["error"][m]) for a, v in row["error_by_inversion"].items() if v for m in models)
    return rows


def convergence(q, confirm, models) -> list[dict[str, Any]]:
    """Limit formula against the exact solution for falling R at fixed x and y."""
    e, rows = q["exact"], []
    x, y = e["R"] * e["tau_of_x_y"], e["Phi1"] * e["tau_of_x_y"]
    for level in q["convergence"]["levels"]:
        Pe = float(np.log1p(level))
        diffusive, full = (float(v) for v in limit_concentrations(Pe, e["u_s"], x, y))
        for R in q["convergence"]["R"]:
            at = column_point(Pe, x / R, R, y * R / x, e["gamma"], e["u_s"])
            error = exact_errors(confirm, at)
            u2 = {"M0": error["u2_M0"]} | {m: error["u2_M0"] * (1.0 + error[m]) for m in models}
            limit = {"M0": full} | {m: diffusive for m in models}
            rows.append({"level": level, "R": R, "tau": x / R, "Phi1": y * R / x, "Pe_prime": Pe, "x": x, "y": y, "u2_exact": u2, "u2_limit": limit,
                         "relative_difference_u2": {m: limit[m] / u2[m] - 1.0 for m in u2}, "error_exact": {m: error[m] for m in models}, "error_limit": diffusive / full - 1.0,
                         "difference_of_error": {m: diffusive / full - 1.0 - error[m] for m in models}})
    return rows


def search_limits(q, confirm, source, share, models) -> list[dict[str, Any]]:
    """Largest limit error for Pe' and tau inside the ranges of the search of series 14d."""
    s, rows = q["search_limits"], []
    tau, u_s = float(s["tau_max"]), float(s["u_s"])
    for level in q["levels"]:
        target, table = float(s["level_fraction"]) * level, []
        largest = min(float(s["Pe_prime_max"]), velocity_from_estimate(confirm, source, share, target, tau, 0.0, 0.0, u_s))
        for Pe in np.unique(np.append(linear(s["Pe_prime"])[linear(s["Pe_prime"]) < largest], largest)):
            gap = lambda g: float(estimate(confirm, source, share, Pe, tau, 0.0, g, u_s)) - target  # noqa: B023, E731
            low, high = s["gamma"]
            gamma = float(low) if gap(low) >= 0.0 else float(high) if gap(high) <= 0.0 else float(brentq(gap, low, high, xtol=1e-15))
            table.append({"Pe_prime": float(Pe), "gamma": gamma, "estimate": gap(gamma) + target, **maximum(q, float(Pe), u_s, gamma / (1.0 - gamma))})
        best = max(table, key=lambda r: r["max_error"])
        at = column_point(best["Pe_prime"], tau, best["x"] / tau, best["y"] / tau, best["gamma"], u_s)
        rows.append({"level": level, "largest": best, "exact_there": {"at": at} | exact_errors(confirm, at), "by_Pe_prime": table})
    return rows


def found_points(excess: dict[str, Any], share: float) -> list[dict[str, Any]]:
    """Points of t14d_excess.json, all f, models and levels; no new computation except x, y and the limit error."""
    rows = []
    for key in ("search", "search_both_models"):
        for r in excess[key]:
            a = r["at"]
            g, Pe = a["gamma"] / (1.0 - a["gamma"]), -a["P"]
            limit = float(limit_error(Pe, a["u_s"], a["R"] * a["T"], a["Phi1"] * a["T"], g)) if a["P"] < 0.0 and a["R1"] == 0.0 and a["Phi"] == 0.0 else None
            rows.append({"source": key, "f": r["f"], "model": r["model"], "level": r["level"], "error": r["largest_error_found"], "R": a["R"], "Pe_prime": Pe, "T": a["T"], "Phi": a["Phi"], "R1": a["R1"],
                         "Phi1": a["Phi1"], "gamma": a["gamma"], "u_s": a["u_s"], "x": a["R"] * a["T"], "y": a["Phi1"] * a["T"], "limit_error": limit})
    return rows


def compared(value: float, quoted: float, digits: int) -> dict[str, Any]:
    """A value in percent and the quoted one; equal if they agree after rounding to the digits of the quoted value."""
    return {"computed_percent": 100.0 * value, "audit_percent": quoted, "digits": digits, "equal": round(100.0 * value, digits) == round(quoted, digits)}


def audit_table(q, limit_rows, exact_rows) -> list[dict[str, Any]]:
    a, rows = q["audit"], []
    for level, values in a["maximum"].items():
        for u, quoted in values.items():
            r = next(r for r in limit_rows if r["level"] == float(level) and r["u_s"] == float(u))
            rows.append({"item": f"limit maximum, level {level}, u_s {u}"} | compared(r["max_error"], quoted, 3))
    rows.append({"item": "estimate of Eq. (29), Pe' 0.04873, tau 5000"} | compared(exact_rows[0]["estimate"], a["estimate_percent"], 4))
    for level, values in a["M2_percent"].items():
        for tau, quoted in values.items():
            for r in exact_rows:
                if r["level"] == float(level) and r["at"]["T"] == float(tau):
                    rows.append({"item": f"exact M2, level {level}, tau {tau}, fixed {r['fixed']}, Pe' {r['Pe_prime_source']}"} | compared(r["error"]["M2"], quoted, 3))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 17: limit R -> 0 and the overshoot.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t17_audit_checks.json")
    confirm, q, share, models = load(settings["criterion_config"]), settings["overshoot_limit"], float(settings["share_f"]), settings["models"]
    source, hashes = D.settings_of(confirm), D.check_hashes(confirm)
    logger = logger_for("t17_overshoot", args.log_dir / "t17_overshoot_limit.log")
    try:
        shares = sorted({*q["u_s"], *(float(v) for v in linear(q["u_s_table"]))})
        table = [{"level": level, "Pe_prime": float(np.log1p(level)), "u_s": u, **maximum(q, float(np.log1p(level)), u)} for level in q["levels"] for u in shares]
        for r in table:
            r["overshoot_percentage_points"] = 100.0 * (r["max_error"] - r["level"])
            r["overshoot_over_one_minus_u_s"] = r["overshoot_percentage_points"] / (1.0 - r["u_s"]) if r["u_s"] < 1.0 else None
        exact = exact_points(q, confirm, source, share, models, table)
        excess = json.loads((JSON_DIR / "t14d_excess.json").read_text(encoding="utf-8"))
        result = {"description": "limit R -> 0 at fixed x = R tau, y = Phi1 tau against the exact two-reservoir solution", "hashes": hashes, "limit_maximum": table, "exact": exact,
                  "convergence": convergence(q, confirm, models), "search_limits": search_limits(q, confirm, source, share, models), "found_points_14d": found_points(excess, share), "audit": audit_table(q, table, exact)}
        save(args.out_dir / "t17_overshoot_limit.json", result, settings, started)
        for key in ("limit_maximum", "exact", "convergence", "search_limits", "found_points_14d", "audit"):
            for r in result[key]:
                note(logger, f"{key} {({k: v for k, v in r.items() if k != 'by_Pe_prime'})}")
        note(logger, f"{time.perf_counter() - started:.1f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
