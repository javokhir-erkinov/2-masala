"""Series 14c: steady error of M1 and M2 between two mixed reservoirs.

(a) closed formula against the transient solution at random points, T = 5000 where the column is
    steady by then (slowest rate of M2) and at a very late time for every point;
(b) limit R1 -> 0, u_s = 1: Eqs. (17) and (21) of the article (constant source);
(c) background factor for upward flow;
(d) supremum over R and Phi: closed form against the grid of the configuration, place of the maximum.

Output: results/json/t14c_steady.json, results/csv/t14c_supremum.csv.
"""

from __future__ import annotations

import argparse
import csv
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt import asymptotics as A
from aquisalt import column_two_reservoir as W

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14_formula_map import logspace
from .t14b_two_reservoir import advective_supremum


def steady_points(settings: dict[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Random points of the check and (slowest rate of M2) T."""
    q = settings["steady"]["check"]
    rng, n = np.random.default_rng(int(q["seed"])), int(q["points"])

    def log_uniform(limits):
        return limits[0] * (limits[1] / limits[0]) ** rng.random(n)

    x = {"P": log_uniform(q["Pe_prime"]) * np.where(rng.random(n) < 0.5, 1.0, -1.0)}
    for k in ("R", "Phi", "R1", "Phi1"):
        x[k] = log_uniform(q[k])
    x["Phi"] = np.where(rng.random(n) < float(q["zero_share_of_Phi"]), 0.0, x["Phi"])
    for k in ("gamma", "u_s"):
        x[k] = q[k][0] + (q[k][1] - q[k][0]) * rng.random(n)
    e1, e2 = x["Phi1"] + x["R1"] * np.maximum(-x["P"], 0.0), x["Phi"] + x["R"] * np.maximum(x["P"], 0.0)
    half, middle = 0.5 * (e1 + x["R1"] - e2 - x["R"]), 0.5 * (e1 + x["R1"] + e2 + x["R"])
    fast = middle + np.sqrt(half * half + x["R"] * x["R1"])
    return x, (e1 * e2 + e1 * x["R"] + e2 * x["R1"]) / fast * float(q["T"])


def transient_check(settings: dict[str, Any]) -> dict[str, Any]:
    q = settings["steady"]["check"]
    x, decay = steady_points(settings)
    sigma = x["gamma"] + x["u_s"] * (1.0 - x["gamma"])
    closed = 1.0 + W.steady_error_two_reservoir(x["P"], x["R"], x["Phi"], x["R1"], x["Phi1"], x["gamma"], x["u_s"])
    fixed = (x["R"], x["Phi"], x["R1"], x["Phi1"], x["gamma"], sigma)
    rows = []
    for name, T, keep in (("T", float(q["T"]), decay >= float(q["decay_min"])), ("T_late", float(q["T_late"]), np.ones(decay.size, bool))):
        base = W.lower_concentration("M0", x["P"], T, *fixed)
        for m in settings["models"]:
            d = np.abs(W.lower_concentration(m, x["P"], T, *fixed) / base / closed - 1.0)[keep]
            k = np.flatnonzero(keep)[int(np.argmax(d))]
            rows.append({"time": name, "T": T, "model": m, "points": int(keep.sum()), "up": int((x["P"][keep] < 0).sum()), "max_relative_difference": float(d.max()),
                         "median": float(np.median(d)), "above_limit": int((d >= float(q["limit"])).sum()), "at": {a: float(v[k]) for a, v in x.items()}})
        for m, pair in (("M0", 1), ("M2", 1)):
            u2 = W.lower_concentration(m, x["P"], T, *fixed)
            s2 = W.steady_concentrations(m, x["P"], *fixed)[pair]
            rows.append({"time": name, "T": T, "model": m, "quantity": "u2 itself", "points": int(keep.sum()), "max_relative_difference": float(np.abs(u2 / s2 - 1.0)[keep].max())})
    return {"points_drawn": int(decay.size), "limit": q["limit"], "rows": rows, "points_not_steady_at_T": int((decay < float(q["decay_min"])).sum())}


def limits(settings: dict[str, Any]) -> dict[str, Any]:
    q = settings["steady"]["supremum_grid"]
    Pe, gamma = np.asarray(q["Pe_prime"])[:, None, None], np.asarray(q["gamma"])[None, :, None]
    phi = logspace(q["Phi"])[None, None, :]
    g = gamma / (1.0 - gamma)
    out = {}
    for name, P in (("up", -Pe), ("down", Pe)):
        expected = (1.0 - P * g) * (1.0 + A.steady_error(P, 1.0, phi)) - 1.0
        out[f"eq17_{name}"] = {f"R1={r:g}": float(np.abs(W.steady_error_two_reservoir(P, 1.0, phi, r, 1.0, gamma, 1.0) - expected).max()) for r in (0.0, 1e-12, 1e-6, 1e-3)}
    top = np.maximum(*W.steady_supremum(-Pe[..., 0], gamma[..., 0], 1.0, 0.0, 1.0))
    down = np.maximum(*W.steady_supremum(Pe[..., 0], gamma[..., 0], 1.0, 0.0, 1.0))
    out["eq21_max_relative_difference"] = float(np.abs(top / advective_supremum(Pe[..., 0], gamma[..., 0]) - 1.0).max())
    out["down_max_relative_difference"] = float(np.abs(down / (Pe[..., 0] / ((1.0 - gamma[..., 0]) * (1.0 + Pe[..., 0]))) - 1.0).max())
    return out


def background_factor(settings: dict[str, Any]) -> dict[str, Any]:
    x, _ = steady_points(settings)
    Pe, gamma = np.abs(x["P"]), x["gamma"]
    sigma = gamma + x["u_s"] * (1.0 - gamma)
    a = (-Pe, x["R"], x["Phi"], x["R1"], x["Phi1"])
    ratio = (1.0 + W.steady_error_two_reservoir(*a, gamma, x["u_s"])) / (1.0 + W.steady_error_two_reservoir(*a, 0.0, x["u_s"]))
    factor = 1.0 + Pe * gamma / (sigma - gamma) * (1.0 + x["R1"] * Pe / x["Phi1"])
    q = settings["steady"]["check"]
    late = [W.lower_concentration("M2", -Pe, float(q["T_late"]), *a[1:], gm, gm + x["u_s"] * (1.0 - gm)) for gm in (gamma, 0.0 * gamma)]
    return {"points": int(Pe.size), "max_relative_difference": float(np.abs(ratio / factor - 1.0).max()),
            "max_relative_difference_transient": float(np.abs(late[0] / late[1] / factor - 1.0).max()), "largest_factor": float(factor.max())}


def supremum(settings: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    q = settings["steady"]["supremum_grid"]
    R, Phi = logspace(q["R"])[:, None], logspace(q["Phi"])[None, :]
    rows = []
    for sign, Pe, g, us, r1, f1 in product((-1.0, 1.0), q["Pe_prime"], q["gamma"], q["u_s"], q["R1"], q["Phi1"]):
        zero, far = (float(v) for v in W.steady_supremum(sign * Pe, g, us, r1, f1))
        row = {"direction": "up" if sign < 0 else "down", "Pe_prime": Pe, "gamma": g, "u_s": us, "R1": r1, "Phi1": f1, "at_Phi_0": zero, "limit_Phi_over_R_inf": far, "A_2": max(zero, far)}
        if np.isfinite(row["A_2"]):
            with np.errstate(invalid="ignore"):
                e = np.abs(W.steady_error_two_reservoir(sign * Pe, R, Phi, r1, f1, g, us))
            i, j = np.unravel_index(int(np.nanargmax(e)), e.shape)
            row |= {"grid_maximum": float(e[i, j]), "grid_R": float(R[i, 0]), "grid_Phi": float(Phi[0, j])}
        rows.append(row)
    summary = []
    for d in ("up", "down"):
        x = [r for r in rows if r["direction"] == d]
        f = [r for r in x if "grid_maximum" in r]
        big = [r for r in f if r["A_2"] > 1e-12]
        at0 = [r for r in big if r["at_Phi_0"] >= r["limit_Phi_over_R_inf"]]
        summary.append({"direction": d, "combinations": len(x), "infinite": len(x) - len(f), "zero": len(f) - len(big), "supremum_at_Phi_0": len(at0), "supremum_at_Phi_over_R_infinite": len(big) - len(at0),
                        "grid_maximum_at_Phi_0": sum(r["grid_Phi"] == 0.0 for r in big), "grid_above_closed": sum(r["grid_maximum"] > r["A_2"] * (1 + 1e-10) + 1e-14 for r in f),
                        "max_relative_gap": max((1.0 - r["grid_maximum"] / r["A_2"] for r in big), default=None),
                        "places_not_at_Phi_0": {k: sorted({r[k] for r in big if r not in at0}) for k in ("gamma", "u_s", "R1", "Phi1")}})
    return {"rows": summary, "grid": {"R": [q["R"]["min"], q["R"]["max"], q["R"]["points"]], "Phi": [q["Phi"]["min"], q["Phi"]["max"], q["Phi"]["points"]]}}, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14c: steady two-reservoir error.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14c_steady.log")
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14c_criterion.json")
    logger = logger_for("t14c_steady", args.log)
    try:
        top, rows = supremum(settings)
        result = {"description": "steady error of M1 and M2 between two mixed reservoirs", "transient": transient_check(settings), "limits": limits(settings),
                  "background_factor": background_factor(settings), "supremum": top}
        save(args.out_dir / "t14c_steady.json", result, settings, started)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        with (args.csv_dir / "t14c_supremum.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=["direction", "Pe_prime", "gamma", "u_s", "R1", "Phi1", "at_Phi_0", "limit_Phi_over_R_inf", "A_2", "grid_maximum", "grid_R", "grid_Phi"])
            w.writeheader()
            w.writerows(rows)
        for k in ("transient", "limits", "background_factor", "supremum"):
            note(logger, f"{k}: {result[k]}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
