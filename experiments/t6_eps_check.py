"""Definition and denominator of the T6/T18 error eps.

eps = (m2_model - m2_M0) / m2_M0 (t6_error_map.json, 'definitions.error'); m2 = n2 b2 c2 per unit
area and c2(0) = 0, so the denominator is the salt gained by the lower layer in M0. Where it is
tiny eps becomes huge without meaning. Here:
1. from t6_error_map.json only: nodes with m2_M0 < fraction * n2 b2 c1 are 'undefined'
   (fraction and reference in the config); per model, leakage direction and (base or all R, Phi):
   number of undefined nodes, shares |eps| <= 1 % and 5 % and min |eps| over the defined nodes;
2. T18 field points: the column problem (aquisalt.reduced.column_problem algorithm, M0, M1, M2,
   base R and Phi, leakage down) is solved directly at (Pe', t/t_d) of each point; output: m2 of
   every model, M_in = salt that entered the aquitard from the upper layer in M0 (integral of J+),
   eps, the defined/undefined flag and |m2_model - m2_M0| / M_in.

Output: results/json/t6_eps_check.json, results/log/t6_eps_check.log.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.reduced import exchange

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save


def column_with_inflow(model: str, qL: float, nprime: float, bprime: float, dstar: float, water: float,
                       through: float, times: np.ndarray, substeps: int, sublayers: int, c1: float) -> dict[str, float]:
    """Same steps as aquisalt.reduced.column_problem (one column); also integrates J+ (implicit)."""
    q = np.array([qL])
    one = np.ones(1)
    outflow = through + max(qL, 0.0)
    profiles = np.zeros((1, int(sublayers)))
    c2 = np.zeros(1)
    c1v = np.full(1, c1)
    first = float(times[0])
    edges = [0.0] + list(np.geomspace(first * 1e-4, first, 41))
    schedule = [(r - l) for l, r in zip(edges[:-1], edges[1:])]
    for index in range(1, len(times)):
        schedule += [float(times[index] - times[index - 1]) / substeps] * substeps
    inflow = 0.0
    for dt in schedule:
        cond, fluxes = exchange(model, q, nprime * one, bprime * one, np.zeros(1), dstar * one, int(sublayers), dt,
                                profiles, "exponential")
        diagonal = water / dt + outflow - cond.bottom_c2
        c2 = (water / dt * c2 + cond.bottom_c1 * c1v + cond.bottom_constant) / diagonal
        profiles = cond.a * c1v[:, None] + cond.b * c2[:, None] + cond.g
        inflow += float(fluxes(c1v, c2, profiles)[0][0]) * dt
    return {"m2_g_per_m2": float(water * c2[0]), "M_in_g_per_m2": inflow, "steps": len(schedule)}


def map_statistics(t6: dict[str, Any], threshold: dict[str, Any]) -> dict[str, Any]:
    cfg = t6["metadata"]["configuration"]
    nb = float(cfg["aquitard"]["nprime"]) * float(cfg["aquitard"]["bprime_m"])
    c1 = float(cfg["c1_g_per_l"])
    R = np.asarray(t6["R_values"], dtype=float)
    base = np.asarray(t6["M0_lower_mass_g_per_m2"], dtype=float)  # (sign, R, Phi, t, Pe)
    reference = (nb / R)[None, :, None, None, None] * c1
    undefined = base < float(threshold["fraction"]) * reference
    iR, iF = t6["base_indices"]
    out: dict[str, Any] = {"nodes_per_map": int(base.shape[3] * base.shape[4]),
                           "undefined_nodes_base_R_Phi": {}, "models": {}}
    for s, name in enumerate(("down", "up")):
        out["undefined_nodes_base_R_Phi"][name] = int(np.sum(undefined[s, iR, iF]))
    # per t/t_d: largest Pe' that is undefined (base R, Phi), to describe the hatched region
    times = np.asarray(t6["t_over_td"], dtype=float)
    peclet = np.asarray(t6["peclet"], dtype=float)
    out["undefined_t_over_td_max_base_R_Phi"] = {
        name: (float(times[np.any(undefined[s, iR, iF], axis=1)].max()) if np.any(undefined[s, iR, iF]) else None)
        for s, name in enumerate(("down", "up"))}
    out["undefined_peclet_range_base_R_Phi"] = {
        name: ([float(peclet[np.any(undefined[s, iR, iF], axis=0)].min()),
                float(peclet[np.any(undefined[s, iR, iF], axis=0)].max())] if np.any(undefined[s, iR, iF]) else None)
        for s, name in enumerate(("down", "up"))}
    for model, values in t6["errors"].items():
        err = np.array([[[[[np.nan if v is None else v for v in row] for row in phi] for phi in r] for r in sg]
                        for sg in values], dtype=float)
        res: dict[str, Any] = {}
        for s, name in enumerate(("down", "up")):
            for scope, sl in (("base_R_Phi", (s, iR, iF)), ("all_R_Phi", (s,))):
                e = err[sl]
                u = undefined[sl]
                ok = np.isfinite(e)
                d = ok & ~u
                res[f"{name}|{scope}"] = {
                    "nodes": int(ok.sum()), "undefined": int((ok & u).sum()), "defined": int(d.sum()),
                    "share_abs_le_1pct_all_nodes": float(np.mean(np.abs(e[ok]) <= 0.01)),
                    "share_abs_le_5pct_all_nodes": float(np.mean(np.abs(e[ok]) <= 0.05)),
                    "share_abs_le_1pct_defined": float(np.mean(np.abs(e[d]) <= 0.01)) if d.any() else None,
                    "share_abs_le_5pct_defined": float(np.mean(np.abs(e[d]) <= 0.05)) if d.any() else None,
                    "max_abs_eps_all_nodes": float(np.max(np.abs(e[ok]))),
                    "max_abs_eps_defined": float(np.max(np.abs(e[d]))) if d.any() else None,
                }
        out["models"][model] = res
    out["undefined_mask_base_R_Phi"] = {name: undefined[s, iR, iF].astype(int).tolist()
                                        for s, name in enumerate(("down", "up"))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Definition of eps in T6/T18.")
    parser.add_argument("--config", default="t6_eps_check.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t6_eps_check.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t6_eps_check.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t6_eps_check", args.log)
    try:
        settings = load(args.config)
        t6 = json.loads((ROOT / settings["t6_json"]).read_text(encoding="utf-8"))
        t18 = json.loads((ROOT / settings["t18_json"]).read_text(encoding="utf-8"))
        threshold = settings["undefined_threshold"]
        stats = map_statistics(t6, threshold)
        note(logger, f"undefined nodes (base R, Phi): {stats['undefined_nodes_base_R_Phi']}")
        cfg = t6["metadata"]["configuration"]
        nprime, bprime = float(cfg["aquitard"]["nprime"]), float(cfg["aquitard"]["bprime_m"])
        dstar = float(cfg["aquitard"]["Dprime_star_m2_per_day"])
        c1 = float(cfg["c1_g_per_l"])
        iR, iF = t6["base_indices"]
        R, Phi = float(t6["R_values"][iR]), float(t6["Phi_values"][iF])
        td = bprime**2 / dstar
        water = nprime * bprime / R
        through = Phi * water / td
        fs = settings["field_point_solve"]
        sublayers = int(t6["M_used"])
        points = []
        for p in t18["field_points"]["points"]:
            pe, tt = float(p["Pe_prime"]), float(p["t_over_td"])
            qL = pe * nprime * dstar / bprime
            t = tt * td
            times = np.geomspace(float(fs["output_times_over_t"]["first"]) * t, t, int(fs["output_times_over_t"]["points"]))
            ref = column_with_inflow("M0", qL, nprime, bprime, dstar, water, through, times,
                                     int(fs["substeps_per_output_interval"]), sublayers, c1)
            limit = float(threshold["fraction"]) * water * c1
            row = {k: p[k] for k in ("source", "V_pore_m_per_year", "t_year", "De_is_central", "Pe_prime", "t_over_td",
                                     "inside_map")}
            row.update({"m2_M0_g_per_m2": ref["m2_g_per_m2"], "M_in_M0_g_per_m2": ref["M_in_g_per_m2"],
                        "undefined_threshold_g_per_m2": limit, "eps_defined": ref["m2_g_per_m2"] >= limit,
                        "m2_M0_over_M_in": ref["m2_g_per_m2"] / ref["M_in_g_per_m2"] if ref["M_in_g_per_m2"] > 0 else None})
            for model in fs["models"]:
                r = column_with_inflow(model, qL, nprime, bprime, dstar, water, through, times,
                                       int(fs["substeps_per_output_interval"]), sublayers, c1)
                diff = r["m2_g_per_m2"] - ref["m2_g_per_m2"]
                row[model] = {"m2_g_per_m2": r["m2_g_per_m2"], "M_in_g_per_m2": r["M_in_g_per_m2"],
                              "eps_direct": diff / ref["m2_g_per_m2"] if ref["m2_g_per_m2"] > 0 else None,
                              "eps_t18_interpolated": p.get(f"{model}_error_base_down"),
                              "abs_dm2_over_M_in_M0": abs(diff) / ref["M_in_g_per_m2"] if ref["M_in_g_per_m2"] > 0 else None}
            points.append(row)
            note(logger, f"{p['source']} t={p['t_year']}: m2_M0={ref['m2_g_per_m2']:.3e}, M_in={ref['M_in_g_per_m2']:.3e}, "
                         f"M1 {row['M1']['abs_dm2_over_M_in_M0']:.3e}, M2 {row['M2']['abs_dm2_over_M_in_M0']:.3e}")
        save(args.json, {"description": settings["description"], "definition_t6": t6["definitions"]["error"],
                         "base_R": R, "base_Phi": Phi, "map": stats, "field_points": points}, settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
