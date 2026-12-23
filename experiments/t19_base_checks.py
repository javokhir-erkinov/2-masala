"""Series 19: checks of the base scenario from existing files.

No model run. a) M_top against a semi-infinite diffusive layer; b) grid Peclet number of the aquifer
advection from the stored heads after 20 years; c) covariance of lognormal_field; d) storage supremum at
the 5% level; e) violations beyond u_s = 1 at 1%; f) nodes above the estimate on the grid of Fig. 4 and
whether its gamma and Phi1 values belong to the factorial grid.

Output: results/json/t19_base_checks.json.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.grid import Grid

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t14d_factorial import grid_axes as factorial_axes
from .t9_window import lognormal_field


def read(name: str) -> Any:
    return json.loads((JSON_DIR / name).read_text(encoding="utf-8"))


def semi_infinite(q, config, base) -> dict[str, Any]:
    f, init, years = config["transport"]["fields"], config["transport"]["initial"], float(q["years"])
    t = years * float(q["day_per_year"])
    area = base["domain"]["length_x_m"] * base["domain"]["length_y_m"]
    dc = init["c1_g_per_l"] - init["cprime_g_per_l"]
    depth = math.sqrt(f["Dprime_star_m2_per_day"] * t / math.pi)
    mass = 2.0 * f["nprime"] * dc * depth * area
    m = q["masses"]
    row = next(r for r in read(m["file"])["rows"] if r["region"] == m["region"] and r["model"] == m["model"] and r["time_day"] == m["time_day"])
    stored = float(row[m["key"]])
    return {"formula": q["semi_infinite"], "nprime": f["nprime"], "D_m2_per_day": f["Dprime_star_m2_per_day"], "c1_minus_cb_g_per_l": dc, "time_day": t, "area_m2": area,
            "sqrt_D_t_over_pi_m": depth, "keys": {"nprime": "t5_reduced_models.json: transport.fields.nprime", "D": "transport.fields.Dprime_star_m2_per_day",
                                                    "c1": "transport.initial.c1_g_per_l", "c_b": "transport.initial.cprime_g_per_l", "area": "base_wide10.json: domain.length_x_m * length_y_m"},
            "semi_infinite_kg": mass, "stored_kg": stored, "stored_key": f"{m['file']}: rows (whole, M0, 7300 d)/{m['key']}", "difference_percent": 100.0 * (mass / stored - 1.0),
            "t_over_t_d": t * f["Dprime_star_m2_per_day"] / base["fields"]["bprime_m"] ** 2, "audit_kg": q["audit_kg"]}


def cell_velocity(head: np.ndarray, xc: np.ndarray, yc: np.ndarray, k_over_n: float) -> tuple[np.ndarray, np.ndarray]:
    """Pore velocity at cell centres: face values -k/n dh/ds between neighbouring centres, cell value the mean of its two faces."""

    def centred(face: np.ndarray, axis: int) -> np.ndarray:
        a = np.moveaxis(face, axis, 0)
        out = np.empty((a.shape[0] + 1,) + a.shape[1:])
        out[1:-1] = 0.5 * (a[:-1] + a[1:])
        out[0], out[-1] = a[0], a[-1]
        return np.moveaxis(out, 0, axis)

    fx = -k_over_n * np.diff(head, axis=1) / np.diff(xc)[None, :]
    fy = -k_over_n * np.diff(head, axis=0) / np.diff(yc)[:, None]
    return centred(fx, 1), centred(fy, 0)


def peclet(q, config, base) -> dict[str, Any]:
    p, f = q["peclet"], config["transport"]["fields"]
    grid = Grid.from_config(base)
    z = np.load(JSON_DIR / "t10_mf6_maps.npz")
    h, H = z["aquisalt|Na10|7300.0|h_m"], z["aquisalt|Na10|7300.0|H_m"]
    xc, yc = grid.x_centres_m, grid.y_centres_m
    centre = 0.5 * float(base["domain"]["length_x_m"])
    inside = (np.abs(xc - centre)[None, :] <= p["central_half_width_m"]) & (np.abs(yc - centre)[:, None] <= p["central_half_width_m"])
    out = {"heads": p["heads"], "velocity": p["velocity"], "D_xx": p["D_xx"], "central_cells": int(inside.sum())}
    layers = {"upper": (h, float(base["fields"]["K1_m_per_day"]), f["n1"], f["alpha_L1_m"], f["alpha_T1_m"], f["Dstar1_m2_per_day"]),
              "lower": (H, float(base["fields"]["T2_m2_per_day"]) / f["b2_m"], f["n2"], f["alpha_L2_m"], f["alpha_T2_m"], f["Dstar2_m2_per_day"])}
    step = float(config["time"]["max_step_day"])
    for name, (head, K, n, aL, aT, dstar) in layers.items():
        vx, vy = cell_velocity(head, xc, yc, K / n)
        speed = np.hypot(vx, vy)
        safe = np.where(speed > 0.0, speed, 1.0)
        dxx = aT * speed + (aL - aT) * vx**2 / safe + dstar
        dyy = aT * speed + (aL - aT) * vy**2 / safe + dstar
        step_xy = np.maximum(grid.dx_m[None, :], grid.dy_m[:, None])
        pe = speed * step_xy / (aL * speed + dstar)
        tensor = np.maximum(np.abs(vx) * grid.dx_m[None, :] / dxx, np.abs(vy) * grid.dy_m[:, None] / dyy)
        use, v, use_t = pe[inside], speed[inside], tensor[inside]
        k = int(np.argmax(np.where(inside, pe, -1.0)))
        out[name] = {"K_m_per_day": K, "porosity": n, "alpha_L_m": aL, "alpha_T_m": aT, "D_star_m2_per_day": dstar,
                     "grid_peclet_max": float(use.max()), "grid_peclet_median": float(np.median(use)), "grid_peclet_5_95": [float(np.percentile(use, 5)), float(np.percentile(use, 95))],
                     "upper_limit_dx_over_alpha_L": 45.0 / aL,
                     "with_tensor_diagonal": {"definition": "max over x, y of |v_x| dx / D_xx with D_xx = alpha_T |v| + (alpha_L - alpha_T) v_x^2 / |v| + D* (as in transport._dispersion)",
                                              "max": float(use_t.max()), "median": float(np.median(use_t)), "upper_limit": 45.0 / (2.0 * math.sqrt(aT * (aL - aT)))}, "speed_m_per_day_median": float(np.median(v)), "speed_m_per_day_max": float(v.max()),
                     "at_max": {"x_m": float(np.broadcast_to(xc[None, :], pe.shape).ravel()[k]), "y_m": float(np.broadcast_to(yc[:, None], pe.shape).ravel()[k])},
                     "numerical_dispersivity_space_m": 45.0 / 2.0, "numerical_dispersivity_time_m_median": float(np.median(v) * step / 2.0),
                     "numerical_dispersivity_time_m_max": float(v.max() * step / 2.0)}
    runs = read("t16_gci_v10.json")["runs"]
    out["refined_grids"] = {"arrival_time_1_g_per_l": "not available on a finer grid: t16 files keep the well concentration at 365, 1825 and 7300 d only",
                            "c2_well_g_per_l": {k: {t: v["values"][t]["c2_well_g_per_l"] for t in v["values"]} for k, v in runs.items()},
                            "cell_size_at_well_m": read("t16_gci_v10.json")["cell_size_at_well_m"], "files_checked": q["arrival_files"],
                            "audit": p["audit"]}
    return out


def covariance(q) -> dict[str, Any]:
    c = q["covariance"]
    spec = load(c["config"])
    text = inspect.getsource(lognormal_field)
    field_spec = next((v for v in spec.values() if isinstance(v, dict) and "correlation_length_m" in v), None)
    if field_spec is None:
        field_spec = next(r["K1_field"] for r in spec.get("runs", []) if isinstance(r, dict) and "K1_field" in r)
    l = float(field_spec["correlation_length_m"])
    return {"script": c["script"], "function_source": text, "wave_number_draw": "each component normal with standard deviation sqrt(2)/l",
            "covariance": "sigma^2 exp(-r^2/l^2)", "l_m": l, "same_with_exp_minus_r2_over_2_lsq": l / math.sqrt(2.0), "integral_scale_m": l * math.sqrt(math.pi) / 2.0,
            "correlation_at_l": math.exp(-1.0), "spec": field_spec}


def storage(q) -> dict[str, Any]:
    s = q["storage"]
    row = read(s["file"])[s["key"]]
    return {"key": f"{s['file']}: {s['key']}", **row, "audit": s["audit"]}


def first_violation(q) -> dict[str, Any]:
    s = q["first_violation"]
    d = read(s["file"])
    rows = d["by_gamma_from_t14d_bracket"]
    one = [{"model": r["model"], "first_violated": {g: v["first_violated_u_s"] for g, v in r.items() if isinstance(v, dict)},
            "max_abs_eps": {g: v["max_abs_eps"] for g, v in r.items() if isinstance(v, dict)}} for r in rows if r["level"] == 0.01]
    node = d["points"]["grid_node"]
    return {"key_1_percent": f"{s['file']}: by_gamma_from_t14d_bracket (level 0.01)", "violations_at_1_percent_up_to_1.3": sum(v is not None for r in one for v in r["first_violated"].values()),
            "at_1_percent": one, "first_violation_5_percent": node, "excess_over_level_pp": 100.0 * (node["abs_eps"] - s["level_5"]), "key_5_percent": f"{s['file']}: points/grid_node/abs_eps"}


def fig3_grid(q) -> dict[str, Any]:
    s = q["fig3_grid"]
    d, z = read(s["file"]), np.load(JSON_DIR / s["npz"])
    confirm = {k: v.tolist() for k, v in factorial_axes(load("t14d_confirm.json")).items() if k in ("T", "Phi1", "gamma", "u_s")}
    rows = [r for r in d["rows"] if r["part"] == "domain"]
    counts = {f"{r['model']}, gamma {r['gamma']:g}": r["nodes_above_estimate"] for r in rows}
    total = {m: sum(r["nodes_above_estimate"] for r in rows if r["model"] == m) for m in ("M1", "M2")}
    tol = float(s["relative_tolerance"])

    def member(values, grid_values):
        g = np.asarray(grid_values, float)
        return [{"value": float(v), "in_factorial": bool(np.any(np.abs(g - v) <= tol * np.maximum(np.abs(g), abs(v))))} for v in values]

    at = [r["at"] for r in rows if r["nodes_above_estimate"] > 0]
    phi1 = sorted({a["Phi1"] for a in at})
    tau = np.asarray(d["T"], float)
    phi1_T = np.asarray(z["Phi1_T"], float)
    all_phi1 = (phi1_T[:, None] / tau[None, :]).ravel()
    inside = member(all_phi1, confirm["Phi1"])
    grid_axes = {"Phi1_T": phi1_T.tolist(), "tau": tau.tolist(), "tau_in_factorial_T": member(tau, confirm["T"]),
                 "Phi1_pairs": int(all_phi1.size), "Phi1_pairs_in_factorial": int(sum(m["in_factorial"] for m in inside)),
                 "Phi1_values_in_factorial": sorted({m["value"] for m in inside if m["in_factorial"]})}
    return {"key": f"{s['file']}: rows[part = domain]/nodes_above_estimate", "nodes_above_estimate": counts, "total": total, "audit": s["audit"],
            "gamma": member([float(v) for v in z["gamma"]], confirm["gamma"]), "Phi1_of_worst_nodes": member(phi1, confirm["Phi1"]),
            "axes": grid_axes, "factorial_gamma": confirm["gamma"], "factorial_T": confirm["T"], "factorial_u_s": confirm["u_s"], "u_s": member(np.asarray(z["u_s"], float), confirm["u_s"]), "factorial_Phi1": confirm["Phi1"], "note": "on the Fig. 4 grid Phi1 follows from Phi1 tau and tau, so it is not a fixed axis"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 19: checks of the base scenario from existing files.")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t19_audit_v08.json")
    q = settings["base_checks"]
    config = load("t5_reduced_models.json")
    base = load(config["base_config"])
    logger = logger_for("t19_base", args.log_dir / f"{q['output']}.log")
    try:
        result = {"description": "checks of the base scenario from existing files", "M_top": semi_infinite(q, config, base), "grid_peclet": peclet(q, config, base),
                  "covariance": covariance(q), "storage_supremum": storage(q), "first_violation": first_violation(q), "fig3_grid": fig3_grid(q)}
        save(args.out_dir / f"{q['output']}.json", result, settings, started)
        g = result["grid_peclet"]
        note(logger, f"M_top {result['M_top']['semi_infinite_kg']:.6e} vs {result['M_top']['stored_kg']:.6e} kg, {result['M_top']['difference_percent']:.4f} %")
        note(logger, f"grid Peclet max {g['upper']['grid_peclet_max']:.4f} / {g['lower']['grid_peclet_max']:.4f}, median {g['upper']['grid_peclet_median']:.4f} / {g['lower']['grid_peclet_median']:.4f}")
        note(logger, f"l = {result['covariance']['l_m']} m; storage tau {result['storage_supremum']['tau']}; 1 % violations {result['first_violation']['violations_at_1_percent_up_to_1.3']}; above estimate {result['fig3_grid']['total']}")
        note(logger, f"{time.perf_counter() - started:.1f} s")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
