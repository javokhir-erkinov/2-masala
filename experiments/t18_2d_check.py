"""The T18 rule checked in the coupled 2D model.

T18 (column problem, alpha'_z = 0): with Pe' < 0.02 and t/t_d > 6 the diffusive exchange (M2,
EUREKA form) gives < 5 % error in the lower-layer salt. Here the rule is tested column by column
in the coupled model (base_wide10, salt of T5); only the aquitard changes: thickness b', K'
multiplier fK and alpha'_z (configs/t18_2d_check.json).

Stages
  precheck  water-only runs (the water solution does not depend on salt): Pe' and t/t_d of every
            column at every output time, share of class-A columns; if no variant reaches the
            minimum share at the decision time, every fK is multiplied by the step-down factor
            once (recorded in the JSON).
  main      M0, M1, M2 for every variant, the discretisation check (steps x 0.5, M x 2) and the
            per-column comparison with the rule.
  repeat    the variant with the shortest wall time again without the cache; raw arrays are
            compared bitwise with the cached first run.

Per column ij and output time: Pe'_ij = |q_L| b' / (n' D'_z), n' D'_z = alpha'_z |q_L| + n' D'*,
t/t_d with t_d,ij = b'^2 / D'_z, m2_ij = n2 b2 c2_ij A_ij, eps_ij = (m2^Mk - m2^M0) / m2^M0
(undefined where m2^M0 < 0.01 n2 b2 c1 A_ij), |dm2_ij| / M_in,ij with M_in,ij the salt that
entered the aquitard column from the upper layer in M0 (time integral of J+ A).

Output: results/json/t18_2d_check_precheck.json, t18_2d_check.json, t18_2d_check_points.npz,
t18_2d_check_repeat.json, results/log/t18_2d_check*.log, results/csv/t18_2d_check_summary.csv.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.coupling import water_consistency
from aquisalt.flow import FlowModel
from aquisalt.reduced import DEFINITIONS, ReducedTransportModel
from aquisalt.transport import initial_sublayer_rule

from ._common import JSON_DIR, LOG_DIR, ROOT, cached_call, close_logger, load, logger_for, note, save
from .t5_reduced_models import model_config


# ------------------------------------------------------------------ configurations
def variant_key(bprime: float, fK: float, alpha: float | None) -> str:
    key = f"b{bprime:g}_fK{fK:g}"
    return key if alpha is None else f"{key}_alpha{alpha:g}"


def variant_config(settings: dict[str, Any], bprime: float, fK: float, alpha: float | None = None,
                   step_factor: float = 1.0, M_min: int | None = None) -> dict[str, Any]:
    config = model_config(load(settings["base_salt_config"]))
    config["name"] = f"{settings['name']}_{variant_key(bprime, fK, alpha)}"
    config["fields"]["bprime_m"] = float(bprime)
    config["fields"]["Kprime_m_per_day"] = float(fK) * float(config["fields"]["Kprime_m_per_day"])
    if alpha is not None:
        config["transport"]["fields"]["alphaprime_z_m"] = float(alpha)
    config["time"]["output_days"] = [float(t) for t in settings["output_days"]]
    if step_factor != 1.0:
        config["time"]["max_step_day"] = float(config["time"]["max_step_day"]) * step_factor
        config["time"]["step_schedule"]["first_step_day"] = (
            float(config["time"]["step_schedule"]["first_step_day"]) * step_factor)
    if M_min is not None:
        config["transport"]["aquitard"]["M_min"] = int(M_min)
    return config


def auto_M(config: dict[str, Any]) -> int:
    t = config["transport"]
    rule = initial_sublayer_rule(int(t["aquitard"]["M_min"]), t["aquitard"].get("M_rule", "auto"), "exponential",
                                 float(t["t_min_report_days"]), np.array([float(config["fields"]["bprime_m"])]),
                                 np.array([float(t["fields"]["Dprime_star_m2_per_day"])]))
    return int(rule["M_initial"])


def column_numbers(config: dict[str, Any], qL: np.ndarray) -> dict[str, np.ndarray]:
    """Pe', D'_z and t_d of every column for the leakage qL (m/day)."""
    f = config["transport"]["fields"]
    nprime, alpha, dstar = float(f["nprime"]), float(f["alphaprime_z_m"]), float(f["Dprime_star_m2_per_day"])
    bprime = float(config["fields"]["bprime_m"])
    product = alpha * np.abs(qL) + nprime * dstar          # n' D'_z
    dz = product / nprime
    return {"Pe": np.abs(qL) * bprime / product, "Dz": dz, "td": bprime ** 2 / dz}


def classify(rule: dict[str, Any], Pe: np.ndarray, tt: np.ndarray) -> np.ndarray:
    """0 = A (inside the rule region), 1 = B (near its boundary), 2 = C (outside)."""
    a = (Pe < rule["Pe_max"]) & (tt > rule["t_over_td_min"])
    near_pe = (Pe >= rule["near_Pe"][0]) & (Pe < rule["near_Pe"][1])
    near_t = (tt > rule["near_t_over_td"][0]) & (tt <= rule["near_t_over_td"][1])
    b = ~a & (near_pe | near_t)
    return np.where(a, 0, np.where(b, 1, 2))


# ------------------------------------------------------------------ precheck (water only)
def water_only(config: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    flow = FlowModel(config)
    outputs, worst = [], 0.0
    for step in flow.iterate_steps(transport_fluxes=False):
        worst = max(worst, abs(float(step["log"]["relative_balance_residual"])))
        if step["is_output"]:
            outputs.append({"time_day": step["time_day"], "qL_m_per_day": np.asarray(step["qL_m_per_day"]).reshape(flow.grid.shape).copy()})
    return {"outputs": outputs, "area_m2": flow.grid.area_m2.copy(), "max_water_relative_residual": worst,
            "wall_time_s": time.perf_counter() - started}


def precheck_summary(settings: dict[str, Any], config: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    rule = settings["rule"]
    area = np.asarray(run["area_m2"])
    rows = []
    for out in run["outputs"]:
        q = out["qL_m_per_day"]
        n = column_numbers(config, q)
        tt = out["time_day"] / n["td"]
        cls = classify(rule, n["Pe"], tt)
        rows.append({
            "time_day": out["time_day"],
            "columns": int(q.size),
            "share_columns": {k: float(np.mean(cls == i)) for i, k in enumerate("ABC")},
            "share_area": {k: float(np.sum(area[cls == i]) / np.sum(area)) for i, k in enumerate("ABC")},
            "share_columns_down": float(np.mean(q > 0)),
            "Pe_quantiles": {p: float(np.percentile(n["Pe"], float(p))) for p in ("0", "5", "50", "95", "100")},
            "t_over_td_quantiles": {p: float(np.percentile(tt, float(p))) for p in ("0", "5", "50", "95", "100")},
        })
    return {"rows": rows, "max_water_relative_residual": run["max_water_relative_residual"],
            "wall_time_s": run["wall_time_s"]}


def precheck(settings: dict[str, Any], cache_dir: str | None, logger) -> dict[str, Any]:
    v = settings["aquitard_variants"]
    p = settings["precheck"]
    rule = settings["rule"]

    def evaluate(fks: list[float]) -> dict[str, Any]:
        jobs = {variant_key(b, fk, None): variant_config(settings, b, fk) for b in v["bprime_m"] for fk in fks}
        with ProcessPoolExecutor(max_workers=min(len(jobs), int(settings["parallel_processes"]))) as pool:
            futures = {k: pool.submit(cached_call, cache_dir, f"t18_2d_water_{k}", water_only, c) for k, c in jobs.items()}
            result = {}
            for k, fut in futures.items():
                result[k] = precheck_summary(settings, jobs[k], fut.result())
                last = [r for r in result[k]["rows"] if r["time_day"] == p["decision_time_day"]][0]
                note(logger, f"precheck {k}: 20 y class A share {last['share_columns']['A']:.4f}, "
                     f"Pe' median {last['Pe_quantiles']['50']:.3g}, t/t_d median {last['t_over_td_quantiles']['50']:.3g} "
                     f"({result[k]['wall_time_s']:.0f} s)")
        return result

    fks = [float(x) for x in v["fK"]]
    first = evaluate(fks)

    def best(result):
        return max(r["share_columns"]["A"] for x in result.values() for r in x["rows"] if r["time_day"] == p["decision_time_day"])

    record = {"fK_initial": fks, "variants_initial": first, "max_share_A_initial": best(first),
              "min_share_in_rule_region": p["min_share_in_rule_region"]}
    if best(first) >= p["min_share_in_rule_region"]:
        record.update({"fK_step_down_applied": False, "fK_used": fks, "variants_used": first})
    else:
        lowered = [fk * float(p["fK_step_down_factor"]) for fk in fks]
        second = evaluate(lowered)
        record.update({"fK_step_down_applied": True, "fK_used": lowered, "variants_used": second,
                       "max_share_A_after_step_down": best(second)})
    record["alpha_zero_fK_used"] = float(v["alpha_zero_variant"]["fK"]) * (
        float(p["fK_step_down_factor"]) if record["fK_step_down_applied"] else 1.0)
    return record


# ------------------------------------------------------------------ main runs
def run_columns(config: dict[str, Any], model: str) -> dict[str, Any]:
    """Coupled run with one reduced model (same loop as aquisalt.reduced.run_reduced) that also
    keeps the per-column time integral of J+ and, for M0, the lower-layer face flows at outputs."""
    started = time.perf_counter()
    flow = FlowModel(config)
    transport = ReducedTransportModel(config, flow.grid, model=model)
    area = flow.grid.area_m2
    cum_top = np.zeros(flow.grid.shape)
    outputs = []
    worst = {"water": 0.0, "salt": 0.0, "water_cell": 0.0, "salt_linear": 0.0}
    over = {"water": 0, "salt": 0}
    steps, min_c = 0, math.inf
    for step in flow.iterate_steps(transport_fluxes=True):
        consistency = water_consistency(flow, step)
        salt = transport.advance(step)
        balance = salt["salt_balance"]
        dt = salt["dt_day"]
        top = salt["J_top_g_per_m2_day"].reshape(flow.grid.shape)
        cum_top += dt * top * area                              # (kg/m3)(m/day) = kg/m2/day; * m2 * day -> kg
        water_rel = abs(float(step["log"]["relative_balance_residual"]))
        salt_rel = abs(float(balance["relative_residual"]))
        worst["water"] = max(worst["water"], water_rel)
        worst["salt"] = max(worst["salt"], salt_rel)
        worst["water_cell"] = max(worst["water_cell"], float(consistency))
        worst["salt_linear"] = max(worst["salt_linear"], float(salt["relative_linear_residual"]))
        over["water"] += water_rel > 1e-10
        over["salt"] += salt_rel > 1e-10
        min_c = min(min_c, float(salt["min_concentration_g_per_l"]))
        steps += 1
        if step["is_output"]:
            out = {"time_day": salt["time_day"],
                   "c2_g_per_l": transport.c2.copy(),
                   "qL_m_per_day": step["fluxes"]["qL_m_per_day"].reshape(flow.grid.shape).copy(),
                   "J_top_g_per_m2_day": top.copy(),
                   "J_bottom_g_per_m2_day": salt["J_bottom_g_per_m2_day"].reshape(flow.grid.shape).copy(),
                   "cum_J_top_kg": cum_top.copy(),
                   "cum_J_top_units": "kg",
                   "masses_kg": transport.masses(step["h"], step["H"])}
            if model == "M0":
                out["lower_east_face_m3_per_day"] = np.asarray(step["fluxes"]["lower_east_face_m3_per_day"]).copy()
                out["lower_north_face_m3_per_day"] = np.asarray(step["fluxes"]["lower_north_face_m3_per_day"]).copy()
                out["lower_well_m3_per_day"] = np.asarray(step["fluxes"]["lower_well_m3_per_day"]).reshape(flow.grid.shape).copy()
            outputs.append(out)
    grid = flow.grid
    return {"model": model, "outputs": outputs, "area_m2": area.copy(), "steps": steps,
            "x_m": np.asarray(grid.x_centres_m).copy(), "y_m": np.asarray(grid.y_centres_m).copy(),
            "well_cells": [grid.well_cell(w["x_m"], w["y_m"]) for w in config["forcing"]["wells"]],
            "max_water_relative_residual": worst["water"], "max_salt_relative_residual": worst["salt"],
            "max_water_cell_consistency_residual": worst["water_cell"],
            "max_salt_relative_linear_residual": worst["salt_linear"],
            "steps_water_relative_residual_gt_1e-10": over["water"], "steps_salt_relative_residual_gt_1e-10": over["salt"],
            "min_concentration_g_per_l": min_c, "aquitard_M_rule": transport.sublayer_report(),
            "M_final": int(transport.sublayers), "wall_time_s": time.perf_counter() - started}


def horizontal_salt_share(m0_out: dict[str, Any], j: int, i: int) -> dict[str, float]:
    """Lower layer of column (j, i) in M0: horizontal advective salt inflow (upwind c2 of the
    neighbour, face flows of the step) against the salt received through the aquitard (J- A)."""
    c2 = m0_out["c2_g_per_l"]
    east, north = m0_out["lower_east_face_m3_per_day"], m0_out["lower_north_face_m3_per_day"]
    inflow_water, inflow_salt = 0.0, 0.0
    ny, nx = c2.shape
    # east faces: flow positive from (j, i) to (j, i + 1)
    if i > 0 and east[j, i - 1] > 0:
        inflow_water += east[j, i - 1]; inflow_salt += east[j, i - 1] * c2[j, i - 1]
    if i < nx - 1 and east[j, i] < 0:
        inflow_water -= east[j, i]; inflow_salt -= east[j, i] * c2[j, i + 1]
    if j > 0 and north[j - 1, i] > 0:
        inflow_water += north[j - 1, i]; inflow_salt += north[j - 1, i] * c2[j - 1, i]
    if j < ny - 1 and north[j, i] < 0:
        inflow_water -= north[j, i]; inflow_salt -= north[j, i] * c2[j + 1, i]
    vertical_salt = abs(float(m0_out["J_bottom_g_per_m2_day"][j, i])) * float(m0_out["area_m2"][j, i])
    vertical_water = abs(float(m0_out["qL_m_per_day"][j, i])) * float(m0_out["area_m2"][j, i])
    return {"horizontal_water_inflow_m3_per_day": float(inflow_water), "vertical_water_m3_per_day": vertical_water,
            "horizontal_salt_inflow_kg_per_day": float(inflow_salt), "vertical_salt_kg_per_day": vertical_salt,
            "horizontal_salt_share": float(inflow_salt / (inflow_salt + vertical_salt)) if inflow_salt + vertical_salt > 0 else None}


def inflow_kg(out: dict[str, Any]) -> np.ndarray:
    """Time integral of J+ A in kg. J+ is c (g/l = kg/m3) times a velocity, i.e. kg/(m2 day).

    run_columns stores the integral in kg and marks it with cum_J_top_units = "kg"; such
    results are returned unchanged, so a fresh run never takes the correction below.
    The factor 1000 applies only to cached runs written by an earlier version of run_columns:
    they carry no units marker and stored the integral divided by 1000 (g -> kg applied to a
    value already in kg). The factor is constant, so it is undone exactly once here."""
    if out.get("cum_J_top_units") == "kg":
        return out["cum_J_top_kg"]
    # legacy cache only: no units marker -> stored value is the integral / 1000
    return 1000.0 * out["cum_J_top_kg"]


def class_stats(eps: np.ndarray, defined: np.ndarray, ratio: np.ndarray, ratio_defined: np.ndarray) -> dict[str, Any]:
    e = np.abs(eps[defined])
    r = ratio[ratio_defined]
    return {"points": int(eps.size), "defined": int(defined.sum()),
            "max_abs_eps": float(e.max()) if e.size else None,
            "p95_abs_eps": float(np.percentile(e, 95.0)) if e.size else None,
            "share_abs_eps_ge_limit": None,  # filled by the caller
            "max_abs_dm2_over_M_in": float(r.max()) if r.size else None,
            "ratio_defined": int(ratio_defined.sum())}


def analyse(settings: dict[str, Any], config: dict[str, Any], runs: dict[str, Any]) -> dict[str, Any]:
    rule = settings["rule"]
    limit = float(rule["error_limit"])
    t = config["transport"]["fields"]
    n2, b2 = float(t["n2"]), float(t["b2_m"])
    c1 = float(config["transport"]["initial"]["c1_g_per_l"])
    m0 = runs["M0"]
    area = np.asarray(m0["area_m2"])
    well_j, well_i = m0["well_cells"][0]
    X, Y = np.meshgrid(m0["x_m"], m0["y_m"])
    dist = np.hypot(X - X[well_j, well_i], Y - Y[well_j, well_i])
    undefined_floor = float(settings["undefined_fraction"]) * n2 * b2 * c1 * area   # kg (g/l = kg/m3)
    points: dict[str, Any] = {}
    per_time, domain, violations, direction = [], [], [], []
    for k, out0 in enumerate(m0["outputs"]):
        tday = out0["time_day"]
        q = out0["qL_m_per_day"]
        num = column_numbers(config, q)
        tt = tday / num["td"]
        cls = classify(rule, num["Pe"], tt)
        m2_0 = n2 * b2 * out0["c2_g_per_l"] * area
        M_in = inflow_kg(out0)
        defined = m2_0 >= undefined_floor
        ratio_defined = M_in > 0
        direction.append({"time_day": tday, "share_columns_down": float(np.mean(q > 0)),
                          "share_columns_up": float(np.mean(q < 0)), "share_columns_zero": float(np.mean(q == 0)),
                          "share_area_down": float(np.sum(area[q > 0]) / np.sum(area)),
                          "share_columns": {c: float(np.mean(cls == i)) for i, c in enumerate("ABC")}})
        points.setdefault("time_day", []).append(np.full(q.size, tday))
        points.setdefault("Pe", []).append(num["Pe"].ravel())
        points.setdefault("t_over_td", []).append(tt.ravel())
        points.setdefault("qL", []).append(q.ravel())
        points.setdefault("cls", []).append(cls.ravel())
        for model in ("M1", "M2"):
            outk = runs[model]["outputs"][k]
            assert outk["time_day"] == tday
            m2_k = n2 * b2 * outk["c2_g_per_l"] * area
            dm2 = m2_k - m2_0
            eps = np.where(defined, dm2 / np.where(defined, m2_0, 1.0), np.nan)
            ratio = np.where(ratio_defined, np.abs(dm2) / np.where(ratio_defined, M_in, 1.0), np.nan)
            points.setdefault(f"eps_{model}", []).append(eps.ravel())
            points.setdefault(f"abs_dm2_over_M_in_{model}", []).append(ratio.ravel())
            mass0 = runs["M0"]["outputs"][k]["masses_kg"]["lower_kg"]
            massk = outk["masses_kg"]["lower_kg"]
            domain.append({"time_day": tday, "model": model,
                           "lower_mass_relative_error": (massk - mass0) / mass0,
                           "c2_well_relative_error": float((outk["c2_g_per_l"][well_j, well_i] - out0["c2_g_per_l"][well_j, well_i])
                                                           / out0["c2_g_per_l"][well_j, well_i]),
                           "lower_mass_M0_kg": mass0, "c2_well_M0_g_per_l": float(out0["c2_g_per_l"][well_j, well_i])})
            for ci, cname in enumerate("ABC"):
                for dname, dmask in (("all", np.ones_like(q, bool)), ("down", q > 0), ("up", q < 0)):
                    mask = (cls == ci) & dmask
                    s = class_stats(eps[mask], defined[mask], ratio[mask], ratio_defined[mask])
                    e = np.abs(eps[mask & defined])
                    s["share_abs_eps_ge_limit"] = float(np.mean(e >= limit)) if e.size else None
                    per_time.append({"time_day": tday, "model": model, "class": cname, "direction": dname, **s})
            bad = np.argwhere((cls == 0) & defined & (np.abs(np.nan_to_num(eps)) >= limit))
            for j, i in bad:
                violations.append({"time_day": tday, "model": model, "j": int(j), "i": int(i),
                                   "x_m": float(X[j, i]), "y_m": float(Y[j, i]), "Pe": float(num["Pe"][j, i]),
                                   "t_over_td": float(tt[j, i]), "qL_sign": int(np.sign(q[j, i])),
                                   "distance_to_well_m": float(dist[j, i]), "eps": float(eps[j, i]),
                                   "abs_dm2_over_M_in": float(ratio[j, i]) if ratio_defined[j, i] else None,
                                   "M0_lower_layer": horizontal_salt_share({**out0, "area_m2": area}, int(j), int(i))})
    pooled = []
    P = {k: np.concatenate(v) for k, v in points.items()}
    for model in ("M1", "M2"):
        eps = P[f"eps_{model}"]
        ratio = P[f"abs_dm2_over_M_in_{model}"]
        for ci, cname in enumerate("ABC"):
            for dname, dmask in (("all", np.ones_like(P["qL"], bool)), ("down", P["qL"] > 0), ("up", P["qL"] < 0)):
                mask = (P["cls"] == ci) & dmask
                s = class_stats(eps[mask], np.isfinite(eps[mask]), np.nan_to_num(ratio[mask]), np.isfinite(ratio[mask]))
                e = np.abs(eps[mask & np.isfinite(eps)])
                s["share_abs_eps_ge_limit"] = float(np.mean(e >= limit)) if e.size else None
                pooled.append({"model": model, "class": cname, "direction": dname, **s})
    balance = {m: {k: runs[m][k] for k in ("max_water_relative_residual", "max_salt_relative_residual",
                                           "max_water_cell_consistency_residual", "max_salt_relative_linear_residual",
                                           "steps_water_relative_residual_gt_1e-10", "steps_salt_relative_residual_gt_1e-10",
                                           "min_concentration_g_per_l", "steps", "M_final", "wall_time_s")}
               | {"M_initial": runs[m]["aquitard_M_rule"]["M_initial"]} for m in runs}
    return {"pooled_over_times": pooled, "per_time": per_time, "domain": domain, "direction": direction,
            "violations_class_A": violations, "balance": balance, "points": P}


def prediction_table(stats: list[dict[str, Any]], limit: float) -> list[dict[str, Any]]:
    rows = []
    for model in ("M1", "M2"):
        for d in ("all", "down", "up"):
            a = [s for s in stats if s["model"] == model and s["class"] == "A" and s["direction"] == d][0]
            c = [s for s in stats if s["model"] == model and s["class"] == "C" and s["direction"] == d][0]
            rows.append({"model": model, "direction": d, "A_points": a["points"], "A_defined": a["defined"],
                         "A_max_abs_eps": a["max_abs_eps"],
                         "A_rule_holds": (a["max_abs_eps"] < limit) if a["max_abs_eps"] is not None else None,
                         "C_points": c["points"], "C_share_abs_eps_ge_limit": c["share_abs_eps_ge_limit"]})
    return rows


def main_stage(settings: dict[str, Any], cache_dir: str | None, logger, pre: dict[str, Any]) -> dict[str, Any]:
    v = settings["aquitard_variants"]
    fks = pre["fK_used"]
    variants = {variant_key(b, fk, None): (b, fk, None) for b in v["bprime_m"] for fk in fks}
    a0 = v["alpha_zero_variant"]
    alpha_key = variant_key(a0["bprime_m"], pre["alpha_zero_fK_used"], a0["alphaprime_z_m"])
    variants[alpha_key] = (a0["bprime_m"], pre["alpha_zero_fK_used"], a0["alphaprime_z_m"])
    d = settings["discretisation_check"]
    share = {k: [r for r in x["rows"] if r["time_day"] == settings["precheck"]["decision_time_day"]][0]["share_columns"]["A"]
             for k, x in pre["variants_used"].items() if k.startswith(f"b{d['bprime_m']:g}_")}
    disc_base = max(share, key=lambda k: (share[k], k))
    b, fk, _ = variants[disc_base]
    base_cfg = variant_config(settings, b, fk)
    disc_cfg = variant_config(settings, b, fk, step_factor=float(d["step_factor"]),
                              M_min=int(d["M_factor"]) * auto_M(base_cfg))
    configs = {k: variant_config(settings, *p) for k, p in variants.items()}
    configs[f"{disc_base}_fine"] = disc_cfg
    jobs = [(k, m) for k in configs for m in settings["models"]]
    raw: dict[str, dict[str, Any]] = {k: {} for k in configs}
    with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
        futures = {(k, m): pool.submit(cached_call, cache_dir, f"t18_2d_{k}_{m}", run_columns, configs[k], m) for k, m in jobs}
        for (k, m), fut in futures.items():
            raw[k][m] = fut.result()
            r = raw[k][m]
            note(logger, f"{k} {m}: M {r['aquitard_M_rule']['M_initial']}->{r['M_final']}, steps {r['steps']}, "
                 f"water {r['max_water_relative_residual']:.2e}, salt {r['max_salt_relative_residual']:.2e} "
                 f"({r['wall_time_s']:.0f} s)")
    limit = float(settings["rule"]["error_limit"])
    results, points = {}, {}
    for k, cfg in configs.items():
        a = analyse(settings, cfg, raw[k])
        points[k] = a.pop("points")
        b_, fk_, al = (variants[k] if k in variants else variants[disc_base])
        f = cfg["transport"]["fields"]
        a["settings"] = {"bprime_m": b_, "fK": fk_, "Kprime_m_per_day": cfg["fields"]["Kprime_m_per_day"],
                         "alphaprime_z_m": f["alphaprime_z_m"], "Dprime_star_m2_per_day": f["Dprime_star_m2_per_day"],
                         "t_d_day": cfg["fields"]["bprime_m"] ** 2 / f["Dprime_star_m2_per_day"],
                         "t_end_over_t_d": settings["output_days"][-1] / (cfg["fields"]["bprime_m"] ** 2 / f["Dprime_star_m2_per_day"]),
                         "max_step_day": cfg["time"]["max_step_day"],
                         "first_step_day": cfg["time"]["step_schedule"]["first_step_day"],
                         "M_min": cfg["transport"]["aquitard"]["M_min"]}
        a["prediction"] = prediction_table(a["pooled_over_times"], limit)
        results[k] = a
    fine = results[f"{disc_base}_fine"]
    base = results[disc_base]
    disc = {"variant": disc_base, "fine": f"{disc_base}_fine", "rows": []}
    for model in ("M1", "M2"):
        for dname in ("all", "down", "up"):
            x = [s for s in base["pooled_over_times"] if s["model"] == model and s["class"] == "A" and s["direction"] == dname][0]
            y = [s for s in fine["pooled_over_times"] if s["model"] == model and s["class"] == "A" and s["direction"] == dname][0]
            change = None if x["max_abs_eps"] is None or y["max_abs_eps"] is None else 100.0 * (y["max_abs_eps"] - x["max_abs_eps"])
            disc["rows"].append({"model": model, "direction": dname, "A_points_base": x["points"], "A_points_fine": y["points"],
                                 "A_max_abs_eps_base": x["max_abs_eps"], "A_max_abs_eps_fine": y["max_abs_eps"],
                                 "change_percentage_points": change,
                                 "sensitive": None if change is None else abs(change) > float(d["sensitive_above_percentage_points"])})
    return {"variants": results, "discretisation": disc, "points": points, "raw_keys": {k: list(raw[k]) for k in raw},
            "cache_names": {f"{k}/{m}": f"t18_2d_{k}_{m}" for k, m in jobs}, "configs": configs}


# ------------------------------------------------------------------ repeat
def repeat_stage(settings: dict[str, Any], cache_dir: str, logger, result_path: Path) -> dict[str, Any]:
    import hashlib
    import json

    stored = json.loads(result_path.read_text(encoding="utf-8"))
    walls = {k: sum(v["balance"][m]["wall_time_s"] for m in v["balance"]) for k, v in stored["variants"].items()
             if not k.endswith("_fine")}
    key = min(walls, key=walls.get)
    cfgs = stored["configs_used"]
    out = {"variant": key, "wall_times_first_run_s": walls, "models": {}}
    for m in settings["models"]:
        name = f"t18_2d_{key}_{m}"
        digest = hashlib.sha256(json.dumps([name, (cfgs[key], m)], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        with (Path(cache_dir) / f"{name}_{digest}.pkl").open("rb") as stream:
            first = pickle.load(stream)
        started = time.perf_counter()
        second = run_columns(cfgs[key], m)
        compared, differing = 0, 0
        for a, b in zip(first["outputs"], second["outputs"]):
            for name_ in a:
                if isinstance(a[name_], np.ndarray):
                    compared += a[name_].size
                    differing += int(np.count_nonzero(a[name_] != b[name_]))
                elif isinstance(a[name_], dict):
                    for kk in a[name_]:
                        compared += 1
                        differing += int(a[name_][kk] != b[name_][kk])
                else:
                    compared += 1
                    differing += int(a[name_] != b[name_])
        out["models"][m] = {"values_compared": compared, "values_differing": differing, "bitwise_equal": differing == 0,
                            "wall_time_s": time.perf_counter() - started}
        note(logger, f"repeat {key} {m}: {compared} values, {differing} differ")
    return out


def write_csv(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["variant", "model", "class", "direction", "points", "defined", "max_abs_eps", "p95_abs_eps",
                    "share_abs_eps_ge_limit", "max_abs_dm2_over_M_in"])
        for k, v in result["variants"].items():
            for s in v["pooled_over_times"]:
                w.writerow([k, s["model"], s["class"], s["direction"], s["points"], s["defined"],
                            "" if s["max_abs_eps"] is None else repr(s["max_abs_eps"]),
                            "" if s["p95_abs_eps"] is None else repr(s["p95_abs_eps"]),
                            "" if s["share_abs_eps_ge_limit"] is None else repr(s["share_abs_eps_ge_limit"]),
                            "" if s["max_abs_dm2_over_M_in"] is None else repr(s["max_abs_dm2_over_M_in"])])


def main() -> None:
    parser = argparse.ArgumentParser(description="The T18 rule in the coupled 2D model.")
    parser.add_argument("--config", default="t18_2d_check.json")
    parser.add_argument("--stage", choices=("precheck", "main", "repeat"), required=True)
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    settings = load(args.config)
    pre_path = JSON_DIR / "t18_2d_check_precheck.json"
    main_path = JSON_DIR / "t18_2d_check.json"
    logger = logger_for(f"t18_2d_{args.stage}", LOG_DIR / f"t18_2d_check_{args.stage}.log")
    try:
        base = variant_config(settings, settings["aquitard_variants"]["bprime_m"][0], settings["aquitard_variants"]["fK"][0])
        if args.stage == "precheck":
            pre = precheck(settings, args.cache_dir, logger)
            save(pre_path, {"description": settings["description"], "settings": settings, **pre}, base, started)
            note(logger, f"written to {pre_path}")
        elif args.stage == "main":
            import json
            pre = json.loads(pre_path.read_text(encoding="utf-8"))
            res = main_stage(settings, args.cache_dir, logger, pre)
            points = res.pop("points")
            np.savez_compressed(JSON_DIR / "t18_2d_check_points.npz",
                                **{f"{k}__{name}": arr for k, p in points.items() for name, arr in p.items()})
            result = {"description": settings["description"], "settings": settings, "definitions": DEFINITIONS,
                      "precheck_file": "results/json/t18_2d_check_precheck.json",
                      "fK_used": pre["fK_used"], "fK_step_down_applied": pre["fK_step_down_applied"],
                      "variants": res["variants"], "discretisation": res["discretisation"],
                      "configs_used": res["configs"], "cache_names": res["cache_names"],
                      "points_file": "results/json/t18_2d_check_points.npz",
                      "M_in_unit_correction": "runs cached before 19.12.2026 stored the J+ integral divided by 1000 (g -> kg applied to kg/(m2 day)); multiplied back by 1000 in the analysis (inflow_kg); eps, classes and balances are not affected"}
            save(main_path, result, base, started)
            write_csv(ROOT / "results/csv" / "t18_2d_check_summary.csv", result)
            note(logger, f"written to {main_path}")
        else:
            if not args.cache_dir:
                raise SystemExit("--cache-dir is needed: the first run is read from the cache")
            rep = repeat_stage(settings, args.cache_dir, logger, main_path)
            save(JSON_DIR / "t18_2d_check_repeat.json", {"description": "repeat of the shortest variant without the cache", **rep},
                 base, started)
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
