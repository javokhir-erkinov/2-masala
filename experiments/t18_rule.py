"""T18: practical rule from the T6 error map.

1. Contours |error| = 1% and 5% of the lower-layer salt mass (T6) and the rule
   "Pe' < a and t/t_d > b gives |error| < e": for every b of the t/t_d grid, a(b) is the
   largest Pe' of the grid such that the error stays below e for all Pe' <= a and
   t/t_d >= b, for both signs of q_L. Two versions: base R, Phi and all nine R, Phi.
   The sentence uses the frontier point with the largest rectangle in log coordinates.
2. Rowe and Booker (1985) Figure 13 recomputation as Pe', t/t_d
   points with c_B,max(v_a)/c_B,max(0) - 1.
3. Field points (Hendry and Wassenaar 1999, Johnson 1989) from the values in the configuration,
   in the two readings of D_e; formulas in the JSON.
4. Self-checks: small Pe', 26.11 prototype (Pe' = 0.1, t = t_d: M1 vs M2 vs M2a),
   constant concentration c = 2 for M3 in the coupled model.

Output: results/json/t18_rule.json, results/figures/t18_rule[_en].png/.pdf,
results/csv/t18_rule[_en].csv.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.reduced import column_problem, run_reduced

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t5_reduced_models import model_config


def read_json(name: str) -> dict[str, Any]:
    with (JSON_DIR / name).open(encoding="utf-8") as stream:
        return json.load(stream)


def errors_of(t6: dict[str, Any], model: str) -> np.ndarray:
    return np.array(json.loads(json.dumps(t6["errors"][model]).replace("null", "NaN")), dtype=float)


def frontier(ok: np.ndarray, peclet: np.ndarray, times: np.ndarray) -> list[dict[str, float]]:
    """ok has shape (..., t, Pe); returns [(b, a)] with all ok for t >= b and Pe <= a."""
    good = np.all(ok.reshape((-1,) + ok.shape[-2:]), axis=0)  # (t, Pe)
    points = []
    for ti in range(times.size):
        block = good[ti:, :]
        a_index = -1
        for pi in range(peclet.size):
            if np.all(block[:, : pi + 1]):
                a_index = pi
            else:
                break
        if a_index >= 0:
            points.append({"t_over_td_from": float(times[ti]), "Pe_prime_up_to": float(peclet[a_index])})
    return points


def best(points: list[dict[str, float]], peclet: np.ndarray, times: np.ndarray) -> dict[str, float] | None:
    if not points:
        return None
    span = lambda p: (math.log10(p["Pe_prime_up_to"]) - math.log10(peclet[0]) + 1 / 6) * (
        math.log10(times[-1]) - math.log10(p["t_over_td_from"]) + 4 / 39
    )
    return max(points, key=span)


def rule_tables(t6: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    peclet = np.asarray(t6["peclet"])
    times = np.asarray(t6["t_over_td"])
    base = t6["base_indices"]
    tables = {}
    for model in settings["rule_models"]:
        err = np.abs(errors_of(t6, model))
        entry = {}
        for threshold in settings["thresholds"]:
            ok = np.nan_to_num(err, nan=np.inf) <= threshold
            for scope, data in (("base_R_Phi", ok[:, base[0], base[1]]), ("all_R_Phi", ok)):
                points = frontier(data, peclet, times)
                entry[f"{threshold:g}_{scope}"] = {"frontier": points, "chosen": best(points, peclet, times)}
        tables[model] = entry
    return tables


def rowe_booker_points(settings: dict[str, Any]) -> dict[str, Any]:
    fig = read_json("t2_rowe_booker_fig13.json")
    rb = settings["rowe_booker"]
    td = rb["H_m"] ** 2 / rb["D_m2_per_year"]
    rows = []
    for curve in fig["curves"]:
        for row in curve["rows"]:
            if row["va_m_per_year"] == 0 or row["t_max_year"] is None:
                continue
            rows.append(
                {
                    "Hf_m": curve["Hf_m"],
                    "vb_m_per_year": curve["vb_m_per_year"],
                    "va_m_per_year": row["va_m_per_year"],
                    "Pe_prime": row["peclet_prime"],
                    "t_max_over_td": row["t_max_year"] / td,
                    "ratio_minus_1": row["ratio_to_va0"] - 1.0,
                    "continuity_violated": row["continuity_violated"],
                }
            )
    return {"t_d_year": td, "definitions": {"Pe_prime": rb["peclet_definition"], "t_d": rb["t_d_definition"]}, "points": rows,
            "rowe_booker_point": rb["rowe_booker_point"]}


def field_points(settings: dict[str, Any]) -> dict[str, Any]:
    """Field points in the accepted reading; the other readings go to ``rejected_readings``.

    Accepted (reading A, pore velocity): the sources write dC/dt = D d2C/dz2 - V dC/dz with
    D = D_e (+ alpha V) and V the mean pore (linear) velocity, so D_e = D'_z and q_L = n V:
        Pe' = q_L b' / (n D'_z) = V b' / D_e,   t / t_d = t D_e / b'^2.
    """
    field = settings["field_points"]
    year = field["seconds_per_year"]
    out: dict[str, Any] = {
        "source_status": field["source_status"],
        "accepted_reading": field["accepted_reading"],
        "formulas": {"Pe_prime": "Pe' = V b' / D_e (V pore velocity, D_e = D'_z)", "t_over_td": "t / t_d = t D_e / b'^2"},
        "points": [],
        "rejected_readings": {"reasons": field["rejected_reasons"], "points": []},
    }
    for key, source in field["sources"].items():
        for De_s in source["De_m2_per_s"]:
            De = De_s * year
            for V in source["V_pore_m_per_year"]:
                for t in source["t_year"]:
                    base = {"source": source["label"], "key": key, "V_pore_m_per_year": V, "n": source["n"],
                            "bprime_m": source["bprime_m"], "De_m2_per_s": De_s, "De_m2_per_year": De, "t_year": t,
                            "De_is_central": De_s == source["De_central_m2_per_s"]}
                    td = source["bprime_m"] ** 2 / De
                    out["points"].append({**base, "reading": "A_pore", "Pe_prime": V * source["bprime_m"] / De,
                                          "t_d_year": td, "t_over_td": t / td})
                    # Rejected readings, kept with their values for the record.
                    n = source["n"]
                    for reading, q in (("B_pore", n * V), ("A_darcy", V), ("B_darcy", V)):
                        if reading.startswith("A"):
                            pe, tdr = q * source["bprime_m"] / (n * De), td
                        else:
                            pe, tdr = q * source["bprime_m"] / De, n * source["bprime_m"] ** 2 / De
                        out["rejected_readings"]["points"].append({**base, "reading": reading, "q_m_per_year": q,
                                                                   "Pe_prime": pe, "t_d_year": tdr, "t_over_td": t / tdr})
    return out


def interpolate_error(t6: dict[str, Any], model: str, sign: int, pe: float, tt: float) -> float | None:
    peclet = np.log10(np.asarray(t6["peclet"]))
    times = np.log10(np.asarray(t6["t_over_td"]))
    x, y = math.log10(pe), math.log10(tt)
    if not (peclet[0] <= x <= peclet[-1] and times[0] <= y <= times[-1]):
        return None
    base = t6["base_indices"]
    err = errors_of(t6, model)[sign, base[0], base[1]]
    i = min(np.searchsorted(peclet, x) , peclet.size - 1)
    j = min(np.searchsorted(times, y), times.size - 1)
    i0, j0 = max(i - 1, 0), max(j - 1, 0)
    wx = 0.0 if i == i0 else (x - peclet[i0]) / (peclet[i] - peclet[i0])
    wy = 0.0 if j == j0 else (y - times[j0]) / (times[j] - times[j0])
    value = (1 - wx) * (1 - wy) * err[j0, i0] + wx * (1 - wy) * err[j0, i] + (1 - wx) * wy * err[j, i0] + wx * wy * err[j, i]
    return None if not np.isfinite(value) else float(value)


def self_checks(t6: dict[str, Any], settings: dict[str, Any], logger) -> dict[str, Any]:
    checks = settings["self_checks"]
    times = np.asarray(t6["t_over_td"])
    # 1. small Pe', long times.
    small = {}
    index = checks["small_peclet"]["Pe_prime_index"]
    late = times >= checks["small_peclet"]["t_over_td_from"]
    for model in ("M1", "M2", "M2a"):
        err = errors_of(t6, model)[..., index]  # (sign, R, Phi, t)
        small[model] = {
            "Pe_prime": float(t6["peclet"][index]),
            "max_abs_error_for_t_over_td_ge": float(np.nanmax(np.abs(err[..., late]))),
            "abs_error_at_t_over_td_max": float(np.nanmax(np.abs(err[..., -1]))),
            "abs_error_at_t_over_td_1e-3": float(np.nanmax(np.abs(err[..., 0]))),
        }
    # 2. 26.11 prototype: direct column runs at Pe' = 0.1, t = t_d.
    prototype = checks["prototype_26_11"]
    aquitard = load("t6_error_map.json")["aquitard"]
    nprime, bprime, dstar = aquitard["nprime"], aquitard["bprime_m"], aquitard["Dprime_star_m2_per_day"]
    td = bprime**2 / dstar
    rows = []
    for sign in t6["qL_signs"]:
        for R in t6["R_values"]:
            for Phi in t6["Phi_values"]:
                qL = np.array([sign * prototype["Pe_prime"] * nprime * dstar / bprime])
                water = np.array([nprime * bprime / R])
                through = Phi * water / td
                times_out = np.array([1e-3, prototype["t_over_td"]]) * td
                masses = {
                    m: column_problem(m, qL, nprime, bprime, dstar, water, through, times_out, prototype["substeps"], prototype["M"])[
                        "lower_mass_g_per_m2"
                    ][-1, 0]
                    for m in ("M0", "M1", "M2", "M2a")
                }
                rows.append({"qL_sign": sign, "R": R, "Phi": Phi,
                             **{f"error_{m}": float(masses[m] / masses["M0"] - 1.0) for m in ("M1", "M2", "M2a")},
                             "storage_part_M2a_minus_M0": float(masses["M2a"] / masses["M0"] - 1.0),
                             "advection_part_M2_minus_M2a_relative_to_M0": float((masses["M2"] - masses["M2a"]) / masses["M0"])})
    note(logger, f"T18 prototype rows: {len(rows)}")
    # 3. constant concentration in the coupled model (base grid).
    constant = checks["constant_concentration"]
    config = model_config(load(constant["config"]))
    c = float(constant["c_g_per_l"])
    salt = config["transport"]
    salt["initial"] = {"c1_g_per_l": c, "c2_g_per_l": c, "cprime_g_per_l": c}
    salt["recharge_concentration_g_per_l"] = c
    salt["injection_concentration_g_per_l"] = c
    salt["boundary_inflow_concentration_g_per_l"] = {"upper": c, "lower": c}
    config["forcing"]["evaporation"]["E0_m_per_day"] = 0.0
    config["time"]["output_days"] = [constant["end_day"]]
    salt["t_min_report_days"] = constant["end_day"]
    constant_rows = {}
    for model in constant["models"]:
        run = run_reduced(copy.deepcopy(config), model)
        final = run["outputs"][-1]
        constant_rows[model] = {
            "max_abs_c1_minus_c": float(np.max(np.abs(final["c1_g_per_l"] - c))),
            "max_abs_c2_minus_c": float(np.max(np.abs(final["c2_g_per_l"] - c))),
            "min_c2": float(np.min(final["c2_g_per_l"])),
            "max_c1": float(np.max(final["c1_g_per_l"])),
            "max_abs_J_bottom": float(np.max(np.abs(final["J_bottom_g_per_m2_day"]))),
            "max_abs_qL_m_per_day": float(np.max(np.abs(final["qL_m_per_day"]))),
            "cumulative_residual_kg": final["cumulative"]["residual_kg"],
        }
        note(logger, f"T18 constant c={c} {model}: {constant_rows[model]}")
    return {
        "small_peclet": small,
        "prototype_26_11": {"settings": prototype, "rows": rows},
        "constant_concentration": {"settings": constant, "evaporation": "E0 = 0 (evaporation removes water only and raises c1 in every model)", "rows": constant_rows},
    }


def figure(result: dict[str, Any], t6: dict[str, Any], lang: str, sources: list[Path] | None = None,
           eps_check: dict[str, Any] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(ROOT / "tools"))
    import q1_style as U

    L = {
        "en": {"x": "$Pe'$", "y": "$t/t_d$", "down": "downward ($q_L>0$)", "up": "upward ($q_L<0$)",
               "rb": "Rowe–Booker (1985), Fig. 13 parameters", "hw": "Hendry–Wassenaar 1999",
               "jo": "Johnson 1989, central $D_e$", "jo_open": "Johnson 1989, $D_e$ range end",
               "edge": " ($t/t_d<10^{-3}$, at axis edge)", "rule": "rule (5%)",
               "e1": "$|\\varepsilon|$ = 1%", "e5": "$|\\varepsilon|$ = 5%", "e0": "$\\varepsilon=0$ (sign change)",
               "und": "$\\varepsilon$ undefined: $m_2<0.01\\,n_2b_2c_1$ in M0"},
    }[lang]
    peclet = np.asarray(t6["peclet"])
    times = np.asarray(t6["t_over_td"])
    base = t6["base_indices"]
    U.apply_style()
    fig, grid = plt.subplots(2, 2, figsize=(165 * U.MM, 4.8), sharex=True, sharey=True)
    rows = []
    halo = [pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()]
    clipped = []
    for c, model in enumerate(("M2", "M1")):
        for r, sign in enumerate((0, 1)):
            ax = grid[r, c]
            signed_err = errors_of(t6, model)[sign, base[0], base[1]]
            err = np.abs(signed_err)
            # contours of the signed error (|eps| contours break into fragments where eps changes sign)
            signed = np.clip(np.nan_to_num(signed_err, nan=10.0), -1.0, 10.0)
            undefined = (np.asarray(eps_check["map"]["undefined_mask_base_R_Phi"]["down" if sign == 0 else "up"], dtype=bool)
                         if eps_check is not None else np.zeros(signed.shape, bool))
            signed = np.ma.masked_where(undefined, signed)
            if undefined.any():
                ax.contourf(peclet, times, undefined.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
            sets = []
            for level, k, fmt in ((0.01, 0, "1%"), (0.05, 1, "5%")):
                cl = ax.contour(peclet, times, signed, levels=[-level, level], colors=U.OKABE_ITO[5 * k],
                                linestyles=U.LINESTYLES[k], linewidths=1.0)
                cl.set_path_effects(halo)
                sets.append((cl, {-level: "−" + fmt, level: "+" + fmt}, 0.25 if k == 0 else 0.6))
            zero = []
            if np.nanmin(signed) < 0.0 < np.nanmax(signed):
                c0 = ax.contour(peclet, times, signed, levels=[0.0], colors=U.OKABE_ITO[0],
                                linestyles=U.LINESTYLES[2], linewidths=1.0)
                c0.set_path_effects(halo)
                zero = [c0]
            chosen = result["rules"][model]["0.05_all_R_Phi"]["chosen"]
            if chosen:
                ax.fill_between([peclet[0], chosen["Pe_prime_up_to"]], chosen["t_over_td_from"], times[-1], color=U.OKABE_ITO[3], alpha=0.18, lw=0, label=L["rule"])
            for p in result["rowe_booker"]["points"]:
                if not p["continuity_violated"]:
                    ax.plot(p["Pe_prime"], p["t_max_over_td"], ls="none", marker=U.MARKERS3[0], ms=2.5, mfc="none", mec=U.GREY, mew=0.5)
            for p in result["field_points"]["points"]:
                marker = U.MARKERS3[1] if p["source"].startswith("Hendry") else U.MARKERS3[2]
                filled = p["De_is_central"]
                tt = min(max(p["t_over_td"], times[0]), times[-1])
                if tt != p["t_over_td"]:
                    marker = "v" if p["t_over_td"] < times[0] else "^"  # outside the map: drawn at the edge, pointing out
                if tt != p["t_over_td"] and r == 0 and c == 0:
                    clipped.append({"source": p["source"], "Pe_prime": p["Pe_prime"], "t_over_td": p["t_over_td"],
                                    "drawn_at_t_over_td": tt})
                ax.plot(p["Pe_prime"], tt, ls="none", marker=marker, ms=3, mfc=U.OKABE_ITO[4] if filled else "white", mec=U.OKABE_ITO[4], mew=0.6, clip_on=False)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(peclet[0], peclet[-1])
            ax.set_ylim(times[0], times[-1])
            # one label per level on its own computed contour line, away from eps = 0 and from other labels
            placed: list[tuple[float, float]] = []
            for cl, fmt, target in sets:
                U.contour_labels_placed(ax, cl, fmt, target, avoid=zero, placed=placed)
            ax.set_title(f"{model}, {L['down'] if sign == 0 else L['up']}", fontsize=7.5)
            if r == 1:
                ax.set_xlabel(L["x"])
            if c == 0:
                ax.set_ylabel(L["y"])
            U.panel_letter(ax, "abcd"[2 * r + c] + ")")
            for ti, t in enumerate(times):
                for pi, p in enumerate(peclet):
                    rows.append([model, "down" if sign == 0 else "up", repr(p), repr(t), "" if not np.isfinite(err[ti, pi]) else repr(err[ti, pi])])
    handles = [
        plt.Line2D([], [], ls="none", marker=U.MARKERS3[0], mfc="none", mec=U.GREY, label=L["rb"]),
        plt.Line2D([], [], ls="none", marker=U.MARKERS3[1], mfc=U.OKABE_ITO[4], mec=U.OKABE_ITO[4], label=L["hw"]),
    ]
    johnson = [p for p in result["field_points"]["points"] if not p["source"].startswith("Hendry")]
    inside = [p for p in johnson if times[0] <= p["t_over_td"] <= times[-1]]
    # filled marker: central D_e of the source; open marker: end of the D_e range given by the source
    edge = len(inside) == 0 and len(johnson) > 0
    jmark = "v" if edge else U.MARKERS3[2]
    if any(p["De_is_central"] for p in johnson):
        handles.append(plt.Line2D([], [], ls="none", marker=jmark, mfc=U.OKABE_ITO[4], mec=U.OKABE_ITO[4],
                                  label=L["jo"] + (L["edge"] if edge else "")))
    if any(not p["De_is_central"] for p in johnson):
        handles.append(plt.Line2D([], [], ls="none", marker=jmark, mfc="white", mec=U.OKABE_ITO[4],
                                  label=L["jo_open"] + (L["edge"] if edge else "")))
    assert edge or not any(times[0] > p["t_over_td"] for p in johnson), "Johnson points partly outside: legend"
    handles += [
        plt.Rectangle((0, 0), 1, 1, color=U.OKABE_ITO[3], alpha=0.18, label=L["rule"]),
        plt.Line2D([], [], color=U.OKABE_ITO[0], ls=U.LINESTYLES[0], lw=1.0, label=L["e1"]),
        plt.Line2D([], [], color=U.OKABE_ITO[5], ls=U.LINESTYLES[1], lw=1.0, label=L["e5"]),
        plt.Line2D([], [], color=U.OKABE_ITO[0], ls=U.LINESTYLES[2], lw=1.0, label=L["e0"]),
    ]
    if eps_check is not None:
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=U.TEXT, hatch="////", lw=0.5,
                                     label=L["und"]))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    suffix = "_en"
    out = ROOT / "results" / "figures" / f"t18_rule{suffix}.png"
    numbers = {
        "rule_5pct_all_R_Phi": {m: result["rules"][m]["0.05_all_R_Phi"]["chosen"] for m in ("M1", "M2")},
        "field_points_total": len(result["field_points"]["points"]),
        "field_points_outside_t_axis_drawn_at_edge": clipped,
        "rowe_booker_points_drawn": sum(1 for p in result["rowe_booker"]["points"] if not p["continuity_violated"]),
        # error of the reduced models at the field points inside the map (base R, Phi, downward flow)
        "field_points_min_abs_error_base_down": {
            m: min((abs(p[f"{m}_error_base_down"]) for p in result["field_points"]["points"]
                    if p.get(f"{m}_error_base_down") is not None), default=None) for m in ("M1", "M2")},
        "field_points_inside_map": sum(1 for p in result["field_points"]["points"] if p.get("inside_map")),
        "field_points_reading": sorted({p["reading"] for p in result["field_points"]["points"]}),
    }
    if eps_check is not None:
        fp = eps_check["field_points"]
        numbers["eps_check"] = {
            "undefined_threshold": "m2_M0 < 0.01 n2 b2 c1 (t6_eps_check.json)",
            "field_points_eps_defined": sum(1 for p in fp if p["eps_defined"]),
            "field_points_m2_M0_over_M_in_range": [min(p["m2_M0_over_M_in"] for p in fp), max(p["m2_M0_over_M_in"] for p in fp)],
            "field_points_abs_dm2_over_M_in": {m: [min(p[m]["abs_dm2_over_M_in_M0"] for p in fp),
                                                   max(p[m]["abs_dm2_over_M_in_M0"] for p in fp)] for m in ("M1", "M2")},
            "hendry_abs_dm2_over_M_in": {m: [min(p[m]["abs_dm2_over_M_in_M0"] for p in fp if p["source"].startswith("Hendry")),
                                             max(p[m]["abs_dm2_over_M_in_M0"] for p in fp if p["source"].startswith("Hendry"))]
                                         for m in ("M1", "M2")},
        }
    U.save_figure(fig, str(out), sources=sources, key_numbers=numbers, script="experiments/t18_rule.py --figure-only")
    plt.close(fig)
    path = ROOT / "results/csv" / f"t18_rule{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "qL_direction", "Pe_prime", "t_over_td", "abs_relative_error_lower_mass"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="T18: practical rule.")
    parser.add_argument("--config", default="t18_rule.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t18_rule.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t18_rule.log")
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--figure-only", action="store_true", help="redraw the figures from the existing JSON, no computation")
    args = parser.parse_args()
    if args.figure_only:
        data = json.loads(args.json.read_text(encoding="utf-8"))
        t6 = read_json("t6_error_map.json")
        check_path = JSON_DIR / "t6_eps_check.json"
        check = json.loads(check_path.read_text(encoding="utf-8")) if check_path.exists() else None
        for lang in ("en",):
            figure(data, t6, lang, [args.json, JSON_DIR / "t6_error_map.json"] + ([check_path] if check else []), check)
        return
    started = time.perf_counter()
    logger = logger_for("t18", args.log)
    try:
        settings = load(args.config)
        t6 = read_json("t6_error_map.json")
        rules = rule_tables(t6, settings)
        for model, entry in rules.items():
            note(logger, f"T18 {model}: " + "; ".join(f"{k}: {v['chosen']}" for k, v in entry.items()))
        field = field_points(settings)
        for point in field["points"]:
            point["M2_error_base_down"] = interpolate_error(t6, "M2", 0, point["Pe_prime"], point["t_over_td"])
            point["M1_error_base_down"] = interpolate_error(t6, "M1", 0, point["Pe_prime"], point["t_over_td"])
            point["inside_map"] = point["M2_error_base_down"] is not None
        rb = rowe_booker_points(settings)
        for point in rb["points"]:
            point["M1_error_base_down"] = interpolate_error(t6, "M1", 0, point["Pe_prime"], point["t_max_over_td"])
        result = {
            "description": settings["description"],
            "t6_metadata_git_commit": t6["metadata"].get("git_commit"),
            "rule_definition": "for every b of the t/t_d grid, a(b) = largest grid Pe' with |error| <= e for all Pe' <= a, "
            "t/t_d >= b and both signs of q_L (base R, Phi or all nine R, Phi); chosen = frontier point with the largest "
            "rectangle in log10 coordinates",
            "rules": rules,
            "rowe_booker": rb,
            "field_points": field,
            "self_checks": self_checks(t6, settings, logger),
        }
        save(args.json, result, settings, started)
        note(logger, f"written to {args.json}")
        if not args.no_figure:
            data = read_json(args.json.name) if args.json.parent == JSON_DIR else json.loads(args.json.read_text(encoding="utf-8"))
            for lang in ("en",):
                figure(data, t6, lang, [args.json, JSON_DIR / "t6_error_map.json"])
            note(logger, "figures written")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
