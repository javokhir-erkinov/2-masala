"""T2: finite clay layer, finite-mass source and mixed base aquifer (Rowe and Booker 1985 type).

Reference: Laplace solution (``aquisalt.reference.rowe_booker``), de Hoog with an
Euler and a Talbot check. Numerical: the ``aquisalt`` aquitard column
(``column_operator``, ``condense``) between two well-mixed pools: upper pool
W1 = H_f, lower pool W2 = n_b h with the outflow v_b h c_B / L.

Output: results/json/t2_rowe_booker.json, results/log/t2_rowe_booker.log.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erfc

from aquisalt.aquitard_column import column_operator, condense
from aquisalt.reference import laplace
from aquisalt.reference.rowe_booker import RoweBookerParameters, profile_transform, transform

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, observed_orders, save, step_sequence


def parameters(config: dict[str, Any], va: float, **override: Any) -> RoweBookerParameters:
    p = {k: v for k, v in config["parameters"].items() if k != "note"}
    p.update(override)
    hf = p["Hf_m"]
    return RoweBookerParameters(
        H_m=float(p["H_m"]),
        n=float(p["n"]),
        D_m2_per_year=float(p["D_m2_per_year"]),
        va_m_per_year=float(va),
        Hf_m=math.inf if hf == "inf" else float(hf),
        c0=float(p["c0"]),
        nb=float(p["nb"]),
        h_m=float(p["h_m"]),
        L_m=float(p["L_m"]),
        vb_m_per_year=float(p["vb_m_per_year"]),
    )


def peclet(p: RoweBookerParameters) -> float:
    return p.va_m_per_year * p.H_m / (p.n * p.D_m2_per_year)


# ------------------------------------------------------------------ reference
def reference_peak(p: RoweBookerParameters, config: dict[str, Any]) -> dict[str, Any]:
    lap = config["laplace"]
    search = config["peak_search"]
    F = lambda s: transform(s, p)  # noqa: E731
    cb = lambda t: float(laplace.dehoog(F, t, terms=lap["dehoog_terms"])[1])  # noqa: E731
    grid = np.geomspace(search["first_year"], search["last_year"], int(search["points"]))
    values = np.array([cb(t) for t in grid])
    i = int(np.argmax(values))
    if i == 0 or i == grid.size - 1:
        raise RuntimeError("c_B peak is at the edge of the search interval")
    found = minimize_scalar(
        lambda t: -cb(t), bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": search["xatol_year"]}
    )
    t_max = float(found.x)
    c_max = -float(found.fun)
    euler = float(laplace.euler(F, t_max, terms=lap["euler_terms"])[1])
    talbot = float(laplace.talbot(F, t_max, terms=lap["talbot_terms"])[1])
    return {
        "t_max_year": t_max,
        "cB_max_over_c0": c_max / p.c0,
        "cB_max_euler_minus_dehoog": euler - c_max,
        "cB_max_talbot_minus_dehoog": talbot - c_max,
    }


def reference_series(p: RoweBookerParameters, times, config) -> dict[str, Any]:
    lap = config["laplace"]
    F = lambda s: transform(s, p)  # noqa: E731
    primary = laplace.invert(F, times, "dehoog", terms=lap["dehoog_terms"])
    euler = laplace.invert(F, times, "euler", terms=lap["euler_terms"])
    talbot = laplace.invert(F, times, "talbot", terms=lap["talbot_terms"])
    return {
        "values": primary,
        "dehoog_minus_euler_max_abs": float(np.max(np.abs(primary - euler))),
        "dehoog_minus_talbot_max_abs": float(np.max(np.abs(primary - talbot))),
    }


# ------------------------------------------------------------------ numerical
def run_numerical(
    p: RoweBookerParameters,
    steps: list[tuple[float, float, bool]],
    M: int,
    scheme: str,
    keep_profile: bool = False,
) -> dict[str, Any]:
    one = np.ones(1)
    qL = p.va_m_per_year * one
    args = (qL, p.n * one, p.H_m * one, 0.0 * one, p.D_m2_per_year * one, int(M))
    profile = np.zeros((1, int(M)))
    c_top, c_bottom = p.c0, 0.0
    outflow = p.vb_m_per_year * p.h_m / p.L_m
    lower_capacity = p.nb * p.h_m
    operators: dict[float, Any] = {}
    outputs = []
    series_t = []
    series_cb = []
    for dt, t, is_output in steps:
        op = operators.get(dt)
        if op is None:
            op = column_operator(*args, dt, scheme)
            operators[dt] = op
        cond = condense(op, profile)
        if math.isinf(p.Hf_m):
            top_new = p.c0
            bottom_new = (
                lower_capacity / dt * c_bottom + cond.bottom_constant[0] + cond.bottom_c1[0] * top_new
            ) / (lower_capacity / dt - cond.bottom_c2[0] + outflow)
        else:
            a11 = p.Hf_m / dt + cond.top_c1[0]
            a12 = cond.top_c2[0]
            a21 = -cond.bottom_c1[0]
            a22 = lower_capacity / dt - cond.bottom_c2[0] + outflow
            r1 = p.Hf_m / dt * c_top - cond.top_constant[0]
            r2 = lower_capacity / dt * c_bottom + cond.bottom_constant[0]
            det = a11 * a22 - a12 * a21
            top_new = (r1 * a22 - a12 * r2) / det
            bottom_new = (a11 * r2 - a21 * r1) / det
        profile = cond.a * top_new + cond.b * bottom_new + cond.g
        c_top, c_bottom = float(top_new), float(bottom_new)
        series_t.append(t)
        series_cb.append(c_bottom)
        if is_output:
            outputs.append(
                {"t_year": t, "cT": c_top, "cB": c_bottom, **({"profile": profile[0].copy()} if keep_profile else {})}
            )
    k = int(np.argmax(series_cb))
    return {
        "outputs": outputs,
        "cB_max_over_steps": series_cb[k] / p.c0,
        "t_at_cB_max_over_steps_year": series_t[k],
        "min_concentration": float(min(min(series_cb), min(o["cT"] for o in outputs))),
    }


def _steps(config, times, refinement):
    s = config["numerical"]["time_steps"]
    return step_sequence(times, s["first_step_year"], s["growth_ratio"], s["max_step_year"], refinement)


def compare(run: dict[str, Any], reference: np.ndarray, peak: dict[str, Any], scale: float) -> dict[str, Any]:
    cT = np.array([o["cT"] for o in run["outputs"]])
    cB = np.array([o["cB"] for o in run["outputs"]])
    errT = cT - reference[:, 0]
    errB = cB - reference[:, 1]
    return {
        "cT_max_abs_err_over_c0": float(np.max(np.abs(errT))) / scale,
        "cB_max_abs_err_over_c0": float(np.max(np.abs(errB))) / scale,
        "cB_max_rel_err_to_reference_cB_max": float(np.max(np.abs(errB))) / (peak["cB_max_over_c0"] * scale),
        "cB_signed_err_over_c0": (errB / scale).tolist(),
        "cB_max_over_steps_rel_err": run["cB_max_over_steps"] / peak["cB_max_over_c0"] - 1.0,
        "t_at_cB_max_over_steps_year": run["t_at_cB_max_over_steps_year"],
        "min_concentration": run["min_concentration"],
    }


def add_orders(rows: list[dict[str, Any]], runs: list[dict[str, Any]]) -> None:
    errors = [r["cB_max_abs_err_over_c0"] for r in rows]
    for r, o in zip(rows, observed_orders(errors)):
        r["cB_order_vs_reference"] = o
    diffs = [None] + [
        float(max(abs(x["cB"] - y["cB"]) for x, y in zip(a["outputs"], b["outputs"])))
        for a, b in zip(runs[:-1], runs[1:])
    ]
    succ = [None] + observed_orders(diffs[1:])
    for r, d, o in zip(rows, diffs, succ):
        r["cB_max_change_from_previous"] = d
        r["cB_order_successive"] = o


def erf_limit(config: dict[str, Any], logger) -> dict[str, Any]:
    e = config["erf_limit"]
    p = parameters(config, e["va_m_per_year"], vb_m_per_year=e["vb_m_per_year"], Hf_m=e["Hf_m"])
    z = np.asarray(e["z_m"], dtype=float)
    times = e["output_years"]
    lap = config["laplace"]
    ref = laplace.invert(lambda s: profile_transform(s, z, p), times, "dehoog", terms=lap["dehoog_terms"])
    ref_euler = laplace.invert(lambda s: profile_transform(s, z, p), times, "euler", terms=lap["euler_terms"])
    exact = np.array([p.c0 * erfc(z / (2.0 * math.sqrt(p.D_m2_per_year * t))) for t in times])
    num = e["numerical"]
    steps = step_sequence(times, num["first_step_year"], num["growth_ratio"], num["max_step_year"])
    M = int(num["M"])
    centres = (np.arange(M) + 0.5) * p.H_m / M
    mask = centres <= e["z_max_numerical_m"]
    schemes = {}
    for scheme in config["numerical"]["schemes"]:
        run = run_numerical(p, steps, M, scheme, keep_profile=True)
        diff = [
            float(
                np.max(
                    np.abs(
                        o["profile"][mask]
                        - p.c0 * erfc(centres[mask] / (2.0 * math.sqrt(p.D_m2_per_year * o["t_year"])))
                    )
                )
            )
            for o in run["outputs"]
        ]
        schemes[scheme] = diff
    note(logger, f"T2 erf limit: reference - erfc max {np.max(np.abs(ref - exact)):.3e}")
    return {
        "times_year": times,
        "z_m": z.tolist(),
        "reference_profile": ref.tolist(),
        "erfc_profile": exact.tolist(),
        "reference_minus_erfc_max_abs": float(np.max(np.abs(ref - exact))),
        "dehoog_minus_euler_max_abs": float(np.max(np.abs(ref - ref_euler))),
        "numerical_M": M,
        "numerical_minus_erfc_max_abs_by_time": schemes,
        "numerical_note": "max over sublayer centres with z <= z_max_numerical_m",
    }


def steady_cB(p: RoweBookerParameters) -> float:
    """Steady c_B for a constant source (H_f -> inf): v_a (c0 e^P - c_B) / (e^P - 1) = k c_B,
    k = v_b h / L, P = v_a H / (n D); for v_a = 0: c_B = c0 / (1 + k H / (n D))."""
    k = p.vb_m_per_year * p.h_m / p.L_m
    if p.va_m_per_year == 0.0:
        return p.c0 / (1.0 + k * p.H_m / (p.n * p.D_m2_per_year))
    P = peclet(p)
    # Divided by e^P: c_B = v_a c0 / (v_a e^-P + k (1 - e^-P)).
    return p.va_m_per_year * p.c0 / (p.va_m_per_year * math.exp(-P) - k * math.expm1(-P))


def continuity_limit(p: RoweBookerParameters) -> float:
    """Largest v_a for which the base can carry the water entering from the clay.

    Water entering the base from the clay over the length L (per unit width): v_a L.
    Water leaving the base (the model's outflow term v_b h c_B / L per unit area,
    i.e. v_b h per unit width): v_b h. The upstream inflow v_b h - v_a L must be
    nonnegative, so v_a <= v_b h / L."""
    return p.vb_m_per_year * p.h_m / p.L_m


def figure13(config: dict[str, Any], logger) -> dict[str, Any]:
    """Rowe and Booker (1985), Figure 13 family: c_B,max against v_a for H_f and v_b."""
    fig = config["figure13"]
    va_values = [float(v) for v in np.geomspace(fig["va_first_m_per_year"], fig["va_last_m_per_year"], int(fig["va_points"]))]
    search = dict(config["peak_search"])
    search.update(fig.get("peak_search", {}))
    local = dict(config)
    local["peak_search"] = search
    curves = []
    for hf in fig["Hf_m"]:
        for vb in fig["vb_m_per_year"]:
            rows = []
            for va in [0.0] + va_values:
                p = parameters(local, va, Hf_m=hf, vb_m_per_year=vb)
                limit = continuity_limit(p)
                if p.Hf_m == math.inf:
                    c_steady = steady_cB(p)
                    F = lambda s, p=p: transform(s, p)  # noqa: E731
                    late = float(laplace.dehoog(F, fig["steady_check_year"], terms=config["laplace"]["dehoog_terms"])[1])
                    peak = {
                        "t_max_year": None,
                        "cB_max_over_c0": c_steady / p.c0,
                        "note": "constant source: c_B rises monotonically to the steady value (no peak)",
                        "steady_check_cB_over_c0_at_year": [fig["steady_check_year"], late / p.c0],
                    }
                else:
                    peak = reference_peak(p, local)
                rows.append(
                    {
                        "va_m_per_year": va,
                        "peclet_prime": peclet(p),
                        "continuity_limit_va_m_per_year": limit,
                        "continuity_violated": va > limit,
                        **peak,
                    }
                )
            base = rows[0]["cB_max_over_c0"]
            for r in rows:
                r["ratio_to_va0"] = r["cB_max_over_c0"] / base
            curves.append({"Hf_m": hf, "vb_m_per_year": vb, "rows": rows})
            note(
                logger,
                f"T2 fig13 Hf={hf} vb={vb}: ratio at va=1e-3 "
                f"{[round(r['ratio_to_va0'], 4) for r in rows if abs(r['va_m_per_year'] - 1e-3) < 1e-12]}, "
                f"continuity limit {rows[0]['continuity_limit_va_m_per_year']}",
            )
    # Points of the check table (H_f = 1 m, v_b = 1 m/yr).
    p3 = [
        {
            "va_m_per_year": va,
            "continuity_limit_va_m_per_year": continuity_limit(parameters(config, va)),
            "continuity_violated": va > continuity_limit(parameters(config, va)),
        }
        for va in config["va_values_m_per_year"]
    ]
    return {
        "description": "Rowe and Booker (1985) Figure 13 family; reference (Laplace) only",
        "conditions": fig["conditions"],
        "va_grid_m_per_year": va_values,
        "curves": curves,
        "rowe_booker_points_continuity": p3,
        "continuity_definition": continuity_limit.__doc__,
        "steady_definition": steady_cB.__doc__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T2: Rowe-Booker type reference and aquisalt column.")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--figure13", action="store_true", help="only the Figure 13 family")
    args = parser.parse_args()
    stem = "t2_rowe_booker_fig13" if args.figure13 else "t2_rowe_booker"
    args.json = args.json or JSON_DIR / f"{stem}.json"
    args.log = args.log or LOG_DIR / f"{stem}.log"
    started = time.perf_counter()
    config = load("t2_rowe_booker.json")
    if args.figure13:
        logger = logger_for("t2_fig13", args.log)
        try:
            result = figure13(config, logger)
            save(args.json, result, config, started)
            note(logger, f"T2 figure 13 written to {args.json}")
        finally:
            close_logger(logger)
        return
    logger = logger_for("t2", args.log)
    try:
        settings = config["numerical"]
        fine = settings["fine"]
        cases = []
        peaks = {}
        for va in config["va_values_m_per_year"]:
            p = parameters(config, va)
            peak = reference_peak(p, config)
            peaks[va] = peak
            times = sorted(set(config["output_years"]) | {peak["t_max_year"]})
            ref = reference_series(p, times, config)
            note(
                logger,
                f"T2 va={va}: Pe'={peclet(p):.3g} t_max={peak['t_max_year']:.4f} yr "
                f"cB_max/c0={peak['cB_max_over_c0']:.6f}; de Hoog - Euler {ref['dehoog_minus_euler_max_abs']:.2e}",
            )
            M_family: dict[str, list] = {}
            for scheme in settings["schemes"]:
                rows, runs = [], []
                for M in settings["M_family"]:
                    run = run_numerical(p, _steps(config, times, fine["refinement"]), M, scheme)
                    rows.append({"scheme": scheme, "M": M, "refinement": fine["refinement"], **compare(run, ref["values"], peak, p.c0)})
                    runs.append(run)
                    note(logger, f"  M={M} {scheme}: cB err {rows[-1]['cB_max_abs_err_over_c0']:.3e}")
                add_orders(rows, runs)
                M_family[scheme] = rows
            rows, runs = [], []
            for r in settings["refinement_family"]:
                run = run_numerical(p, _steps(config, times, r), fine["M"], settings["default_scheme"])
                rows.append({"scheme": settings["default_scheme"], "M": fine["M"], "refinement": r, **compare(run, ref["values"], peak, p.c0)})
                runs.append(run)
                note(logger, f"  refinement={r}: cB err {rows[-1]['cB_max_abs_err_over_c0']:.3e}")
            add_orders(rows, runs)
            cases.append(
                {
                    "va_m_per_year": va,
                    "peclet_prime": peclet(p),
                    "times_year": times,
                    "reference": {
                        "cT_over_c0": (ref["values"][:, 0] / p.c0).tolist(),
                        "cB_over_c0": (ref["values"][:, 1] / p.c0).tolist(),
                        "dehoog_minus_euler_max_abs": ref["dehoog_minus_euler_max_abs"],
                        "dehoog_minus_talbot_max_abs": ref["dehoog_minus_talbot_max_abs"],
                        **peak,
                    },
                    "M_family": M_family,
                    "tau_family": rows,
                }
            )
        base = peaks[0.0]["cB_max_over_c0"]
        ratios = [
            {
                "va_m_per_year": va,
                "peclet_prime": peclet(parameters(config, va)),
                "cB_max_over_c0": peaks[va]["cB_max_over_c0"],
                "t_max_year": peaks[va]["t_max_year"],
                "ratio_to_va0": peaks[va]["cB_max_over_c0"] / base,
            }
            for va in config["va_values_m_per_year"]
        ]
        check = settings["finest_check"]
        p = parameters(config, check["va_m_per_year"])
        peak = peaks[check["va_m_per_year"]]
        times = sorted(set(config["output_years"]) | {peak["t_max_year"]})
        ref = reference_series(p, times, config)
        run = run_numerical(p, _steps(config, times, check["refinement"]), check["M"], settings["default_scheme"])
        finest = {**check, "scheme": settings["default_scheme"], **compare(run, ref["values"], peak, p.c0)}
        note(logger, f"T2 finest check: cB err {finest['cB_max_abs_err_over_c0']:.3e}")
        result = {
            "description": "T2 Rowe-Booker type; errors are numerical minus reference, divided by c0",
            "peak_table": ratios,
            "cases": cases,
            "finest_check": finest,
            "erf_limit": erf_limit(config, logger),
            "error_definitions": {
                "cB_max_abs_err_over_c0": "max over output times of |cB_num - cB_ref| / c0",
                "cB_max_over_steps_rel_err": "(max over all steps of cB_num) / cB_max_ref - 1",
                "cB_order_vs_reference": "log2(e_coarse / e_fine), consecutive family members",
                "cB_order_successive": "log2(d_prev / d), d = max_t |cB_h - cB_2h| (three grids)",
            },
        }
        save(args.json, result, config, started)
        note(logger, f"T2 written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
