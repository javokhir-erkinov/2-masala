"""T11b with the values of Sudicky, Gillham, Frind (1985).

Representation in ``aquisalt`` as in ``t11b_sudicky.py``:
- lower layer: sand half-thickness;
- aquitard: silt without advection;
- upper layer: near-zero water content, i.e. a no-flux boundary at the outer side of the silt.

Changes from ``t11b_sudicky.py``:
- parameters from the paper (``configs/t11b_sudicky_3a.json``);
- D'_z = D* (effective diffusion coefficient, tortuosity already included);
- alpha_L = 1e-3 m (1e-2 m as sensitivity);
- dx down to 0.0025 m; the share of the upwind numerical dispersion v dx / 2 is reported;
- tvd_van_leer comparison row;
- high velocity: 7-day pulse, by superposition C(t) = C_cont(t) - C_cont(t - 7 d).

The superposition is exact for the continuous problem, which is linear with constant
coefficients and starts from zero. The discrete model uses a uniform step that repeats
in every output interval, so the superposition is exact up to rounding for it too.

Concentration at x = 1 m: mean of the two cells next to the face at 1 m
(second-order interpolation).

Reference: Laplace solution with a flux (third-type) inlet and a finite silt layer
(``aquisalt.reference.fracture_matrix``), de Hoog with an Euler check.

Output: results/json/t11b_sudicky_3a.json, results/log/t11b_sudicky_3a.log.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.coupling import run_coupled
from aquisalt.params import validate_config
from aquisalt.reference import fracture_matrix, laplace

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, observed_orders, save

DAY = 86400.0


def physical(config: dict[str, Any], alpha_L: float | None = None) -> dict[str, float]:
    lab = config["laboratory"]
    dstar = lab["effective_diffusion_m2_per_s"] * DAY
    return {
        "b2": 0.5 * lab["sand_layer_thickness_m"],
        "B": lab["silt_layer_thickness_m"],
        "n2": lab["sand_porosity"],
        "n_silt": lab["silt_porosity"],
        "alpha_L": lab["sand_alpha_L_m"] if alpha_L is None else alpha_L,
        "Dstar": dstar,
        "Dm": dstar,
        "K_sand": lab["K_sand_m_per_s"] * DAY,
        "C0": lab["chloride_g_per_l"],
    }


def output_days(case: dict[str, Any]) -> list[float]:
    count = int(round(case["end_day"] / case["output_step_day"]))
    return [round(k * case["output_step_day"], 10) for k in range(1, count + 1)]


def model_config(config, case, dx: float, tau_factor: float, alpha_L: float, advection: str = "upwind"):
    p = physical(config, alpha_L)
    rep = config["representation"]
    length = rep["numerical_length_m"]
    v = case["v_m_per_day"]
    darcy = p["n2"] * v
    head_drop = darcy * length / p["K_sand"]
    base = rep["base_head_m"]
    nx = int(round(length / dx))
    centres = (np.arange(nx) + 0.5) * dx
    width = rep["width_m"]
    no_flow = {"type": "no_flow"}
    c = {
        "name": f"{config['name']}_{case['name']}_dx{dx}_tau{tau_factor}_aL{alpha_L}_{advection}",
        "domain": {"length_x_m": length, "length_y_m": width, "dx_m": dx, "dy_m": width},
        "fields": {
            "K1_m_per_day": rep["upper_K1_m_per_day"],
            "Sy": rep["upper_Sy"],
            "z1_m": base - rep["upper_saturated_thickness_m"],
            "zs_m": base + 10.0,
            "Kprime_m_per_day": rep["Kprime_m_per_day"],
            "bprime_m": p["B"],
            "T2_m2_per_day": p["K_sand"] * p["b2"],
            "S2": 0.0,
        },
        "initial": {"h_m": base, "H_m": [list(base + head_drop * (1.0 - centres / length))]},
        "boundaries": {
            "upper": {side: no_flow for side in ("west", "east", "south", "north")},
            "lower": {
                "west": {"type": "dirichlet", "head_m": base + head_drop},
                "east": {"type": "dirichlet", "head_m": base},
                "south": no_flow,
                "north": no_flow,
            },
        },
        "forcing": {
            "recharge_m_per_day": 0.0,
            "evaporation": {"E0_m_per_day": 0.0, "delta_critical_m": 1.0, "nu": 1.0},
            "wells": [],
        },
        "time": {
            "output_days": output_days(case),
            "max_step_day": case["max_step_day"] * tau_factor,
            "max_picard_iterations": 100,
        },
        "transport": {
            "fields": {
                "n1": rep["upper_n1"],
                "n2": p["n2"],
                "b2_m": p["b2"],
                "nprime": p["n_silt"],
                "alpha_L1_m": 0.0,
                "alpha_T1_m": 0.0,
                "alpha_L2_m": p["alpha_L"],
                "alpha_T2_m": 0.0,
                "Dstar1_m2_per_day": 0.0,
                "Dstar2_m2_per_day": p["Dstar"],
                "alphaprime_z_m": 0.0,
                "Dprime_star_m2_per_day": p["Dm"],
                "H_reference_m": base,
            },
            "initial": {"c1_g_per_l": 0.0, "c2_g_per_l": 0.0, "cprime_g_per_l": 0.0},
            "recharge_concentration_g_per_l": 0.0,
            "boundary_inflow_concentration_g_per_l": {"upper": 0.0, "lower": p["C0"]},
            "injection_concentration_g_per_l": 0.0,
            "aquitard": {"M_min": rep["aquitard_M_min"]},
            "t_min_report_days": rep["t_min_report_days"],
            "advection": advection,
            "dispersion_tensor": "diagonal",
            "aquitard_scheme": rep["aquitard_scheme"],
        },
    }
    validate_config(c)
    return c


def pulse(times: list[float], values: np.ndarray, width: float) -> np.ndarray:
    """C(t) - C(t - width) on an output grid that contains every t - width > 0."""
    index = {round(t, 10): k for k, t in enumerate(times)}
    shifted = np.array([values[index[round(t - width, 10)]] if t - width > 1e-12 else 0.0 for t in times])
    return values - shifted


def run_case(config, case, dx, tau_factor, alpha_L, advection="upwind") -> dict[str, Any]:
    c = model_config(config, case, dx, tau_factor, alpha_L, advection)
    started = time.perf_counter()
    result = run_coupled(c)
    x = config["observation_x_m"]
    k = int(round(x / dx))  # face index: cells k-1 and k touch the face at x
    times = [o["time_day"] for o in result["outputs"]]
    values = np.array([0.5 * (np.asarray(o["c2_g_per_l"])[0, k - 1] + np.asarray(o["c2_g_per_l"])[0, k]) for o in result["outputs"]])
    if case["input"] == "pulse":
        values = pulse(times, values, case["pulse_day"])
    steps = result["steps"]
    p = physical(config, alpha_L)
    v = case["v_m_per_day"]
    D = p["alpha_L"] * v + p["Dstar"]
    return {
        "dx_m": dx,
        "tau_factor": tau_factor,
        "alpha_L_m": alpha_L,
        "advection": advection,
        "times_day": times,
        "C_over_C0": (values / p["C0"]).tolist(),
        "steps": len(steps),
        "dt_values_day": sorted({round(s["dt_day"], 12) for s in steps})[:6],
        "aquitard_M_rule": result["aquitard_M_rule"],
        "max_salt_relative_residual_to_total_mass": max(s["salt_balance"]["relative_residual_to_total_mass"] for s in steps),
        "min_concentration_g_per_l": min(s["min_concentration_g_per_l"] for s in steps),
        "physical_dispersion_m2_per_day": D,
        "upwind_numerical_dispersion_m2_per_day": v * dx / 2.0,
        "numerical_to_physical_dispersion": (v * dx / 2.0) / D if advection == "upwind" else None,
        "wall_time_s": time.perf_counter() - started,
    }


def reference(config, case, times, alpha_L, B=None, inlet="flux", method="dehoog") -> np.ndarray:
    p = physical(config, alpha_L)
    v = case["v_m_per_day"]
    D = p["alpha_L"] * v + p["Dstar"]
    lap = config["laplace"]
    B = p["B"] if B is None else B
    x = config["observation_x_m"]
    F = lambda s: fracture_matrix.transform(s, np.array([x]), v, D, p["n2"], p["b2"], p["n_silt"], p["Dm"], B, p["C0"], inlet)  # noqa: E731
    terms = lap["dehoog_terms"] if method == "dehoog" else lap["euler_terms"]
    values = laplace.invert(F, times, method, terms=terms)[:, 0]
    if case["input"] == "pulse":
        values = pulse(times, values, case["pulse_day"])
    return values / p["C0"]


def arrival(times, values, threshold) -> float | None:
    for k, value in enumerate(values):
        if value >= threshold:
            if k == 0:
                return float(times[0])
            t0, t1, v0, v1 = times[k - 1], times[k], values[k - 1], values[k]
            return float(t0 + (threshold - v0) * (t1 - t0) / (v1 - v0))
    return None


def features(config, case, times, values) -> dict[str, Any]:
    values = np.asarray(values)
    out = {f"first_arrival_day_at_{t}": arrival(times, values, t) for t in config["first_arrival_thresholds_C_over_C0"]}
    if case["input"] == "continuous":
        k = times.index(case["end_day"])
        out["C_over_C0_at_end"] = float(values[k])
    else:
        k = int(np.argmax(values))
        out["peak_C_over_C0"] = float(values[k])
        out["time_of_peak_day"] = float(times[k])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="T11b with the Sudicky et al. (1985) values.")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t11b_sudicky_3a.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t11b_sudicky_3a.log")
    args = parser.parse_args()
    started = time.perf_counter()
    config = load("t11b_sudicky_3a.json")
    logger = logger_for("t11b_3a", args.log)
    try:
        lab = config["laboratory"]
        aL = lab["sand_alpha_L_m"]
        fine = config["fine"]
        cases = []
        for case in config["cases"]:
            times = output_days(case)
            ref = reference(config, case, times, aL)
            ref_euler = reference(config, case, times, aL, method="euler")

            def compare(run):
                err = np.asarray(run["C_over_C0"]) - ref
                run["signed_err"] = err.tolist()
                run["max_abs_err"] = float(np.max(np.abs(err)))
                note(logger, f"T11b-3a {case['name']} dx={run['dx_m']} tau={run['tau_factor']} aL={run['alpha_L_m']} {run['advection']}: "
                     f"err {run['max_abs_err']:.3e}, num/phys dispersion {run['numerical_to_physical_dispersion']} ({run['wall_time_s']:.0f} s)")
                return run

            dx_rows = [compare(run_case(config, case, dx, fine["tau_factor"], aL)) for dx in config["dx_family_m"]]
            tau_rows = [compare(run_case(config, case, fine["dx_m"], f, aL)) for f in config["tau_factor_family"]]
            for rows in (dx_rows, tau_rows):
                for r, o in zip(rows, observed_orders([r["max_abs_err"] for r in rows])):
                    r["order_vs_reference"] = o
            tvd = compare(run_case(config, case, fine["dx_m"], fine["tau_factor"], aL, "tvd_van_leer")) if config["comparison_tvd"] else None
            # Sensitivity alpha_L = 1e-2 m.
            aL2 = lab["sand_alpha_L_sensitivity_m"]
            ref2 = reference(config, case, times, aL2)
            run2 = run_case(config, case, fine["dx_m"], fine["tau_factor"], aL2)
            run2["max_abs_err"] = float(np.max(np.abs(np.asarray(run2["C_over_C0"]) - ref2)))
            # Finite against infinite silt (reference).
            infinite = reference(config, case, times, aL, B=math.inf)
            dirichlet = reference(config, case, times, aL, inlet="dirichlet")
            diff = ref - infinite
            k_end = times.index(case["end_day"])
            fine_run = dx_rows[-1]
            cases.append(
                {
                    "name": case["name"],
                    "v_m_per_day": case["v_m_per_day"],
                    "input": case["input"],
                    "times_day": times,
                    "reference_C_over_C0": ref.tolist(),
                    "dehoog_minus_euler_max_abs": float(np.max(np.abs(ref - ref_euler))),
                    "dx_family": dx_rows,
                    "tau_family": tau_rows,
                    "tvd_comparison": tvd,
                    "alpha_L_sensitivity": {
                        "alpha_L_m": aL2,
                        "reference_C_over_C0": ref2.tolist(),
                        "model": run2,
                        "reference_features": features(config, case, times, ref2),
                        "model_features": features(config, case, times, run2["C_over_C0"]),
                    },
                    "finite_minus_infinite_silt": {
                        "max_abs": float(np.max(np.abs(diff))),
                        "time_of_max_day": float(times[int(np.argmax(np.abs(diff)))]),
                        "at_end_abs": float(diff[k_end]),
                        "at_end_relative_to_infinite": float(diff[k_end] / infinite[k_end]) if infinite[k_end] > 0 else None,
                        "end_day": case["end_day"],
                    },
                    "flux_minus_dirichlet_inlet_max_abs": float(np.max(np.abs(ref - dirichlet))),
                    "reference_features": features(config, case, times, ref),
                    "model_features_fine": features(config, case, times, fine_run["C_over_C0"]),
                    "measured_from_text": config["measured_values_from_text"][f"{case['name']}_velocity"],
                }
            )
            note(logger, f"T11b-3a {case['name']}: reference {cases[-1]['reference_features']}, model {cases[-1]['model_features_fine']}, "
                 f"finite-infinite at end {cases[-1]['finite_minus_infinite_silt']}")
        save(
            args.json,
            {
                "description": "T11b with Sudicky et al. (1985) values; C/C0 at x = 1 m; errors are model - reference (C/C0)",
                "physical_parameters": physical(config),
                "cases": cases,
            },
            config,
            started,
        )
        note(logger, f"T11b-3a written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
