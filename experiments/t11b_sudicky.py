"""T11b: sand layer between silt layers (Sudicky, Gillham, Frind 1985 laboratory conditions).

Representation in ``aquisalt`` (configuration only, no code change), using symmetry:
  lower layer  = sand half-thickness (b2 = 0.015 m), steady flow with the given velocity;
  aquitard     = silt (b' = 0.085 m), qL ~ 0 (K' = 1e-12 m/day), D'_z = tortuosity D*;
  upper layer  = near-zero water content W1 = Sy (h - z1) = 1e-9 m and no horizontal
                 transport, i.e. a no-flux boundary at the outer side of the silt.
Inlet: advective inflow with c = C0 through the west boundary (aquisalt has no
dispersive flux through external boundaries), so the reference uses the third-type
inlet v C - D C' = v C0; the first-type (Dirichlet) value is reported as well.

Reference: Laplace solution with a finite silt layer (Sudicky and Frind 1982 form;
``aquisalt.reference.fracture_matrix``), de Hoog with an Euler check.

Output: results/json/t11b_sudicky.json, results/log/t11b_sudicky.log.
"""

from __future__ import annotations

import argparse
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


def physical(config: dict[str, Any]) -> dict[str, float]:
    lab, ng = config["laboratory"], config["assumed_values"]
    dstar = ng["chloride_Dstar_m2_per_s"] * DAY
    return {
        "b2": 0.5 * lab["sand_layer_thickness_m"],
        "B": lab["silt_layer_thickness_m"],
        "n2": ng["sand_porosity"],
        "n_silt": lab["silt_porosity"],
        "alpha_L": ng["sand_alpha_L_m"],
        "Dstar": dstar,
        "Dm": ng["silt_tortuosity"] * dstar,
        "K_sand": lab["K_sand_m_per_s"] * DAY,
        "C0": lab["chloride_g_per_l"],
    }


def model_config(config: dict[str, Any], case: dict[str, Any], dx: float, tau_factor: float) -> dict[str, Any]:
    p = physical(config)
    rep = config["representation"]
    length = rep["numerical_length_m"]
    v = case["v_m_per_day"]
    darcy = p["n2"] * v
    head_drop = darcy * length / p["K_sand"]  # q b2 = K b2 dH / L
    base = rep["base_head_m"]
    nx = int(round(length / dx))
    centres = (np.arange(nx) + 0.5) * dx
    width = rep["width_m"]
    no_flow = {"type": "no_flow"}
    c = {
        "name": f"{config['name']}_v{v}_dx{dx}_tau{tau_factor}",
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
            "output_days": case["output_days"],
            "max_step_day": case["max_step_day"] * tau_factor,
            "max_picard_iterations": 100,
            "step_schedule": {"type": "geometric", "first_step_day": case["first_step_day"] * tau_factor, "growth_ratio": 1.2},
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
            "aquitard": {"M_min": rep["aquitard_M"]},
            "advection": "upwind",
            "dispersion_tensor": "diagonal",
            "aquitard_scheme": rep["aquitard_scheme"],
        },
    }
    validate_config(c)
    return c


def observation_index(x: float, dx: float) -> int:
    """Cell whose centre is the nearest one at or below x."""
    return int(math.floor(x / dx - 0.5 + 1e-9))


def reference(config, case, x: float, times, B: float, inlet: str) -> np.ndarray:
    p = physical(config)
    v = case["v_m_per_day"]
    D = p["alpha_L"] * v + p["Dstar"]
    lap = config["laplace"]
    F = lambda s: fracture_matrix.transform(  # noqa: E731
        s, np.array([x]), v, D, p["n2"], p["b2"], p["n_silt"], p["Dm"], B, p["C0"], inlet
    )
    return laplace.invert(F, times, "dehoog", terms=lap["dehoog_terms"])[:, 0], laplace.invert(
        F, times, "euler", terms=lap["euler_terms"]
    )[:, 0]


def run_case(config, case, dx, tau_factor) -> dict[str, Any]:
    c = model_config(config, case, dx, tau_factor)
    started = time.perf_counter()
    result = run_coupled(c)
    k = observation_index(config["observation_x_m"], dx)
    x = (k + 0.5) * dx
    values = np.array([np.asarray(o["c2_g_per_l"])[0, k] for o in result["outputs"]])
    upper = np.array([np.asarray(o["c1_g_per_l"]).max() for o in result["outputs"]])
    steps = result["steps"]
    return {
        "dx_m": dx,
        "tau_factor": tau_factor,
        "x_m": x,
        "c2_g_per_l": values,
        "max_upper_c1_g_per_l": upper,
        "steps": len(steps),
        "max_salt_relative_residual_to_total_mass": max(
            s["salt_balance"]["relative_residual_to_total_mass"] for s in steps
        ),
        "min_concentration_g_per_l": min(s["min_concentration_g_per_l"] for s in steps),
        "max_concentration_g_per_l": max(s["max_concentration_g_per_l"] for s in steps),
        "aquitard_max_peclet_prime": result["aquitard_max_peclet_prime"],
        "wall_time_s": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T11b: Sudicky laboratory conditions in aquisalt.")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t11b_sudicky.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t11b_sudicky.log")
    args = parser.parse_args()
    started = time.perf_counter()
    config = load("t11b_sudicky.json")
    logger = logger_for("t11b", args.log)
    try:
        p = physical(config)
        C0 = p["C0"]
        cases = []
        for case in config["cases"]:
            times = case["output_days"]
            v = case["v_m_per_day"]

            def compare(run):
                ref, _ = reference(config, case, run["x_m"], times, p["B"], "flux")
                err = (run["c2_g_per_l"] - ref) / C0
                return {**run, "reference_c2_g_per_l": ref, "signed_err_over_C0": err, "max_abs_err_over_C0": float(np.max(np.abs(err)))}

            fine = config["fine"]
            dx_rows = [compare(run_case(config, case, dx, fine["tau_factor"])) for dx in config["dx_family_m"]]
            tau_rows = [compare(run_case(config, case, fine["dx_m"], f)) for f in config["tau_factor_family"]]
            for rows in (dx_rows, tau_rows):
                for r, o in zip(rows, observed_orders([r["max_abs_err_over_C0"] for r in rows])):
                    r["order_vs_reference"] = o
                for r in rows:
                    note(logger, f"T11b v={v} dx={r['dx_m']} tau_factor={r['tau_factor']}: err {r['max_abs_err_over_C0']:.3e} ({r['wall_time_s']:.1f} s)")
            x = config["observation_x_m"]
            dense = sorted(set(times) | set(np.geomspace(times[0], times[-1], 40).tolist()))
            finite, finite_euler = reference(config, case, x, dense, p["B"], "flux")
            infinite, _ = reference(config, case, x, dense, math.inf, "flux")
            dirichlet, _ = reference(config, case, x, dense, p["B"], "dirichlet")
            difference = (finite - infinite) / C0
            k = int(np.argmax(np.abs(difference)))
            relative = np.where(infinite > 1e-3 * C0, (finite - infinite) / np.where(infinite > 0, infinite, 1.0), 0.0)
            cases.append(
                {
                    "v_m_per_day": v,
                    "D_m2_per_day": p["alpha_L"] * v + p["Dstar"],
                    "output_days": times,
                    "dx_family": dx_rows,
                    "tau_family": tau_rows,
                    "reference_x_m": x,
                    "reference_times_day": dense,
                    "reference_finite_silt_C_over_C0": (finite / C0).tolist(),
                    "reference_infinite_silt_C_over_C0": (infinite / C0).tolist(),
                    "reference_dirichlet_inlet_C_over_C0": (dirichlet / C0).tolist(),
                    "dehoog_minus_euler_max_abs_over_C0": float(np.max(np.abs(finite - finite_euler)) / C0),
                    "finite_minus_infinite_max_abs_over_C0": float(np.abs(difference[k])),
                    "finite_minus_infinite_signed_at_max": float(difference[k]),
                    "time_of_max_difference_day": dense[k],
                    "finite_minus_infinite_max_relative_where_C_inf_gt_1e-3": float(np.max(np.abs(relative))),
                    "flux_minus_dirichlet_inlet_max_abs_over_C0": float(np.max(np.abs(finite - dirichlet)) / C0),
                }
            )
            note(
                logger,
                f"T11b v={v}: finite-infinite silt max {cases[-1]['finite_minus_infinite_max_abs_over_C0']:.4f} C0 at "
                f"{cases[-1]['time_of_max_difference_day']:.3g} d",
            )
        save(
            args.json,
            {
                "description": "T11b; c2 at the cell centre nearest to 1 m from below; errors are (numerical - reference) / C0",
                "physical_parameters": p,
                "cases": cases,
            },
            config,
            started,
        )
        note(logger, f"T11b written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
