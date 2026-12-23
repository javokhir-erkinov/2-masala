"""Reduced aquitard salt-exchange models. The main solver does not import this file.

Models (same water solution, grid, time steps and M as the full model):

M0        full model: aquitard salt storage, advection and dispersion (package scheme).
M1        no advection in the aquitard salt equation (q_L = 0 there; the water equation keeps
          q_L). The dispersion product n'D'_z = alpha'_z |q_L| + n'D'* is kept, storage kept.
          Exchange with the aquifers is J+ and J- of the column only, so the aquifers also
          receive no advective salt with the leakage.
M2        no aquitard salt storage; quasi-steady diffusive flux J = n'D'_z (c1 - c2) / b',
          the same on both sides.
M2a       diagnostic only: no storage, but the steady advective-dispersive
          flux of the column (exponential links with tau = infinity; exact steady flux
          J = q_L (c1 e^Pe' - c2) / (e^Pe' - 1)). M2 - M2a isolates the advection part of
          the M2 error, M2a - M0 the storage part.
M3_equal  EUREKA 2026 form, upper -k1 (c1 - c2), lower +k2 (c1 - c2), k1 = k2 = n'D'_z / b'
          (numerically identical to M2).
M3_double the same with k2 = 2 k1 (mass is not conserved).

For M2, M2a and M3 the aquitard holds no salt: its mass is reported as 0 and c' is
only a diagnostic profile (linear for M2/M3, steady for M2a).
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import splu

from .aquitard_column import (
    Condensation,
    column_operator,
    condense,
    dispersion_product,
    interface_fluxes,
    refine_profiles,
    required_sublayers,
)
from .coupling import water_consistency
from .flow import FlowModel
from .salt_balance import salt_balance
from .transport import TransportModel, initial_sublayer_rule

FloatArray = NDArray[np.float64]

REDUCED_MODELS = ("M0", "M1", "M2", "M2a", "M3_equal", "M3_double")
NO_STORAGE = ("M2", "M2a", "M3_equal", "M3_double")
M3_RATIO = {"M3_equal": 1.0, "M3_double": 2.0}

DEFINITIONS = {
    "Pe_prime": "Pe' = |q_L| b' / (n' D'_z), n' D'_z = alpha'_z |q_L| + n' D'*",
    "t_d": "t_d = b'^2 / D'_z for n' c'_t + q_L c'_zeta = (n' D'_z c'_zeta)_zeta",
    "M2_flux": "J+ = J- = n' D'_z (c1 - c2) / b'",
    "M3_flux": "upper: -k1 (c1 - c2), lower: +k2 (c1 - c2); k1 = n' D'_z / b', k2 = k1 or 2 k1",
    "J_minus_split": "advective part q_L c'(b') = q_L c2 (c' = c2 at zeta = b'); "
    "dispersive-diffusive part -n' D'_z dc'/dzeta at zeta = b' = J- - q_L c2",
}


def _check(model: str) -> None:
    if model not in REDUCED_MODELS:
        raise ValueError(f"model must be one of {REDUCED_MODELS}")


def _linear_profile(rows: int, sublayers: int) -> tuple[FloatArray, FloatArray]:
    fraction = (np.arange(sublayers) + 0.5) / sublayers
    return (
        np.repeat((1.0 - fraction)[None, :], rows, axis=0),
        np.repeat(fraction[None, :], rows, axis=0),
    )


def exchange(
    model: str,
    qL: FloatArray,
    nprime: FloatArray,
    bprime: FloatArray,
    alpha_z: FloatArray,
    dstar: FloatArray,
    sublayers: int,
    dt_day: float,
    previous: FloatArray,
    scheme: str,
):
    """Condensation (c' = a c1 + b c2 + g, J+ and J- linear in c1, c2) of one model.

    Returns (condensation, flux function (c1, c2, c') -> (J+, J-))."""
    _check(model)
    if model in ("M0", "M1", "M2a"):
        if model == "M1":
            product = dispersion_product(qL, nprime, alpha_z, dstar)
            zero = np.zeros_like(qL)
            operator = column_operator(zero, nprime, bprime, zero, product / nprime, sublayers, dt_day, scheme)
        else:
            step = math.inf if model == "M2a" else dt_day
            operator = column_operator(qL, nprime, bprime, alpha_z, dstar, sublayers, step, scheme)
        condensation = condense(operator, previous)
        return condensation, lambda c1, c2, profiles: interface_fluxes(operator, c1, c2, profiles)
    k1 = dispersion_product(qL, nprime, alpha_z, dstar) / bprime
    k2 = M3_RATIO.get(model, 1.0) * k1
    a, b = _linear_profile(qL.size, sublayers)
    zero = np.zeros_like(k1)
    condensation = Condensation(
        a=a,
        b=b,
        g=np.zeros_like(a),
        top_c1=k1,
        top_c2=-k1,
        top_constant=zero,
        bottom_c1=k2,
        bottom_c2=-k2,
        bottom_constant=zero,
    )
    return condensation, lambda c1, c2, profiles: (k1 * (c1 - c2), k2 * (c1 - c2))


class ReducedTransportModel(TransportModel):
    """TransportModel with the aquitard exchange of one reduced model."""

    def __init__(
        self, config: dict[str, Any], grid, model: str = "M0", logger: logging.Logger | None = None
    ) -> None:
        _check(model)
        self.model = model
        super().__init__(config, grid, logger=logger)
        if model != "M0" and self.advection != "upwind":
            raise ValueError("reduced models use upwind horizon advection (as the T3 scenario)")

    def masses(self, h: FloatArray, H: FloatArray) -> dict[str, float]:
        result = super().masses(h, H)
        if self.model in NO_STORAGE:
            result["aquitard_kg"] = 0.0
        return result

    def advance(self, step: dict[str, Any], return_system: bool = False) -> dict[str, Any]:
        if self.model == "M0":
            return super().advance(step, return_system=return_system)
        grid = self.grid
        size = grid.size
        qL = step["fluxes"]["qL_m_per_day"].ravel()
        required, peclet = required_sublayers(
            qL, self.nprime.ravel(), self.bprime.ravel(), self.alpha_z.ravel(),
            self.dprime_star.ravel(), self.minimum_sublayers,
        )
        self.max_peclet = max(self.max_peclet, peclet)
        self.max_peclet_term = max(self.max_peclet_term, int(math.ceil(peclet / 4.0)))
        if required > self.sublayers:
            new_count = self.sublayers * (-(-required // self.sublayers))
            self.cprime = refine_profiles(self.cprime, new_count)
            self.sublayers = new_count
        masses_old = self.masses(step["old_h"], step["old_H"])
        condensation, fluxes = exchange(
            self.model, qL, self.nprime.ravel(), self.bprime.ravel(), self.alpha_z.ravel(),
            self.dprime_star.ravel(), self.sublayers, float(step["dt_day"]), self.cprime,
            self.aquitard_scheme,
        )
        matrix, rhs, details = self.assemble(step, condensation)
        factor_lu = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A")
        solution = self._refined_solve(factor_lu, matrix, rhs)
        relative_residual = float(np.linalg.norm(matrix @ solution - rhs) / max(np.linalg.norm(rhs), 1e-300))
        c1, c2 = solution[:size], solution[size:]
        cprime = condensation.a * c1[:, None] + condensation.b * c2[:, None] + condensation.g
        top, bottom = fluxes(c1, c2, cprime)
        self.c1 = c1.reshape(grid.shape).copy()
        self.c2 = c2.reshape(grid.shape).copy()
        self.cprime = cprime
        masses_new = self.masses(step["h"], step["H"])
        balance = salt_balance(
            masses_old, masses_new, step, c1, c2, self.c_R, self.c_Q, self.c_boundary, self.boundary_cells,
            area_m2=grid.area_m2, J_top=top, J_bottom=bottom,
        )
        everything = np.concatenate((c1, c2, cprime.ravel()))
        return {
            "time_day": float(step["time_day"]),
            "dt_day": float(step["dt_day"]),
            "sublayers": int(self.sublayers),
            "max_peclet_prime": float(peclet),
            "tvd_iterations": 0,
            "relative_linear_residual": relative_residual,
            "min_concentration_g_per_l": float(np.min(everything)),
            "max_concentration_g_per_l": float(np.max(everything)),
            "J_top_g_per_m2_day": top,
            "J_bottom_g_per_m2_day": bottom,
            "salt_balance": balance,
            "details": details,
        }


def run_reduced(
    config: dict[str, Any], model: str, logger: logging.Logger | None = None
) -> dict[str, Any]:
    """Coupled water-salt run with one reduced model; outputs at the requested times.

    Every output carries field data (c1, c2, mean c', J+, J-, q_L, masses); every step
    carries the salt balance and the area-integrated exchange (kg/day)."""
    flow = FlowModel(config)
    if flow.density is not None:
        raise NotImplementedError("flow.density_leakage is coupled in run_coupled only")
    transport = ReducedTransportModel(config, flow.grid, model=model, logger=logger)
    area = flow.grid.area_m2.ravel()
    outputs: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    cumulative = {"residual_kg": 0.0, "J_top_kg": 0.0, "J_bottom_kg": 0.0, "wells_kg": 0.0}
    for step in flow.iterate_steps(transport_fluxes=True):
        consistency = water_consistency(flow, step)
        salt = transport.advance(step)
        balance = salt["salt_balance"]
        dt = salt["dt_day"]
        cumulative["residual_kg"] += balance["residual_kg"]
        cumulative["J_top_kg"] += dt * float(np.sum(area * salt["J_top_g_per_m2_day"]))
        cumulative["J_bottom_kg"] += dt * float(np.sum(area * salt["J_bottom_g_per_m2_day"]))
        cumulative["wells_kg"] += balance["wells_extracted_salt_kg"]
        steps.append(
            {
                "time_day": salt["time_day"],
                "dt_day": dt,
                "sublayers": salt["sublayers"],
                "water_cell_consistency_residual": consistency,
                "salt_relative_linear_residual": salt["relative_linear_residual"],
                "min_concentration_g_per_l": salt["min_concentration_g_per_l"],
                "residual_kg": balance["residual_kg"],
                "total_mass_kg": balance["total_mass_kg"],
            }
        )
        if step["is_output"]:
            outputs.append(
                {
                    "time_day": salt["time_day"],
                    "c1_g_per_l": transport.c1.copy(),
                    "c2_g_per_l": transport.c2.copy(),
                    "cprime_mean_g_per_l": transport.cprime.mean(axis=1).reshape(flow.grid.shape),
                    "J_top_g_per_m2_day": salt["J_top_g_per_m2_day"].reshape(flow.grid.shape),
                    "J_bottom_g_per_m2_day": salt["J_bottom_g_per_m2_day"].reshape(flow.grid.shape),
                    "qL_m_per_day": step["fluxes"]["qL_m_per_day"].reshape(flow.grid.shape).copy(),
                    "masses_kg": transport.masses(step["h"], step["H"]),
                    "cumulative": dict(cumulative),
                }
            )
    return {
        "model": model,
        "outputs": outputs,
        "steps": steps,
        "area_m2": flow.grid.area_m2,
        "aquitard_sublayers": transport.sublayers,
        "aquitard_scheme": transport.aquitard_scheme,
        "aquitard_M_rule": transport.sublayer_report(),
        "well_cells": [flow.grid.well_cell(w["x_m"], w["y_m"]) for w in config["forcing"]["wells"]],
    }


# ------------------------------------------------------------------ column problem (T6)
def column_problem(
    model: str,
    qL: FloatArray,
    nprime: float,
    bprime: float,
    dstar: float,
    lower_water: FloatArray,
    through_flow: FloatArray,
    output_times_day: FloatArray,
    substeps: int,
    sublayers: int,
    scheme: str = "exponential",
    c1: float = 1.0,
    initial: FloatArray | float = 0.0,
    lateral: FloatArray | float = 0.0,
) -> dict[str, FloatArray]:
    """Aquitard column between a large upper layer (c1 fixed) and a mixed lower layer.

    Lower layer (per unit area): W2 dc2/dt = J- - q_out c2, W2 = n2 b2,
    fresh inflow q_h + max(-q_L, 0), outflow q_out = q_h + max(q_L, 0) (water balance
    closes for both signs of q_L) with concentration ``lateral``. Initially
    c' = c2 = ``initial`` (both 0 by default: fresh lower layer; a number or one value per column). Implicit Euler, ``substeps``
    uniform steps in every output interval (geometric start below the first output).
    Columns are vectorised: qL, lower_water and through_flow have one value per column.
    Alpha'_z = 0, so D'_z = D'*.
    Returns lower-layer salt mass per unit area (g/m2 with g/l * m) at the output times.
    """
    _check(model)
    count = qL.size
    nprime_a = np.full(count, float(nprime))
    bprime_a = np.full(count, float(bprime))
    alpha = np.zeros(count)
    dstar_a = np.full(count, float(dstar))
    outflow = through_flow + np.maximum(qL, 0.0)
    c2 = np.array(np.broadcast_to(np.asarray(initial, dtype=float), (count,)))
    profiles = np.repeat(c2[:, None], int(sublayers), axis=1)
    inflow_salt = (through_flow + np.maximum(-qL, 0.0)) * np.asarray(lateral, dtype=float)
    c1_values = np.full(count, float(c1))
    mass = np.zeros((len(output_times_day), count))
    J_bottom = np.zeros((len(output_times_day), count))
    time = 0.0
    first = float(output_times_day[0])
    # Geometric start: 40 steps from first * 1e-4 to first, then uniform substeps.
    edges = [0.0] + list(np.geomspace(first * 1e-4, first, 41))
    schedule: list[tuple[float, int | None]] = []
    for left, right in zip(edges[:-1], edges[1:]):
        schedule.append((right - left, None))
    schedule[-1] = (schedule[-1][0], 0)
    for index in range(1, len(output_times_day)):
        length = float(output_times_day[index] - output_times_day[index - 1])
        for k in range(substeps):
            schedule.append((length / substeps, index if k == substeps - 1 else None))
    for dt, output_index in schedule:
        condensation, fluxes = exchange(
            model, qL, nprime_a, bprime_a, alpha, dstar_a, int(sublayers), dt, profiles, scheme
        )
        diagonal = lower_water / dt + outflow - condensation.bottom_c2
        c2 = (lower_water / dt * c2 + condensation.bottom_c1 * c1_values + condensation.bottom_constant
              + inflow_salt) / diagonal
        profiles = condensation.a * c1_values[:, None] + condensation.b * c2[:, None] + condensation.g
        time += dt
        if output_index is not None:
            mass[output_index] = lower_water * c2
            J_bottom[output_index] = fluxes(c1_values, c2, profiles)[1]
    return {"lower_mass_g_per_m2": mass, "J_bottom_g_per_m2_day": J_bottom, "end_time_day": time}


def column_sublayers(peclet_max: float, t_min_over_td: float, minimum: int = 1) -> dict[str, Any]:
    """M of the automatic sublayer rule for the column problem (t_d from b'^2 / D'*)."""
    return initial_sublayer_rule(
        max(minimum, int(math.ceil(peclet_max / 4.0))),
        "auto",
        "exponential",
        t_min_over_td,
        np.array([1.0]),
        np.array([1.0]),
    )
