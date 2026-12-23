"""Implicit finite-volume solution of coupled two-layer groundwater flow."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import __version__ as scipy_version
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .balance import boundary_gross_rates, boundary_rate, water_balance
from .evaporation import evaporation_rate
from .grid import Grid
from .params import field, validate_config
from .wells import well_rate_fields


FloatArray = NDArray[np.float64]

# Linear-solver controls (numerical, not physical, parameters).
SOLVE_TOLERANCE = 1e-12
SOLVE_STAGNATION_FLOOR = 1e-15
MAX_DEFECT_CORRECTIONS = 60


def step_plan(time_config: dict[str, Any]) -> list[tuple[float, float]]:
    """Return the (dt_day, end_day) sequence that stops exactly at each output time.

    Without ``step_schedule`` the original rule is used: dt = min(max_step_day,
    remaining). With ``{"type": "geometric", "first_step_day": a,
    "growth_ratio": g}`` the first step is a and every step is at most g times the
    previous one (and at most max_step_day). Before an output time the step is
    shortened: if the remaining interval is at most the candidate step it is taken
    whole; if it is shorter than two candidate steps it is split into two equal
    steps. The plan depends only on the time settings, so every grid that shares
    them uses identical steps.
    """
    max_step = float(time_config["max_step_day"])
    targets = [float(value) for value in time_config["output_days"]]
    schedule = time_config.get("step_schedule")
    plan: list[tuple[float, float]] = []
    current = 0.0
    if schedule is None:
        for target in targets:
            while current < target:
                dt_day = min(max_step, target - current)
                current += dt_day
                if abs(current - target) <= 1e-12 * max(1.0, target):
                    current = target
                plan.append((dt_day, current))
        return plan
    if schedule.get("type") != "geometric":
        raise ValueError("time.step_schedule.type must be 'geometric'")
    first = float(schedule["first_step_day"])
    growth = float(schedule["growth_ratio"])
    previous: float | None = None
    for target in targets:
        while current < target:
            candidate = first if previous is None else growth * previous
            candidate = min(candidate, max_step)
            remaining = target - current
            if remaining <= candidate * (1.0 + 1e-12):
                dt_day, end_day = remaining, target
            elif remaining < 2.0 * candidate:
                dt_day = 0.5 * remaining
                end_day = current + dt_day
            else:
                dt_day = candidate
                end_day = current + dt_day
            plan.append((dt_day, end_day))
            current = end_day
            previous = dt_day
    return plan


class FlowModel:
    """Finite-volume flow model, with all physical inputs in its JSON config."""

    def __init__(self, config: dict[str, Any]) -> None:
        validate_config(config)
        self.config = config
        self.grid = Grid.from_config(config)
        shape = self.grid.shape
        fields = config["fields"]
        self.K1 = field(fields["K1_m_per_day"], shape, "K1_m_per_day", 0.0)
        self.T2 = field(fields["T2_m2_per_day"], shape, "T2_m2_per_day", 0.0)
        self.Kprime = field(fields["Kprime_m_per_day"], shape, "Kprime_m_per_day", 0.0)
        self.bprime = field(fields["bprime_m"], shape, "bprime_m", 0.0)
        self.z1 = field(fields["z1_m"], shape, "z1_m")
        self.zs = field(fields["zs_m"], shape, "zs_m")
        self.Sy = field(fields["Sy"], shape, "Sy", 0.0)
        self.S2 = field(fields["S2"], shape, "S2", 0.0)
        self.well_upper, self.well_lower, self.wells = well_rate_fields(config, self.grid)
        initial = config["initial"]
        self.h0 = field(initial["h_m"], shape, "initial.h_m")
        self.H0 = field(initial["H_m"], shape, "initial.H_m")
        if np.any(self.h0 <= self.z1):
            raise ValueError("Initial upper-layer heads must exceed the aquifer base z1_m")
        self._factor = None
        self._factor_dt_day: float | None = None
        self.solver_stats = {"factorizations": 0, "triangular_solves": 0}
        # Optional density correction of the leakage (Yu et al. 2025, eq. 13):
        # q_L = delta K' [(h - H)/b' + epsilon c_mean], positive downward, h and H taken as
        # freshwater heads. Off by default; c_mean is set by the coupling before every step.
        #
        # With "aquifer_columns": true (default) h is the water table and H the
        # head of the lower horizon at z_H ("lower_head_elevation": top / mid / bottom of
        # the lower horizon); the freshwater heads at the aquitard faces follow from the
        # hydrostatic columns of the two horizons:
        #   q_L = delta K'/b' [h - H + eps (c1 (h - z1) + c'_m b' + c2 (z_b - z_H))],
        # c'_m = mean of the aquitard sublayer profile, z_b = z1 - b', delta = 1 - xi c'_m.
        # "aquifer_columns": false keeps the 6a expression above (c_mean option).
        settings = dict(config.get("flow", {}).get("density_leakage", {}) or {})
        self.density = settings if settings.get("enabled", False) else None
        self.density_c_mean: FloatArray | None = None
        self.density_columns: dict[str, FloatArray] | None = None
        self.density_lower_drop: FloatArray | None = None
        if self.density is not None:
            if str(self.density.get("c_mean", "aquifers")) not in ("aquifers", "aquitard"):
                raise ValueError("flow.density_leakage.c_mean must be 'aquifers' or 'aquitard'")
            if str(self.density.get("coupling", "step_start")) != "step_start":
                raise ValueError("flow.density_leakage.coupling: only 'step_start' is implemented")
            if self.aquifer_columns:
                where = str(self.density.get("lower_head_elevation", "mid"))
                if where not in ("top", "mid", "bottom"):
                    raise ValueError("flow.density_leakage.lower_head_elevation must be 'top', 'mid' or 'bottom'")
                if where == "top":
                    self.density_lower_drop = np.zeros(shape)
                else:
                    b2_value = config.get("transport", {}).get("fields", {}).get("b2_m")
                    if b2_value is None:
                        raise ValueError("lower_head_elevation 'mid'/'bottom' needs transport.fields.b2_m")
                    b2 = field(b2_value, shape, "transport.fields.b2_m", 0.0)
                    self.density_lower_drop = 0.5 * b2 if where == "mid" else b2
            # the concentrations are supplied by run_coupled from the transport state at the
            # start of every step; a flow-only run with the option on stops with an error.

    @property
    def aquifer_columns(self) -> bool:
        return self.density is not None and bool(self.density.get("aquifer_columns", True))

    def leakage_coefficients(self, density_head: FloatArray | None = None) -> tuple[FloatArray, FloatArray]:
        """(conductance per area, m/day per m of head; density term, m/day).

        q_L = conductance (h - H) + density term. Without the density option the term is
        zero and the conductance is K'/b' (the original expression, bitwise). With
        aquifer columns the term contains c1 (h - z1); h is then ``density_head``, the head
        that also sets the upper transmissivity of the same system (Picard)."""
        if self.density is None:
            return self.Kprime / self.bprime, np.zeros(self.grid.shape)
        eps = float(self.density["epsilon"])
        if self.aquifer_columns:
            if self.density_columns is None:
                raise RuntimeError("density leakage enabled but no concentrations were set")
            if density_head is None:
                raise RuntimeError("density leakage with aquifer columns needs the upper head")
            c1 = self.density_columns["c1"]
            c2 = self.density_columns["c2"]
            cprime = self.density_columns["cprime_mean"]
            delta = 1.0 - float(self.density["xi"]) * cprime if self.density.get("viscosity", False) else np.ones(self.grid.shape)
            conductance = delta * self.Kprime / self.bprime
            column = c1 * (np.asarray(density_head, dtype=float) - self.z1) + cprime * self.bprime + c2 * self.density_lower_drop
            return conductance, conductance * eps * column
        if self.density_c_mean is None:
            raise RuntimeError("density leakage enabled but no mean concentration was set")
        c_mean = np.asarray(self.density_c_mean, dtype=float).reshape(self.grid.shape)
        delta = 1.0 - float(self.density["xi"]) * c_mean if self.density.get("viscosity", False) else np.ones(self.grid.shape)
        conductance = delta * self.Kprime / self.bprime
        constant = delta * self.Kprime * eps * c_mean
        return conductance, constant

    def leakage(self, h: FloatArray, H: FloatArray, density_head: FloatArray | None = None) -> FloatArray:
        """Leakage q_L (m/day, positive downward) for the current density setting.

        ``density_head`` (aquifer columns only) is the upper head in c1 (h - z1); default h."""
        if self.density is None:
            return self.Kprime / self.bprime * (h - H)
        conductance, term = self.leakage_coefficients(h if density_head is None else density_head)
        return conductance * (h - H) + term

    def _linear_solve(self, matrix, rhs: FloatArray, dt_day: float) -> FloatArray:
        """Solve with a sparse LU factor reused while the time step is unchanged.

        A factor computed for an earlier Picard iterate (or an earlier step with the
        same dt) is used for iterative refinement x <- x + LU^-1 (b - A x) against the
        current matrix. The correction is repeated until the relative linear residual
        stops decreasing; if it is still above SOLVE_TOLERANCE the matrix is
        refactorized, so reuse never relaxes the accuracy of the solution.
        """
        rhs_norm = max(float(np.linalg.norm(rhs)), 1e-300)
        for attempt in range(2):
            if self._factor is None or self._factor_dt_day != dt_day or attempt == 1:
                self._factor = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A")
                self._factor_dt_day = dt_day
                self.solver_stats["factorizations"] += 1
            solution = np.asarray(self._factor.solve(rhs), dtype=float)
            self.solver_stats["triangular_solves"] += 1
            previous = float("inf")
            for _ in range(MAX_DEFECT_CORRECTIONS):
                residual = rhs - matrix @ solution
                relative = float(np.linalg.norm(residual)) / rhs_norm
                if relative <= SOLVE_STAGNATION_FLOOR or relative > 0.5 * previous:
                    break
                previous = relative
                solution += np.asarray(self._factor.solve(residual), dtype=float)
                self.solver_stats["triangular_solves"] += 1
            relative = float(np.linalg.norm(rhs - matrix @ solution)) / rhs_norm
            if relative <= SOLVE_TOLERANCE:
                return solution
        return solution

    def run(self, store_fluxes: bool = True, logger: logging.Logger | None = None) -> dict[str, Any]:
        """Run to each exact requested output time and retain step fluxes."""
        outputs: list[dict[str, Any]] = []
        steps: list[dict[str, Any]] = []
        flux_steps: list[dict[str, FloatArray]] = []
        h = self.h0.copy()
        H = self.H0.copy()
        current_day = 0.0
        time_config = self.config["time"]
        target_days = [float(value) for value in time_config["output_days"]]
        plan = step_plan(time_config)
        plan_index = 0

        for target_day in target_days:
            while current_day < target_day:
                dt_day, end_day = plan[plan_index]
                plan_index += 1
                old_h = h.copy()
                old_H = H.copy()
                h, H, diagnostics = self._advance(
                    old_h, old_H, dt_day, calculate_fluxes=store_fluxes
                )
                current_day = end_day
                diagnostics["time_day"] = float(current_day)
                diagnostics["dt_day"] = float(dt_day)
                diagnostics["log"]["time_day"] = float(current_day)
                diagnostics["log"]["dt_day"] = float(dt_day)
                steps.append(diagnostics["log"])
                if logger is not None:
                    logger.info(
                        "t=%.12g day dt=%.12g day picard=%d delta_head=%.6e m "
                        "relative_residual=%.6e balance=%.6e m3 (relative=%.6e)",
                        current_day,
                        dt_day,
                        diagnostics["log"]["picard_iterations"],
                        diagnostics["log"]["max_head_change_m"],
                        diagnostics["log"]["normalized_linear_residual"],
                        diagnostics["log"]["water_balance_residual_m3"],
                        diagnostics["log"]["relative_balance_residual"],
                    )
                if store_fluxes:
                    flux_steps.append(diagnostics["fluxes"])
            outputs.append(
                {
                    "time_day": target_day,
                    "h_m": h.tolist(),
                    "H_m": H.tolist(),
                    "qL_m_per_day": diagnostics["qL_m_per_day"].tolist(),
                    "qL_m3_per_day": diagnostics["qL_m3_per_day"].tolist(),
                }
            )
        return {
            "output_times_day": target_days,
            "outputs": outputs,
            "steps": steps,
            "wells_mapped": self.wells,
            "flux_steps": flux_steps if store_fluxes else None,
            "grid_shape": list(self.grid.shape),
            "solver_stats": dict(self.solver_stats),
        }

    def _advance(
        self,
        old_h: FloatArray,
        old_H: FloatArray,
        dt_day: float,
        calculate_fluxes: bool = True,
        transport_fluxes: bool = False,
    ) -> tuple[FloatArray, FloatArray, dict[str, Any]]:
        guess_h = old_h.copy()
        system_head = guess_h
        guess_H = old_H.copy()
        evaporation_config = self.config["forcing"]["evaporation"]
        recharge = float(self.config["forcing"]["recharge_m_per_day"])
        last_change = float("inf")
        normalized_residual = float("inf")
        # Picard stopping rule (all must hold). Defaults are the values used since
        # the T3 runs; ``picard_balance_tol`` = null drops the water-balance condition
        # (t4_criterion: conservation tested independently of the criterion).
        time_config = self.config["time"]
        head_tol = float(time_config.get("picard_head_change_tol_m", 1e-8))
        residual_tol = float(time_config.get("picard_residual_tol", 1e-10))
        balance_tol = time_config.get("picard_balance_tol", 1e-10)
        solution: FloatArray | None = None
        matrix = None
        rhs = None
        next_system = None
        for iteration in range(1, int(self.config["time"].get("max_picard_iterations", 100)) + 1):
            if next_system is None:
                evaporation = evaporation_rate(
                    guess_h,
                    self.zs,
                    float(evaporation_config["E0_m_per_day"]),
                    float(evaporation_config["delta_critical_m"]),
                    float(evaporation_config["nu"]),
                )
                matrix, rhs = self._assemble(
                    old_h, old_H, guess_h, dt_day, recharge, evaporation
                )
            else:
                # The residual system of the previous iteration was assembled
                # from exactly the same inputs (old heads, current guess, dt).
                matrix, rhs = next_system
            # Head that set the conductances and evaporation of the system solved now.
            system_head = guess_h
            solution = self._linear_solve(matrix, rhs, dt_day)
            if not np.all(np.isfinite(solution)):
                raise RuntimeError("Sparse flow solve returned non-finite heads")
            new_h = old_h + solution[: self.grid.size].reshape(self.grid.shape)
            new_H = old_H + solution[self.grid.size :].reshape(self.grid.shape)
            if np.any(new_h <= self.z1):
                raise RuntimeError("The upper-layer solution reached or fell below z1_m")
            last_change = max(
                float(np.max(np.abs(new_h - guess_h))),
                float(np.max(np.abs(new_H - guess_H))),
            )
            new_evaporation = evaporation_rate(
                new_h,
                self.zs,
                float(evaporation_config["E0_m_per_day"]),
                float(evaporation_config["delta_critical_m"]),
                float(evaporation_config["nu"]),
            )
            residual_matrix, residual_rhs = self._assemble(
                old_h, old_H, new_h, dt_day, recharge, new_evaporation
            )
            residual = residual_matrix @ solution - residual_rhs
            denominator = float(np.linalg.norm(residual_rhs))
            residual_norm = float(np.linalg.norm(residual))
            legacy_normalized_residual = residual_norm / max(denominator, 1e-300)
            candidate_top_transmissivity = self.K1 * (new_h - self.z1)
            candidate_boundary_gross = self._boundary_gross(new_h, new_H, candidate_top_transmissivity)
            # ||b|| tends to zero near steady state while the rounding of the
            # assembled terms does not; the linear residual is therefore scaled by
            # the larger of ||b||, the 2-norm of the external cell sources and the
            # gross boundary flow (the former value is logged as legacy).
            linear_scale = max(
                denominator,
                self._source_norm(recharge, new_evaporation),
                candidate_boundary_gross[0] + candidate_boundary_gross[1],
                1e-300,
            )
            normalized_residual = residual_norm / linear_scale
            candidate_boundary_inflow = boundary_rate(
                new_h,
                self.config["boundaries"]["upper"],
                self.grid,
                candidate_top_transmissivity,
            ) + boundary_rate(
                new_H, self.config["boundaries"]["lower"], self.grid, self.T2
            )
            candidate_balance = water_balance(
                old_h,
                old_H,
                new_h,
                new_H,
                self.Sy,
                self.S2,
                self.grid,
                dt_day,
                recharge,
                new_evaporation,
                float(np.sum(self.well_upper) + np.sum(self.well_lower)),
                candidate_boundary_inflow,
                solution[: self.grid.size].reshape(self.grid.shape),
                solution[self.grid.size :].reshape(self.grid.shape),
                candidate_boundary_gross,
            )
            if (
                last_change < head_tol
                and normalized_residual < residual_tol
                and (balance_tol is None or candidate_balance["relative_residual"] < float(balance_tol))
            ):
                matrix, rhs = residual_matrix, residual_rhs
                guess_h, guess_H = new_h, new_H
                break
            guess_h, guess_H = new_h, new_H
            next_system = (residual_matrix, residual_rhs)
        else:
            raise RuntimeError(
                "Picard iteration failed to converge: "
                f"head change={last_change:.6e} m, residual={normalized_residual:.6e}"
            )
        if solution is None or matrix is None or rhs is None:
            raise RuntimeError("Flow solve produced no solution")

        h = guess_h
        H = guess_H
        evaporation = evaporation_rate(
            h,
            self.zs,
            float(evaporation_config["E0_m_per_day"]),
            float(evaporation_config["delta_critical_m"]),
            float(evaporation_config["nu"]),
        )
        top_transmissivity = self.K1 * (h - self.z1)
        boundary_inflow = boundary_rate(
            h, self.config["boundaries"]["upper"], self.grid, top_transmissivity
        ) + boundary_rate(H, self.config["boundaries"]["lower"], self.grid, self.T2)
        well_rate = float(np.sum(self.well_upper) + np.sum(self.well_lower))
        balance = water_balance(
            old_h,
            old_H,
            h,
            H,
            self.Sy,
            self.S2,
            self.grid,
            dt_day,
            recharge,
            evaporation,
            well_rate,
            boundary_inflow,
            solution[: self.grid.size].reshape(self.grid.shape),
            solution[self.grid.size :].reshape(self.grid.shape),
            self._boundary_gross(h, H, top_transmissivity),
        )
        # the density term (aquifer columns) uses the head of the solved system, as the matrix
        qL = self.leakage(h, H, density_head=system_head)
        fluxes =self._face_fluxes(h, H, top_transmissivity) if calculate_fluxes else {}
        if calculate_fluxes:
            fluxes["qL_m_per_day"] = qL.copy()
            fluxes["qL_m3_per_day"] = qL * self.grid.area_m2
        transport = (
            self._transport_fluxes(h, H, qL, system_head, recharge) if transport_fluxes else None
        )
        return h, H, {
            "transport_fluxes": transport,
            "qL_m_per_day": qL,
            "qL_m3_per_day": qL * self.grid.area_m2,
            "fluxes": fluxes,
            "log": {
                "picard_iterations": iteration,
                "max_head_change_m": last_change,
                "normalized_linear_residual": normalized_residual,
                "normalized_linear_residual_legacy": legacy_normalized_residual,
                "linear_residual_scale": linear_scale,
                "linear_residual_scale_definition": (
                    "max(||b||, ||external cell sources||_2, gross boundary inflow + outflow), m3/day"
                ),
                **{
                    "water_balance_residual_m3": balance["residual_m3"],
                    "relative_balance_residual": balance[
                        "relative_residual"
                    ],
                    "water_balance": balance,
                },
            },
        }

    def _source_norm(self, recharge: float, evaporation: FloatArray) -> float:
        """2-norm of the external cell sources (recharge, evaporation, wells), m3/day."""
        area = self.grid.area_m2.ravel()
        upper = recharge * area - evaporation.ravel() * area - self.well_upper.ravel()
        return float(np.linalg.norm(np.concatenate((upper, -self.well_lower.ravel()))))

    def _boundary_gross(
        self, h: FloatArray, H: FloatArray, top_transmissivity: FloatArray
    ) -> tuple[float, float]:
        upper_in, upper_out = boundary_gross_rates(
            h, self.config["boundaries"]["upper"], self.grid, top_transmissivity
        )
        lower_in, lower_out = boundary_gross_rates(
            H, self.config["boundaries"]["lower"], self.grid, self.T2
        )
        return upper_in + lower_in, upper_out + lower_out

    def _assemble(
        self,
        old_h: FloatArray,
        old_H: FloatArray,
        head_for_conductance: FloatArray,
        dt_day: float,
        recharge: float,
        evaporation: FloatArray,
    ):
        grid = self.grid
        ny, nx = grid.shape
        n = grid.size
        size = 2 * n
        storage1 = (self.Sy * grid.area_m2 / dt_day).ravel()
        storage2 = (self.S2 * grid.area_m2 / dt_day).ravel()
        diagonal = np.concatenate((storage1, storage2))
        rhs = np.concatenate(
            (
                recharge * grid.area_m2.ravel()
                - evaporation.ravel() * grid.area_m2.ravel()
                - self.well_upper.ravel(),
                -self.well_lower.ravel(),
            )
        )
        rows: list[int] = list(range(size))
        cols: list[int] = list(range(size))
        data: list[float] = diagonal.tolist()

        thickness = head_for_conductance - self.z1
        if np.any(thickness <= 0):
            raise RuntimeError("Upper-layer saturated thickness must remain positive")
        upper_transmissivity = self.K1 * thickness
        self._add_interior_faces(
            rows, cols, data, rhs, 0, upper_transmissivity, thickness, old_h, use_harmonic_k=True
        )
        self._add_interior_faces(
            rows, cols, data, rhs, n, self.T2, None, old_H, use_harmonic_k=False
        )
        if self.density is None:
            leakage = (self.Kprime / self.bprime * grid.area_m2).ravel()
            density_flow = None
        else:
            # aquifer columns: c1 (h - z1) with the same head as the upper transmissivity
            conductance, constant = self.leakage_coefficients(head_for_conductance)
            leakage = (conductance * grid.area_m2).ravel()
            density_flow = (constant * grid.area_m2).ravel()
        active = np.flatnonzero(leakage)
        upper_index = active
        lower_index = n + active
        coefficients = leakage[active]
        rows.extend(np.concatenate((upper_index, lower_index, upper_index, lower_index)).tolist())
        cols.extend(np.concatenate((upper_index, lower_index, lower_index, upper_index)).tolist())
        data.extend(np.concatenate((coefficients, coefficients, -coefficients, -coefficients)).tolist())
        head_difference = old_h.ravel()[active] - old_H.ravel()[active]
        rhs[upper_index] -= coefficients * head_difference
        rhs[lower_index] += coefficients * head_difference
        if density_flow is not None:
            # constant density part of q_L A: leaves the upper layer, enters the lower one
            rhs[upper_index] -= density_flow[active]
            rhs[lower_index] += density_flow[active]

        self._add_boundaries(
            rows,
            cols,
            data,
            rhs,
            0,
            self.config["boundaries"]["upper"],
            upper_transmissivity,
            old_h,
        )
        self._add_boundaries(
            rows, cols, data, rhs, n, self.config["boundaries"]["lower"], self.T2, old_H
        )
        matrix = coo_matrix((data, (rows, cols)), shape=(size, size)).tocsr()
        return matrix, rhs

    def _add_interior_faces(
        self,
        rows: list[int],
        cols: list[int],
        data: list[float],
        rhs: FloatArray,
        offset: int,
        transmissivity: FloatArray,
        thickness: FloatArray | None,
        base_heads: FloatArray,
        use_harmonic_k: bool,
    ) -> None:
        grid = self.grid
        ny, nx = grid.shape
        indices = np.arange(grid.size, dtype=int).reshape(ny, nx) + offset
        if use_harmonic_k:
            horizontal_k1, horizontal_k2 = self.K1[:, :-1], self.K1[:, 1:]
            horizontal_sum = horizontal_k1 + horizontal_k2
            horizontal_k = np.divide(
                2.0 * horizontal_k1 * horizontal_k2,
                horizontal_sum,
                out=np.zeros_like(horizontal_sum),
                where=horizontal_sum != 0,
            )
            horizontal_t = horizontal_k * 0.5 * (thickness[:, :-1] + thickness[:, 1:])
            vertical_k1, vertical_k2 = self.K1[:-1, :], self.K1[1:, :]
            vertical_sum = vertical_k1 + vertical_k2
            vertical_k = np.divide(
                2.0 * vertical_k1 * vertical_k2,
                vertical_sum,
                out=np.zeros_like(vertical_sum),
                where=vertical_sum != 0,
            )
            vertical_t = vertical_k * 0.5 * (thickness[:-1, :] + thickness[1:, :])
        else:
            horizontal_k1, horizontal_k2 = transmissivity[:, :-1], transmissivity[:, 1:]
            horizontal_sum = horizontal_k1 + horizontal_k2
            horizontal_t = np.divide(
                2.0 * horizontal_k1 * horizontal_k2,
                horizontal_sum,
                out=np.zeros_like(horizontal_sum),
                where=horizontal_sum != 0,
            )
            vertical_k1, vertical_k2 = transmissivity[:-1, :], transmissivity[1:, :]
            vertical_sum = vertical_k1 + vertical_k2
            vertical_t = np.divide(
                2.0 * vertical_k1 * vertical_k2,
                vertical_sum,
                out=np.zeros_like(vertical_sum),
                where=vertical_sum != 0,
            )
        horizontal_conductance = horizontal_t * grid.dy_m[:, None] / (
            0.5 * (grid.dx_m[:-1] + grid.dx_m[1:])[None, :]
        )
        vertical_conductance = vertical_t * grid.dx_m[None, :] / (
            0.5 * (grid.dy_m[:-1] + grid.dy_m[1:])[:, None]
        )
        self._append_edges(
            rows,
            cols,
            data,
            rhs,
            indices[:, :-1].ravel(),
            indices[:, 1:].ravel(),
            horizontal_conductance.ravel(),
            base_heads[:, :-1].ravel(),
            base_heads[:, 1:].ravel(),
        )
        self._append_edges(
            rows,
            cols,
            data,
            rhs,
            indices[:-1, :].ravel(),
            indices[1:, :].ravel(),
            vertical_conductance.ravel(),
            base_heads[:-1, :].ravel(),
            base_heads[1:, :].ravel(),
        )

    @staticmethod
    def _append_edges(
        rows: list[int],
        cols: list[int],
        data: list[float],
        rhs: FloatArray,
        first: NDArray[np.int64],
        second: NDArray[np.int64],
        conductance: FloatArray,
        base_first: FloatArray,
        base_second: FloatArray,
    ) -> None:
        active = conductance != 0
        if not np.any(active):
            return
        first = first[active]
        second = second[active]
        conductance = conductance[active]
        difference = base_first[active] - base_second[active]
        rows.extend(np.concatenate((first, second, first, second)).tolist())
        cols.extend(np.concatenate((first, second, second, first)).tolist())
        data.extend(
            np.concatenate((conductance, conductance, -conductance, -conductance)).tolist()
        )
        rhs[first] -= conductance * difference
        rhs[second] += conductance * difference

    def _add_boundaries(
        self,
        rows: list[int],
        cols: list[int],
        data: list[float],
        rhs: FloatArray,
        offset: int,
        boundaries: dict[str, Any],
        transmissivity: FloatArray,
        base_heads: FloatArray,
    ) -> None:
        grid = self.grid
        ny, nx = grid.shape
        sides: dict[str, tuple[NDArray[np.int64], FloatArray, FloatArray]] = {
            "west": (
                np.arange(ny, dtype=int) * nx + offset,
                transmissivity[:, 0] * grid.dy_m / (grid.dx_m[0] / 2.0),
                grid.dy_m,
            ),
            "east": (
                np.arange(ny, dtype=int) * nx + (nx - 1) + offset,
                transmissivity[:, -1] * grid.dy_m / (grid.dx_m[-1] / 2.0),
                grid.dy_m,
            ),
            "south": (
                np.arange(nx, dtype=int) + offset,
                transmissivity[0, :] * grid.dx_m / (grid.dy_m[0] / 2.0),
                grid.dx_m,
            ),
            "north": (
                (ny - 1) * nx + np.arange(nx, dtype=int) + offset,
                transmissivity[-1, :] * grid.dx_m / (grid.dy_m[-1] / 2.0),
                grid.dx_m,
            ),
        }
        for side, (indices, dirichlet_conductance, face_length) in sides.items():
            boundary = boundaries[side]
            kind = boundary["type"]
            if kind == "no_flow":
                continue
            if kind == "dirichlet":
                conductance = dirichlet_conductance
                external = self._boundary_values(boundary["head_m"], indices.size)
            elif kind == "robin":
                conductance = self._boundary_values(boundary["chi_m_per_day"], indices.size) * face_length
                external = self._boundary_values(boundary["external_head_m"], indices.size)
            else:
                raise ValueError(f"Unsupported boundary type: {kind}")
            rows.extend(indices.tolist())
            cols.extend(indices.tolist())
            data.extend(conductance.tolist())
            rhs[indices] += conductance * (external - base_heads.ravel()[indices - offset])

    @staticmethod
    def _boundary_values(value: Any, count: int) -> FloatArray:
        result = np.asarray(value, dtype=float)
        if result.ndim == 0:
            result = np.full(count, float(result), dtype=float)
        if result.shape != (count,) or not np.all(np.isfinite(result)):
            raise ValueError(f"Boundary values must be finite scalars or vectors of length {count}")
        return result

    def _transport_fluxes(
        self,
        h: FloatArray,
        H: FloatArray,
        qL: FloatArray,
        system_head: FloatArray,
        recharge: float,
    ) -> dict[str, FloatArray]:
        """Discrete water flows of the step, exactly as in the solved linear system.

        Face conductances, boundary conductances and evaporation are evaluated at
        ``system_head`` (the Picard iterate that assembled the last solved system),
        so storage change equals the net flow of every cell up to the linear-solver
        residual. Flows are in m3/day; boundary flows are positive into the model,
        interior face flows positive towards larger column/row index, well rates
        positive for extraction, leakage positive downward.
        """
        evaporation_config = self.config["forcing"]["evaporation"]
        fluxes = self._face_fluxes(
            h, H, self.K1 * (system_head - self.z1), thickness_head=system_head
        )
        area = self.grid.area_m2
        fluxes["qL_m_per_day"] = qL.copy()
        fluxes["qL_m3_per_day"] = qL * area
        fluxes["recharge_m3_per_day"] = recharge * area
        fluxes["evaporation_m3_per_day"] = (
            evaporation_rate(
                system_head,
                self.zs,
                float(evaporation_config["E0_m_per_day"]),
                float(evaporation_config["delta_critical_m"]),
                float(evaporation_config["nu"]),
            )
            * area
        )
        fluxes["upper_well_m3_per_day"] = self.well_upper.copy()
        fluxes["lower_well_m3_per_day"] = self.well_lower.copy()
        fluxes["system_head_m"] = system_head.copy()
        return fluxes

    def iterate_steps(self, transport_fluxes: bool = True):
        """Yield every time step of the same plan as ``run`` (water first, one step at a time).

        Each item holds the heads before and after the step and, if requested, the
        discrete flows of that step (``_transport_fluxes``) for sequential coupling.
        """
        h = self.h0.copy()
        H = self.H0.copy()
        outputs = {float(value) for value in self.config["time"]["output_days"]}
        for dt_day, end_day in step_plan(self.config["time"]):
            old_h = h.copy()
            old_H = H.copy()
            h, H, diagnostics = self._advance(
                old_h, old_H, dt_day, calculate_fluxes=False, transport_fluxes=transport_fluxes
            )
            log = diagnostics["log"]
            log["time_day"] = float(end_day)
            log["dt_day"] = float(dt_day)
            yield {
                "dt_day": float(dt_day),
                "time_day": float(end_day),
                "is_output": float(end_day) in outputs,
                "old_h": old_h,
                "old_H": old_H,
                "h": h,
                "H": H,
                "qL_m_per_day": diagnostics["qL_m_per_day"],
                "log": log,
                "fluxes": diagnostics["transport_fluxes"],
            }

    def _face_fluxes(
        self,
        h: FloatArray,
        H: FloatArray,
        upper_transmissivity: FloatArray,
        thickness_head: FloatArray | None = None,
    ) -> dict[str, FloatArray]:
        grid = self.grid
        thickness_head = h if thickness_head is None else thickness_head
        if h.shape[1] > 1:
            upper_harmonic_x = self._harmonic_mean(self.K1[:, :-1], self.K1[:, 1:])
            upper_thickness_x = 0.5 * (
                (thickness_head[:, :-1] - self.z1[:, :-1])
                + (thickness_head[:, 1:] - self.z1[:, 1:])
            )
            upper_conductance_x = (
                upper_harmonic_x
                * upper_thickness_x
                * grid.dy_m[:, None]
                / (0.5 * (grid.dx_m[:-1] + grid.dx_m[1:]))[None, :]
            )
            lower_conductance_x = (
                self._harmonic_mean(self.T2[:, :-1], self.T2[:, 1:])
                * grid.dy_m[:, None]
                / (0.5 * (grid.dx_m[:-1] + grid.dx_m[1:]))[None, :]
            )
            upper_east = upper_conductance_x * (h[:, :-1] - h[:, 1:])
            lower_east = lower_conductance_x * (H[:, :-1] - H[:, 1:])
        else:
            upper_east = np.zeros((grid.shape[0], 0), dtype=float)
            lower_east = np.zeros_like(upper_east)
        if h.shape[0] > 1:
            upper_harmonic_y = self._harmonic_mean(self.K1[:-1, :], self.K1[1:, :])
            upper_thickness_y = 0.5 * (
                (thickness_head[:-1, :] - self.z1[:-1, :])
                + (thickness_head[1:, :] - self.z1[1:, :])
            )
            upper_conductance_y = (
                upper_harmonic_y
                * upper_thickness_y
                * grid.dx_m[None, :]
                / (0.5 * (grid.dy_m[:-1] + grid.dy_m[1:]))[:, None]
            )
            lower_conductance_y = (
                self._harmonic_mean(self.T2[:-1, :], self.T2[1:, :])
                * grid.dx_m[None, :]
                / (0.5 * (grid.dy_m[:-1] + grid.dy_m[1:]))[:, None]
            )
            upper_north = upper_conductance_y * (h[:-1, :] - h[1:, :])
            lower_north = lower_conductance_y * (H[:-1, :] - H[1:, :])
        else:
            upper_north = np.zeros((0, grid.shape[1]), dtype=float)
            lower_north = np.zeros_like(upper_north)
        result = {
            "upper_east_face_m3_per_day": upper_east,
            "upper_north_face_m3_per_day": upper_north,
            "lower_east_face_m3_per_day": lower_east,
            "lower_north_face_m3_per_day": lower_north,
        }
        for layer, heads, boundaries, transmissivity in (
            ("upper", h, self.config["boundaries"]["upper"], upper_transmissivity),
            ("lower", H, self.config["boundaries"]["lower"], self.T2),
        ):
            for side, values in self._boundary_face_fluxes(
                heads, boundaries, transmissivity
            ).items():
                result[f"{layer}_{side}_boundary_m3_per_day"] = values
        return result

    @staticmethod
    def _harmonic_mean(first: FloatArray, second: FloatArray) -> FloatArray:
        total = first + second
        return np.divide(
            2.0 * first * second,
            total,
            out=np.zeros_like(total),
            where=total != 0,
        )

    def _boundary_face_fluxes(
        self,
        heads: FloatArray,
        boundaries: dict[str, Any],
        transmissivity: FloatArray,
    ) -> dict[str, FloatArray]:
        grid = self.grid
        side_data: dict[str, tuple[FloatArray, FloatArray, FloatArray]] = {
            "west": (
                heads[:, 0],
                transmissivity[:, 0] * grid.dy_m / (grid.dx_m[0] / 2.0),
                grid.dy_m,
            ),
            "east": (
                heads[:, -1],
                transmissivity[:, -1] * grid.dy_m / (grid.dx_m[-1] / 2.0),
                grid.dy_m,
            ),
            "south": (
                heads[0, :],
                transmissivity[0, :] * grid.dx_m / (grid.dy_m[0] / 2.0),
                grid.dx_m,
            ),
            "north": (
                heads[-1, :],
                transmissivity[-1, :] * grid.dx_m / (grid.dy_m[-1] / 2.0),
                grid.dx_m,
            ),
        }
        result: dict[str, FloatArray] = {}
        for side, (line, dirichlet_conductance, face_length) in side_data.items():
            boundary = boundaries[side]
            kind = boundary["type"]
            if kind == "no_flow":
                result[side] = np.zeros_like(line)
            elif kind == "dirichlet":
                external = self._boundary_values(boundary["head_m"], line.size)
                result[side] = dirichlet_conductance * (external - line)
            elif kind == "robin":
                chi = self._boundary_values(boundary["chi_m_per_day"], line.size)
                external = self._boundary_values(boundary["external_head_m"], line.size)
                result[side] = chi * face_length * (external - line)
            else:
                raise ValueError(f"Unsupported boundary type: {kind}")
        return result


GIT_CODE_PATHS = ("aquisalt", "experiments", "configs", "tools", "pyproject.toml")


def _git_commit(cwd: Path) -> str | None:
    """HEAD commit hash; suffix ``-dirty`` if code or configuration files differ from HEAD.

    Only code and configuration paths are checked (results and logs written by
    the run itself do not count)."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", *GIT_CODE_PATHS],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit + "-dirty" if status.stdout.strip() else commit


def run_simulation(
    config: dict[str, Any], store_fluxes: bool = True, logger: logging.Logger | None = None
) -> dict[str, Any]:
    """Run a configuration loaded from JSON and attach reproducibility metadata."""
    result = FlowModel(config).run(store_fluxes=store_fluxes, logger=logger)
    result["metadata"] = {
        "configuration": config,
        "git_commit": _git_commit(Path.cwd()),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy_version,
        "run_time_utc": datetime.now(timezone.utc).isoformat(),
    }
    return result


def run_config(
    config_path: str | Path, json_output_path: str | Path, flux_output_path: str | Path
) -> dict[str, Any]:
    """Run a JSON configuration, writing scalar/head results and per-step fluxes."""
    from .params import load_config

    config_file = Path(config_path)
    json_file = Path(json_output_path)
    flux_file = Path(flux_output_path)
    json_file.parent.mkdir(parents=True, exist_ok=True)
    flux_file.parent.mkdir(parents=True, exist_ok=True)
    log_dir = json_file.parent.parent / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"aquisalt.{json_file.stem}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_dir / f"{json_file.stem}.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        result = run_simulation(load_config(config_file), logger=logger)
    finally:
        handler.close()
        logger.removeHandler(handler)
    flux_steps = result.pop("flux_steps")
    arrays: dict[str, FloatArray] = {}
    if flux_steps:
        for key in flux_steps[0]:
            arrays[key] = np.stack([step[key] for step in flux_steps])
    arrays["step_time_day"] = np.asarray([step["time_day"] for step in result["steps"]], dtype=float)
    np.savez_compressed(flux_file, **arrays)
    result["flux_file"] = str(flux_file)
    with json_file.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run an aquisalt water-flow configuration.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--fluxes", type=Path, required=True)
    args = parser.parse_args()
    run_config(args.config, args.json, args.fluxes)


if __name__ == "__main__":
    main()
