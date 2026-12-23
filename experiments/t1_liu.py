"""T1: two aquifers coupled through an aquitard with given velocities (Liu, Yeh, Yeh 2013 type).

Reference: Laplace solution (``aquisalt.reference.liu_yeh_yeh``), inverted with
de Hoog and checked with the Euler method (Talbot where it applies).

Numerical: the aquitard column and interface fluxes of ``aquisalt``
(``column_operator``, ``condense``) with a separate test solver for the two
aquifers in advective form. The conservative aquifer equations of the main
package are not used: in the Liu model the velocities are given and there is
no water balance.

Output: results/json/t1_liu.json, results/log/t1_liu.log.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import diags, bmat, csc_matrix
from scipy.sparse.linalg import splu

from aquisalt.aquitard_column import column_operator, condense
from aquisalt.reference import laplace
from aquisalt.reference.liu_yeh_yeh import LiuParameters, tang_1981_transform, transform

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, observed_orders, save, step_sequence

SECONDS_PER_DAY = 86400.0


def parameters(config: dict[str, Any], **override: float) -> LiuParameters:
    p = dict(config["parameters"])
    p.update(override)
    day = SECONDS_PER_DAY
    dstar = p["Dstar_m2_per_s"]
    return LiuParameters(
        b_m=p["b_m"],
        theta=p["theta"],
        theta_a=p["theta_a"],
        ba_m=p["ba_m"],
        v1_m_per_day=p["v1_m_per_s"] * day,
        v2_m_per_day=p["v2_m_per_s"] * day,
        va_m_per_day=p["va_m_per_s"] * day,
        D1_m2_per_day=(p["alpha_L_m"] * p["v1_m_per_s"] + dstar) * day,
        D2_m2_per_day=(p["alpha_L_m"] * p["v2_m_per_s"] + dstar) * day,
        Da_m2_per_day=p["tortuosity"] * dstar * day,
        C0=p["C0"],
    )


# ------------------------------------------------------------------ reference
def reference_values(p: LiuParameters, points, times, settings) -> dict[str, Any]:
    x = np.asarray(points, dtype=float)
    F = lambda s: transform(s, x, p)  # noqa: E731
    primary = laplace.invert(F, times, "dehoog", terms=settings["dehoog_terms"])
    check = laplace.invert(F, times, "euler", terms=settings["euler_terms"])
    talbot = laplace.invert(F, times, "talbot", terms=settings["talbot_terms"])
    # Talbot is valid only after the advective delay of each point (module docstring).
    delay = np.maximum(x / p.v1_m_per_day, 0.0)
    talbot_valid = np.asarray(times, dtype=float)[:, None] > 2.0 * delay[None, :]
    talbot_diff = np.abs(talbot - primary)[:, 0, :]
    return {
        "values": primary,  # (time, layer, point)
        "dehoog_minus_euler_max_abs": float(np.max(np.abs(primary - check))),
        "dehoog_minus_euler_max_abs_by_layer": np.max(np.abs(primary - check), axis=(0, 2)).tolist(),
        "talbot_minus_dehoog_max_abs_C1_where_t_gt_2x_over_v1": float(
            np.max(np.where(talbot_valid, talbot_diff, 0.0))
        ),
        "talbot_minus_dehoog_max_abs_C1_all": float(np.max(talbot_diff)),
        "talbot_minus_dehoog_max_abs_C2_all": float(np.max(np.abs(talbot - primary)[:, 1, :])),
    }


# ------------------------------------------------------------------ numerical
class LiuSolver:
    """Vertex-centred aquifers + aquisalt aquitard columns, fully implicit per step."""

    def __init__(
        self, p: LiuParameters, length: float, dx: float, sublayers: int, scheme: str, theta_time: float
    ) -> None:
        self.p = p
        self.theta_time = float(theta_time)  # 1: implicit Euler, 0.5: Crank-Nicolson (aquifers only)
        self.dx = dx
        count = int(round(length / dx))
        if abs(count * dx - length) > 1e-9 * length:
            raise ValueError("domain length must be a multiple of dx")
        self.x = dx * np.arange(1, count + 1)  # unknown nodes; node 0 (x = 0) is Dirichlet
        self.n = count
        self.M = int(sublayers)
        self.scheme = scheme
        ones = np.ones(count)
        self.qL = p.theta_a * p.va_m_per_day * ones
        self.nprime = p.theta_a * ones
        self.bprime = p.ba_m * ones
        self.alpha = 0.0 * ones
        self.dstar = p.Da_m2_per_day * ones
        self.c1 = np.zeros(count)
        self.c2 = np.zeros(count)
        self.cprime = np.zeros((count, self.M))
        self._cache: dict[float, Any] = {}

    def _aquifer_operator(self, D: float, v: float):
        """theta b * (D C'' - v C') as a matrix on the unknown nodes plus inlet coefficient."""
        n, dx = self.n, self.dx
        lower = np.full(n - 1, D / dx**2 + v / (2 * dx))
        upper = np.full(n - 1, D / dx**2 - v / (2 * dx))
        main = np.full(n, -2 * D / dx**2)
        # Last node: zero gradient (ghost node C_{N+1} = C_{N-1}).
        lower[-1] = 2 * D / dx**2
        inlet = D / dx**2 + v / (2 * dx)  # coefficient of C(0) in the first equation
        return diags([lower, main, upper], [-1, 0, 1], format="csc"), inlet

    def _system(self, dt: float):
        if dt in self._cache:
            return self._cache[dt]
        p = self.p
        scale = p.theta * p.b_m
        op = column_operator(self.qL, self.nprime, self.bprime, self.alpha, self.dstar, self.M, dt, self.scheme)
        cond = condense(op, self.cprime)  # a, b and the J coefficients do not depend on c'^n
        L1, inlet1 = self._aquifer_operator(p.D1_m2_per_day, p.v1_m_per_day)
        L2, inlet2 = self._aquifer_operator(p.D2_m2_per_day, p.v2_m_per_day)
        I = diags(np.ones(self.n), format="csc")
        w = self.theta_time
        A11 = scale / dt * I - w * scale * L1 + diags(cond.top_c1)
        A12 = diags(cond.top_c2)
        A21 = -diags(cond.bottom_c1)
        A22 = scale / dt * I - w * scale * L2 - diags(cond.bottom_c2)
        matrix = csc_matrix(bmat([[A11, A12], [A21, A22]]))
        explicit = ((1.0 - w) * scale * L1, (1.0 - w) * scale * L2)
        entry = (op, splu(matrix), scale * inlet1, scale * inlet2, explicit)
        self._cache[dt] = entry
        return entry

    def advance(self, dt: float) -> None:
        p = self.p
        scale = p.theta * p.b_m
        op, lu, inlet1, inlet2, (E1, E2) = self._system(dt)
        cond = condense(op, self.cprime)
        # Aquifer operators: theta-weighted in time; the inlet values are constant.
        rhs1 = scale / dt * self.c1 + E1 @ self.c1 - cond.top_constant
        rhs2 = scale / dt * self.c2 + E2 @ self.c2 + cond.bottom_constant
        rhs1[0] += inlet1 * p.C0
        rhs2[0] += inlet2 * 0.0
        solution = lu.solve(np.concatenate((rhs1, rhs2)))
        self.c1 = solution[: self.n]
        self.c2 = solution[self.n :]
        self.cprime = cond.a * self.c1[:, None] + cond.b * self.c2[:, None] + cond.g

    def values_at(self, points) -> np.ndarray:
        index = [int(round(x / self.dx)) - 1 for x in points]
        for x, i in zip(points, index):
            if abs(self.x[i] - x) > 1e-9:
                raise ValueError(f"point {x} is not a grid node")
        return np.stack((self.c1[index], self.c2[index]))


def run_numerical(p, config, dx, M, refinement, scheme) -> np.ndarray:
    settings = config["numerical"]
    steps = step_sequence(config["output_days"], refinement=refinement, **_steps(settings))
    solver = LiuSolver(p, settings["domain_length_m"], dx, M, scheme, settings["aquifer_theta_time"])
    out = []
    for dt, _, is_output in steps:
        solver.advance(dt)
        if is_output:
            out.append(solver.values_at(config["points_m"]))
    return np.asarray(out)  # (time, layer, point)


def _steps(settings):
    s = settings["time_steps"]
    return {"first_step": s["first_step_day"], "growth": s["growth_ratio"], "max_step": s["max_step_day"]}


def error_summary(values: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    error = values - reference
    c2_scale = float(np.max(np.abs(reference[:, 1, :])))
    return {
        "C1_max_abs_err": float(np.max(np.abs(error[:, 0, :]))),
        "C2_max_abs_err": float(np.max(np.abs(error[:, 1, :]))),
        "C2_max_rel_err_to_max_reference_C2": float(np.max(np.abs(error[:, 1, :])) / c2_scale),
        "C1_abs_err": error[:, 0, :].tolist(),
        "C2_abs_err": error[:, 1, :].tolist(),
    }


def family(p, config, reference, name, values, logger) -> dict[str, Any]:
    settings = config["numerical"]
    fine = settings["fine"]
    rows = []
    solutions = []
    schemes = settings["schemes"] if name == "M" else [settings["default_scheme"]]
    result: dict[str, Any] = {}
    for scheme in schemes:
        rows = []
        solutions = []
        for value in values:
            args = {"dx": fine["dx_m"], "M": fine["M"], "refinement": fine["refinement"]}
            args[{"dx": "dx", "M": "M", "tau": "refinement"}[name]] = value
            start = time.perf_counter()
            numerical = run_numerical(p, config, scheme=scheme, **args)
            row = {"scheme": scheme, **args, **error_summary(numerical, reference)}
            note(
                logger,
                f"T1 {name}={value} scheme={scheme}: C1 err {row['C1_max_abs_err']:.3e}, "
                f"C2 err {row['C2_max_abs_err']:.3e} ({time.perf_counter() - start:.1f} s)",
            )
            rows.append(row)
            solutions.append(numerical)
        # Orders against the reference and from successive differences.
        for key, layer in (("C1", 0), ("C2", 1)):
            orders = observed_orders([r[f"{key}_max_abs_err"] for r in rows])
            successive = [None] + [
                float(np.max(np.abs(b[:, layer, :] - a[:, layer, :]))) for a, b in zip(solutions[:-1], solutions[1:])
            ]
            succ_orders = [None] + observed_orders(successive[1:])
            for r, o, d, so in zip(rows, orders, successive, succ_orders):
                r[f"{key}_order_vs_reference"] = o
                r[f"{key}_max_change_from_previous"] = d
                r[f"{key}_order_successive"] = so
        result[scheme] = rows
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="T1: Liu-Yeh-Yeh type reference and aquisalt aquitard column.")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t1_liu.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t1_liu.log")
    args = parser.parse_args()
    started = time.perf_counter()
    config = load("t1_liu.json")
    logger = logger_for("t1", args.log)
    try:
        p = parameters(config)
        times = config["output_days"]
        points = config["points_m"]
        ref = reference_values(p, points, times, config["laplace"])
        note(logger, f"T1 reference: de Hoog - Euler max {ref['dehoog_minus_euler_max_abs']:.3e}")
        reference = ref["values"]
        # Tang et al. (1981) limit: va = 0, ba large.
        tang = config["tang_limit"]
        pt = parameters(config, ba_m=tang["ba_m"], va_m_per_s=tang["va_m_per_s"])
        xt = np.asarray(tang["points_m"], dtype=float)
        general = laplace.invert(lambda s: transform(s, xt, pt), times, "dehoog", terms=config["laplace"]["dehoog_terms"])
        tang_values = laplace.invert(
            lambda s: tang_1981_transform(
                s, xt, pt.v1_m_per_day, pt.D1_m2_per_day, pt.theta, pt.b_m, pt.theta_a, pt.Da_m2_per_day, pt.C0
            ),
            times,
            "dehoog",
            terms=config["laplace"]["dehoog_terms"],
        )
        tang_result = {
            "general_reference_C1": general[:, 0, :].tolist(),
            "general_reference_C2": general[:, 1, :].tolist(),
            "tang_1981_C1": tang_values.tolist(),
            "max_abs_difference_C1": float(np.max(np.abs(general[:, 0, :] - tang_values))),
            "max_abs_C2": float(np.max(np.abs(general[:, 1, :]))),
        }
        note(logger, f"T1 Tang limit: max |general - Tang| = {tang_result['max_abs_difference_C1']:.3e}")
        settings = config["numerical"]
        families = {
            "dx": family(p, config, reference, "dx", settings["dx_family_m"], logger),
            "M": family(p, config, reference, "M", settings["M_family"], logger),
            "tau": family(p, config, reference, "tau", settings["refinement_family"], logger),
        }
        check = settings["finest_check"]
        start = time.perf_counter()
        finest = run_numerical(
            p, config, check["dx_m"], check["M"], check["refinement"], settings["default_scheme"]
        )
        finest_check = {**check, "scheme": settings["default_scheme"], **error_summary(finest, reference)}
        note(
            logger,
            f"T1 finest check: C1 err {finest_check['C1_max_abs_err']:.3e}, "
            f"C2 err {finest_check['C2_max_abs_err']:.3e} ({time.perf_counter() - start:.1f} s)",
        )
        result = {
            "description": "T1 Liu-Yeh-Yeh type: C/C0 at points_m and output_days; errors are numerical minus reference",
            "times_day": times,
            "points_m": points,
            "derived_parameters": p.__dict__,
            "aquitard_peclet": p.va_m_per_day * p.ba_m / p.Da_m2_per_day,
            "reference": {
                "C1_over_C0": reference[:, 0, :].tolist(),
                "C2_over_C0": reference[:, 1, :].tolist(),
                **{k: v for k, v in ref.items() if k != "values"},
            },
            "tang_1981_limit": tang_result,
            "families": families,
            "finest_check": finest_check,
            "min_numerical_C1_finest": float(np.min(finest[:, 0, :])),
            "min_numerical_C2_finest": float(np.min(finest[:, 1, :])),
            "error_definitions": {
                "C1_max_abs_err": "max over points and times of |C1_num - C1_ref| / C0",
                "C2_max_rel_err_to_max_reference_C2": "max |C2_num - C2_ref| / max C2_ref (all points and times)",
                "order_vs_reference": "log2(e_coarse / e_fine) between consecutive family members",
                "order_successive": "log2(d_prev / d) with d = max |u_h - u_2h| (Richardson, three grids)",
            },
        }
        save(args.json, result, config, started)
        note(logger, f"T1 written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
