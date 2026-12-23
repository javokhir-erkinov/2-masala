"""Check of the sublayer rule against the exact Laplace solution of the column.

Column (``configs/m_rule_laplace.json``): c' = 0 at t = 0, c1 and c2 switched on
at t = 0+, constant qL. Exact top flux: J+(s) = a11(s) c1 / s + a12(s) c2 / s
(``aquisalt.reference.aquitard``).

Numerical top flux without any time-step error: the ``aquisalt`` column operator
(``column_operator`` with dt = inf, i.e. without the storage term) gives the
semi-discrete system  n' delta dc/dt = -K c + f;  in the Laplace domain
(s n' delta + K) c = f, solved with ``thomas_solve`` for complex s and inverted
with de Hoog. Its difference to the exact flux is the spatial (M) error alone.
A time-discrete run (implicit Euler, as in the solver) is added for one scheme.

Output: results/json/m_rule_laplace.json, results/log/m_rule_laplace.log.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from aquisalt.aquitard_column import column_operator, condense, thomas_solve
from aquisalt.reference import aquitard, laplace

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save


def flux_from_peclet(column: dict[str, Any], peclet: float) -> float:
    """qL with |qL| b' / (alpha'_z |qL| + n' D'*) = Pe' (as in salt_column_2a)."""
    n, dstar = column["nprime"], column["Dprime_star_m2_per_day"]
    return peclet * n * dstar / (column["bprime_m"] - peclet * column["alphaprime_z_m"])


def product_of(column: dict[str, Any], qL: float) -> float:
    return column["alphaprime_z_m"] * abs(qL) + column["nprime"] * column["Dprime_star_m2_per_day"]


def exact_top_flux(column, qL, times, lap) -> dict[str, np.ndarray]:
    n, b = column["nprime"], column["bprime_m"]
    E = product_of(column, qL)
    c1, c2 = column["c1_g_per_l"], column["c2_g_per_l"]

    def F(s):
        a11, a12, _, _ = aquitard.flux_coefficients(s, n, E, qL, b)
        return (a11 * c1 + a12 * c2) / s

    primary = laplace.invert(F, times, "dehoog", terms=lap["dehoog_terms"])
    check = laplace.invert(F, times, "euler", terms=lap["euler_terms"])
    return {"values": primary, "dehoog_minus_euler_max_rel": float(np.max(np.abs(primary - check) / np.abs(primary)))}


def semidiscrete_top_flux(column, qL, M, scheme, times, lap) -> np.ndarray:
    one = np.ones(1)
    n, b = column["nprime"], column["bprime_m"]
    op = column_operator(
        qL * one,
        n * one,
        b * one,
        column["alphaprime_z_m"] * one,
        column["Dprime_star_m2_per_day"] * one,
        int(M),
        math.inf,
        scheme,
    )
    delta = b / M
    c1, c2 = column["c1_g_per_l"], column["c2_g_per_l"]

    def F(s):
        s = np.asarray(s, dtype=complex)
        k = s.size
        lower = np.repeat(op.lower, k, axis=0).astype(complex)
        upper = np.repeat(op.upper, k, axis=0).astype(complex)
        diagonal = np.repeat(op.diagonal, k, axis=0) + (n * delta * s)[:, None]
        rhs = np.zeros((k, int(M)), dtype=complex)
        rhs[:, 0] += op.top_forward[0] * c1 / s
        rhs[:, -1] += op.bottom_backward[0] * c2 / s
        c = thomas_solve(lower, diagonal, upper, rhs)
        return op.top_forward[0] * c1 / s - op.top_backward[0] * c[:, 0]

    return laplace.invert(F, times, "dehoog", terms=lap["dehoog_terms"])


def scan_list(scan: dict[str, Any]) -> list[int]:
    values = list(range(1, int(scan["all_integers_up_to"]) + 1))
    m = values[-1]
    while m < int(scan["limit"]):
        m = min(int(scan["limit"]), max(m + 1, int(math.ceil(m * float(scan["then_ratio"])))))
        values.append(m)
    return values


def time_discrete_top_flux(column, qL, M, scheme, td, times_over_td, steps_cfg) -> list[float]:
    one = np.ones(1)
    n, b = column["nprime"], column["bprime_m"]
    args = (qL * one, n * one, b * one, column["alphaprime_z_m"] * one, column["Dprime_star_m2_per_day"] * one, int(M))
    profile = np.full((1, int(M)), float(column["initial_cprime_g_per_l"]))
    c1 = np.array([column["c1_g_per_l"]])
    c2 = np.array([column["c2_g_per_l"]])
    out = []
    t = 0.0
    dt = steps_cfg["first"] * td
    cache: dict[float, Any] = {}
    for target in times_over_td:
        end = target * td
        while t < end * (1.0 - 1e-13):
            step = min(dt, steps_cfg["max"] * td, end - t)
            op = cache.get(step)
            if op is None:
                op = column_operator(*args, step, scheme)
                if len(cache) < 4096:
                    cache[step] = op
            cond = condense(op, profile)
            profile = cond.a * c1[:, None] + cond.b * c2[:, None] + cond.g
            t = end if step == end - t else t + step
            dt = min(dt * steps_cfg["growth_ratio"], steps_cfg["max"] * td)
        top = op.top_forward * c1 - op.top_backward * profile[:, 0]
        out.append(float(top[0]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Check of the 2a sublayer rule against the Laplace solution.")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "m_rule_laplace.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "m_rule_laplace.log")
    args = parser.parse_args()
    started = time.perf_counter()
    config = load("m_rule_laplace.json")
    logger = logger_for("m_rule", args.log)
    try:
        column = config["column"]
        lap = config["laplace"]
        tolerance = float(config["tolerance_J_top_relative"])
        ratios = [float(v) for v in config["t_over_td"]]
        candidates = scan_list(config["M_scan"])
        C_2a = float(config["coefficient_2a"])
        cases = []
        for peclet in config["peclet_values"]:
            qL = flux_from_peclet(column, float(peclet))
            E = product_of(column, qL)
            td = column["nprime"] * column["bprime_m"] ** 2 / E
            times = [r * td for r in ratios]
            exact = exact_top_flux(column, qL, times, lap)
            reference = exact["values"]
            per_scheme = {}
            for scheme in config["schemes"]:
                errors = np.empty((len(candidates), len(ratios)))
                for i, M in enumerate(candidates):
                    errors[i] = (semidiscrete_top_flux(column, qL, M, scheme, times, lap) - reference) / reference
                passing = np.abs(errors) < tolerance
                needed = []
                for j, ratio in enumerate(ratios):
                    robust = None
                    for i in range(len(candidates)):
                        if np.all(passing[i:, j]):
                            robust = candidates[i]
                            break
                    first = next((candidates[i] for i in range(len(candidates)) if passing[i, j]), None)
                    rule_M = max(1, math.ceil(peclet / 4.0), math.ceil(C_2a / math.sqrt(ratio)))
                    rule_error = float(errors[candidates.index(rule_M), j]) if rule_M in candidates else None
                    needed.append(
                        {
                            "t_over_td": ratio,
                            "robust_minimum_M": robust,
                            "first_passing_M": first,
                            "rule_2a_M": rule_M,
                            "rule_2a_satisfied": robust is not None and rule_M >= robust,
                            "J_top_rel_err_at_rule_M": rule_error,
                            "coefficient_needed_gt": (
                                (robust - 1) * math.sqrt(ratio)
                                if robust is not None and robust > max(1, math.ceil(peclet / 4.0))
                                else 0.0
                            ),
                        }
                    )
                note(
                    logger,
                    f"Pe'={peclet} {scheme}: robust M = {[n['robust_minimum_M'] for n in needed]} "
                    f"rule = {[n['rule_2a_M'] for n in needed]}",
                )
                table_M = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
                per_scheme[scheme] = {
                    "minimum_M": needed,
                    "J_top_rel_err_selected_M": {
                        str(M): errors[candidates.index(M)].tolist() for M in table_M if M in candidates
                    },
                }
            # Time-discrete check (implicit Euler as in the solver) at the rule M.
            check = config["time_discrete_check"]
            scheme = check["scheme"]
            discrete = []
            for j, ratio in enumerate(ratios):
                M = max(1, math.ceil(peclet / 4.0), math.ceil(C_2a / math.sqrt(ratio)))
                semi = float(semidiscrete_top_flux(column, qL, M, scheme, [times[j]], lap)[0])
                coarse = time_discrete_top_flux(column, qL, M, scheme, td, [ratio], check["time_steps_t_over_td"])[0]
                fine = time_discrete_top_flux(column, qL, M, scheme, td, [ratio], check["fine_time_steps_t_over_td"])[0]
                discrete.append(
                    {
                        "t_over_td": ratio,
                        "M": M,
                        "semidiscrete_rel_err": (semi - reference[j]) / reference[j],
                        "time_discrete_rel_err": (coarse - reference[j]) / reference[j],
                        "time_discrete_fine_steps_rel_err": (fine - reference[j]) / reference[j],
                    }
                )
            cases.append(
                {
                    "peclet_prime": float(peclet),
                    "qL_m_per_day": qL,
                    "td_day": td,
                    "exact_J_top_g_per_m2_day": reference.tolist(),
                    "exact_dehoog_minus_euler_max_rel": exact["dehoog_minus_euler_max_rel"],
                    "schemes": per_scheme,
                    "time_discrete_check": {"scheme": scheme, "rows": discrete},
                }
            )
        summary = {}
        for scheme in config["schemes"]:
            needed = [n for c in cases for n in c["schemes"][scheme]["minimum_M"]]
            summary[scheme] = {
                "coefficient_needed_gt": max(n["coefficient_needed_gt"] for n in needed),
                "rule_2a_satisfied_all": all(n["rule_2a_satisfied"] for n in needed),
                "violations": [
                    {"peclet_prime": c["peclet_prime"], **n}
                    for c in cases
                    for n in c["schemes"][scheme]["minimum_M"]
                    if not n["rule_2a_satisfied"]
                ],
            }
        result = {
            "description": (
                "J_top relative error of the semi-discrete aquisalt column (no time-step error) against the "
                "exact Laplace solution; robust_minimum_M = smallest scanned M from which all larger scanned M pass"
            ),
            "M_candidates": candidates,
            "cases": cases,
            "summary": summary,
        }
        save(args.json, result, config, started)
        note(logger, f"M rule written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
