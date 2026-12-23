"""Aquitard column schemes (upwind, samarskii, exponential) compared.

Writes ``results/json/salt_2a_column.json``. Inputs come from
``configs/salt_column_2a.json``, ``configs/salt_sign_*.json`` and the other salt
configurations; the scheme is a numerical flag (``transport.aquitard_scheme``)
switched with ``salt_checks.transport_overrides``. The standard scheme stays upwind.
"""

from __future__ import annotations

import json
import logging
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import __version__ as scipy_version
from scipy.linalg import solve_banded

from .aquitard_column import AQUITARD_SCHEMES, column_operator, steady_flux, steady_profile
from .coupling import run_coupled
from .flow import _git_commit, step_plan
from . import salt_checks
from .salt_checks import CONFIGS, ROOT, transport_overrides


LOGGER: logging.Logger | None = None


def _note(message: str) -> None:
    if LOGGER is not None:
        LOGGER.info(message)


def _settings(name: str = "salt_column_2a.json") -> dict[str, Any]:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))["column"]


def _single(settings: dict[str, Any], qL: float, count: int, dt_day: float, scheme: str):
    values = [
        np.array([float(v)])
        for v in (
            qL,
            settings["nprime"],
            settings["bprime_m"],
            settings["alphaprime_z_m"],
            settings["Dprime_star_m2_per_day"],
        )
    ]
    return column_operator(*values, count, dt_day, scheme=scheme)


def _banded(operator) -> np.ndarray:
    count = operator.diagonal.shape[1]
    bands = np.zeros((3, count))
    bands[1] = operator.diagonal[0]
    if count > 1:
        bands[0, 1:] = operator.upper[0, :-1]
        bands[2, :-1] = operator.lower[0, 1:]
    return bands


def _peclet_to_flux(settings: dict[str, Any], peclet: float) -> float:
    bprime = float(settings["bprime_m"])
    alpha = float(settings["alphaprime_z_m"])
    if peclet * alpha >= bprime:
        raise ValueError("Pe' cannot exceed b'/alpha'_z")
    return peclet * float(settings["nprime"]) * float(settings["Dprime_star_m2_per_day"]) / (
        bprime - peclet * alpha
    )


def steady_column(settings: dict[str, Any], qL: float, count: int, scheme: str):
    """Steady profile and the two boundary fluxes for fixed c1, c2."""
    c1 = float(settings["c1_g_per_l"])
    c2 = float(settings["c2_g_per_l"])
    operator = _single(settings, qL, count, math.inf, scheme)
    rhs = np.zeros(count)
    rhs[0] += operator.top_forward[0] * c1
    rhs[-1] += operator.bottom_backward[0] * c2
    profile = solve_banded((1, 1), _banded(operator), rhs)
    top = operator.top_forward[0] * c1 - operator.top_backward[0] * profile[0]
    bottom = operator.bottom_forward[0] * profile[-1] - operator.bottom_backward[0] * c2
    return profile, float(top), float(bottom)


# ------------------------------------------------------------- steady
def steady_tables(settings: dict[str, Any]) -> dict[str, Any]:
    bprime = float(settings["bprime_m"])
    c1 = float(settings["c1_g_per_l"])
    c2 = float(settings["c2_g_per_l"])
    counts = [int(v) for v in settings["sublayer_counts"]]
    tolerance = float(settings["flux_tolerance_for_minimum_M"])
    limit = int(settings["minimum_M_search_limit"])
    result: dict[str, Any] = {}
    for scheme in settings["schemes"]:
        cases = []
        for peclet in settings["peclet_values"]:
            peclet = float(peclet)
            qL = _peclet_to_flux(settings, peclet)
            exact = steady_flux(qL, c1, c2, peclet)
            rows = []
            for count in counts:
                profile, top, bottom = steady_column(settings, qL, count, scheme)
                centres = (np.arange(count) + 0.5) * bprime / count
                rows.append(
                    {
                        "M": count,
                        "J_top_relative_error": (top - exact) / exact,
                        "J_bottom_relative_error": (bottom - exact) / exact,
                        "profile_max_abs_error_g_per_l": float(
                            np.max(np.abs(profile - steady_profile(centres, bprime, c1, c2, peclet)))
                        ),
                    }
                )
            for coarse, fine in zip(rows[:-1], rows[1:]):
                ratio = math.log(fine["M"] / coarse["M"])
                ej_c, ej_f = abs(coarse["J_top_relative_error"]), abs(fine["J_top_relative_error"])
                fine["order_J"] = (
                    math.log(ej_c / ej_f) / ratio
                    if min(ej_c, ej_f) > salt_checks.ROUNDING_FLOOR
                    else None
                )
                ep_c = coarse["profile_max_abs_error_g_per_l"]
                ep_f = fine["profile_max_abs_error_g_per_l"]
                fine["order_profile"] = (
                    math.log(ep_c / ep_f) / ratio if min(ep_c, ep_f) > salt_checks.ROUNDING_FLOOR else None
                )
            # Smallest M with |J error| < tolerance: first M, and the M from which on
            # every larger M up to the search limit also satisfies it.
            errors = np.array(
                [abs(steady_column(settings, qL, m, scheme)[1] - exact) / exact for m in range(1, limit + 1)]
            )
            passing = errors < tolerance
            first = int(np.argmax(passing)) + 1 if passing.any() else None
            failing = np.flatnonzero(~passing)
            from_on = (int(failing[-1]) + 2 if failing.size else 1) if passing[-1] else None
            cases.append(
                {
                    "peclet_prime": peclet,
                    "qL_m_per_day": qL,
                    "exact_J_g_per_m2_day": exact,
                    "rows": rows,
                    "max_abs_J_relative_error_M1_to_limit": float(np.max(errors)),
                    "first_M_with_J_error_below_tolerance": first,
                    "M_from_which_all_below_tolerance": from_on,
                }
            )
        result[scheme] = cases
    result["tolerance"] = tolerance
    result["search_limit_M"] = limit
    return result


# ---------------------------------------------------------- transient
def _transient_run(
    settings: dict[str, Any], qL: float, count: int, scheme: str, steps: dict[str, Any], td: float
) -> list[dict[str, Any]]:
    transient = settings["transient"]
    c1 = float(settings["c1_g_per_l"])
    c2 = float(settings["c2_g_per_l"])
    outputs = [float(v) * td for v in transient["output_t_over_td"]]
    plan = step_plan(
        {
            "output_days": outputs,
            "max_step_day": float(steps["max_step_t_over_td"]) * td,
            "step_schedule": {
                "type": "geometric",
                "first_step_day": float(steps["first_step_t_over_td"]) * td,
                "growth_ratio": float(steps["growth_ratio"]),
            },
        }
    )
    profile = np.full(count, float(transient["initial_cprime_g_per_l"]))
    steady = _single(settings, qL, count, math.inf, scheme)
    bands = _banded(steady)
    records = []
    nprime = float(settings["nprime"])
    delta = float(settings["bprime_m"]) / count
    for dt, end in plan:
        storage = nprime * delta / dt
        step_bands = bands.copy()
        step_bands[1] += storage
        rhs = storage * profile
        rhs[0] += steady.top_forward[0] * c1
        rhs[-1] += steady.bottom_backward[0] * c2
        profile = solve_banded((1, 1), step_bands, rhs)
        if end in outputs:
            records.append(
                {
                    "t_over_td": float(transient["output_t_over_td"][outputs.index(end)]),
                    "profile": profile.copy(),
                    "J_top": float(steady.top_forward[0] * c1 - steady.top_backward[0] * profile[0]),
                    "J_bottom": float(
                        steady.bottom_forward[0] * profile[-1] - steady.bottom_backward[0] * c2
                    ),
                }
            )
    return records


def transient_tables(settings: dict[str, Any]) -> dict[str, Any]:
    transient = settings["transient"]
    bprime = float(settings["bprime_m"])
    nprime = float(settings["nprime"])
    c1 = float(settings["c1_g_per_l"])
    c2 = float(settings["c2_g_per_l"])
    reference_count = int(transient["reference_sublayers"])
    counts = [int(v) for v in settings["sublayer_counts"]]
    result: dict[str, Any] = {
        "reference": (
            "numerical reference: samarskii scheme, M = reference_sublayers, fine_time_steps; "
            "differences from the other schemes at the same M and time step are given separately"
        ),
        "cases": [],
    }
    for peclet in transient["peclet_values"]:
        peclet = float(peclet)
        qL = _peclet_to_flux(settings, peclet)
        product = float(settings["alphaprime_z_m"]) * abs(qL) + nprime * float(
            settings["Dprime_star_m2_per_day"]
        )
        td = nprime * bprime**2 / product  # = b'^2 / D'_z
        steady_J = steady_flux(qL, c1, c2, peclet)
        fine = transient["fine_time_steps"]
        coarse_steps = transient["time_steps"]
        _note(f"transient Pe'={peclet}: references (M={reference_count})")
        references = {
            scheme: _transient_run(settings, qL, reference_count, scheme, fine, td)
            for scheme in AQUITARD_SCHEMES
        }
        reference = references["samarskii"]
        reference_coarse_dt = _transient_run(settings, qL, reference_count, "samarskii", coarse_steps, td)
        ref_centres = (np.arange(reference_count) + 0.5) * bprime / reference_count
        reference_spread = []
        for k, record in enumerate(reference):
            reference_spread.append(
                {
                    "t_over_td": record["t_over_td"],
                    "J_top_g_per_m2_day": record["J_top"],
                    "J_bottom_g_per_m2_day": record["J_bottom"],
                    "rel_J_top_difference_to_reference_same_M": {
                        s: abs(references[s][k]["J_top"] - record["J_top"]) / abs(record["J_top"])
                        for s in AQUITARD_SCHEMES
                    },
                    "profile_max_difference_to_reference_same_M_g_per_l": {
                        s: float(np.max(np.abs(references[s][k]["profile"] - record["profile"])))
                        for s in AQUITARD_SCHEMES
                    },
                    "time_step_J_top_relative_difference": abs(
                        reference_coarse_dt[k]["J_top"] - record["J_top"]
                    )
                    / abs(record["J_top"]),
                    "time_step_profile_max_difference_g_per_l": float(
                        np.max(np.abs(reference_coarse_dt[k]["profile"] - record["profile"]))
                    ),
                }
            )
        rows = []
        for scheme in settings["schemes"]:
            for count in counts:
                runs = _transient_run(settings, qL, count, scheme, fine, td)
                centres = (np.arange(count) + 0.5) * bprime / count
                for run, ref in zip(runs, reference):
                    rows.append(
                        {
                            "scheme": scheme,
                            "M": count,
                            "t_over_td": run["t_over_td"],
                            "J_top_relative_error": (run["J_top"] - ref["J_top"]) / ref["J_top"],
                            "J_bottom_error_over_steady_J": (run["J_bottom"] - ref["J_bottom"]) / steady_J,
                            "profile_max_abs_error_g_per_l": float(
                                np.max(np.abs(run["profile"] - np.interp(centres, ref_centres, ref["profile"])))
                            ),
                        }
                    )
        tolerance = float(settings["flux_tolerance_for_minimum_M"])
        minimum_M: dict[str, dict[str, Any]] = {}
        for scheme in settings["schemes"]:
            minimum_M[scheme] = {}
            for t_over_td in transient["output_t_over_td"]:
                ordered = sorted(
                    (r for r in rows if r["scheme"] == scheme and r["t_over_td"] == float(t_over_td)),
                    key=lambda r: r["M"],
                )
                passing = [abs(r["J_top_relative_error"]) < tolerance for r in ordered]
                found = None
                for index in range(len(ordered)):
                    if all(passing[index:]):
                        found = ordered[index]["M"]
                        break
                minimum_M[scheme][str(t_over_td)] = found
        result["cases"].append(
            {
                "minimum_tested_M_with_J_top_error_below_tolerance": minimum_M,
                "peclet_prime": peclet,
                "qL_m_per_day": qL,
                "td_day": td,
                "steady_J_g_per_m2_day": steady_J,
                "reference_checks": reference_spread,
                "rows": rows,
            }
        )
    return result


# ------------------------------------------- coupled checks per scheme
def scheme_properties() -> dict[str, Any]:
    """T13, constant concentration, sharp front (M-matrix, min c), balance for each scheme."""
    result: dict[str, Any] = {}
    for scheme in AQUITARD_SCHEMES:
        _note(f"coupled checks, aquitard_scheme={scheme}")
        with transport_overrides(aquitard_scheme=scheme):
            t13 = salt_checks.check_t13()
            constant = salt_checks.check_constant()
            front = salt_checks.check_front()
            balance = salt_checks.check_balance(("salt_t13.json", "salt_constant.json", "salt_front.json"))
        steps = front["steps"]
        result[scheme] = {
            "t13_max_relative_difference": t13["max_relative_difference"],
            "t13_J_top_max_relative_difference": t13["J_top_max_relative_difference"],
            "t13_J_bottom_max_relative_difference": t13["J_bottom_max_relative_difference"],
            "constant_max_relative_deviation": constant["consistent"]["max_relative_deviation"],
            "constant_without_S2_term_max_relative_deviation": constant["without_S2_term_in_W2"][
                "max_relative_deviation"
            ],
            "front_min_concentration_g_per_l": front["min_concentration_g_per_l"],
            "front_max_principle_max_violation_g_per_l": front["max_principle_max_violation_g_per_l"],
            "front_positive_off_diagonal_count": front["positive_off_diagonal_count"],
            "front_min_row_dominance_margin": front["min_row_dominance_margin"],
            "front_min_column_dominance_margin": front["min_column_dominance_margin"],
            "front_column_min_diagonal": min(s["column"]["min_diagonal"] for s in steps),
            "front_column_max_off_diagonal": max(s["column"]["max_off_diagonal"] for s in steps),
            "front_block_min_dJtop_dc1": min(s["block_2x2"]["min_dJtop_dc1"] for s in steps),
            "front_block_max_dJtop_dc2": max(s["block_2x2"]["max_dJtop_dc2"] for s in steps),
            "front_block_min_dJbottom_dc1": min(s["block_2x2"]["min_dJbottom_dc1"] for s in steps),
            "front_block_min_minus_dJbottom_dc2": min(
                s["block_2x2"]["min_minus_dJbottom_dc2"] for s in steps
            ),
            "front_min_a_b_g": [
                min(s["block_2x2"]["min_a"] for s in steps),
                min(s["block_2x2"]["min_b"] for s in steps),
                min(s["block_2x2"]["min_g"] for s in steps),
            ],
            "front_downward_sign_ok": all(
                s["of_which_J_top_positive"] == s["cells_qL_positive_c1_gt_c2"] for s in steps
            ),
            "balance": {
                name: {
                    "max_relative_to_total_mass": record["max_relative_residual_to_total_mass"],
                    "max_abs_residual_kg": record["max_abs_residual_kg"],
                }
                for name, record in balance.items()
            },
        }
    return result


# --------------------------------------------------------- sign test
SIGN_CONFIGS = (
    "salt_sign_down_c1high.json",
    "salt_sign_up_c1high.json",
    "salt_sign_down_c2high.json",
    "salt_sign_up_c2high.json",
)


def sign_tests() -> dict[str, Any]:
    """qL > 0 / qL < 0 with c1 > c2 or c2 > c1, in the coupled model and in a steady column."""
    result: dict[str, Any] = {"coupled": [], "steady_column": []}
    for scheme in AQUITARD_SCHEMES:
        for name in SIGN_CONFIGS:
            with transport_overrides(aquitard_scheme=scheme):
                config = salt_checks._load(name)
                run = run_coupled(config, logger=salt_checks._logger(f"{name} [{scheme}]"))
            fields = config["fields"]
            leakance = float(fields["Kprime_m_per_day"]) / float(fields["bprime_m"])
            for output in run["outputs"]:
                h = np.asarray(output["h_m"])
                H = np.asarray(output["H_m"])
                result["coupled"].append(
                    {
                        "scheme": scheme,
                        "config": name,
                        "time_day": output["time_day"],
                        "mean_qL_m_per_day": float(np.mean(leakance * (h - H))),
                        "mean_c1_g_per_l": float(np.mean(output["c1_g_per_l"])),
                        "mean_c2_g_per_l": float(np.mean(output["c2_g_per_l"])),
                        "mean_J_top_g_per_m2_day": float(np.mean(output["J_top_g_per_m2_day"])),
                        "mean_J_bottom_g_per_m2_day": float(np.mean(output["J_bottom_g_per_m2_day"])),
                    }
                )
    # Steady column with the same aquitard data and |qL| = leakance * 0.5 m.
    config = salt_checks._load(SIGN_CONFIGS[0])
    fields = config["fields"]
    transport = config["transport"]["fields"]
    count = int(config["transport"]["aquitard"]["M_min"])
    magnitude = float(fields["Kprime_m_per_day"]) / float(fields["bprime_m"]) * abs(
        float(config["initial"]["h_m"]) - float(config["initial"]["H_m"])
    )
    bprime = float(fields["bprime_m"])
    for qL in (magnitude, -magnitude):
        for c1, c2 in ((1.0, 0.0), (0.0, 1.0)):
            settings = {
                "nprime": transport["nprime"],
                "bprime_m": bprime,
                "alphaprime_z_m": transport["alphaprime_z_m"],
                "Dprime_star_m2_per_day": transport["Dprime_star_m2_per_day"],
                "c1_g_per_l": c1,
                "c2_g_per_l": c2,
            }
            product = float(transport["alphaprime_z_m"]) * abs(qL) + float(transport["nprime"]) * float(
                transport["Dprime_star_m2_per_day"]
            )
            peclet = qL * bprime / product
            exact = qL * (c1 * math.exp(peclet) - c2) / math.expm1(peclet)
            row = {"qL_m_per_day": qL, "c1": c1, "c2": c2, "signed_peclet": peclet, "exact_J": exact}
            for scheme in AQUITARD_SCHEMES:
                row[f"J_{scheme}"] = steady_column(settings, qL, count, scheme)[1]
            result["steady_column"].append(row)
    result["steady_column_M"] = count
    return result


# --------------------------------------------------------------- main
def run_all(logger: logging.Logger | None = None) -> dict[str, Any]:
    global LOGGER
    LOGGER = logger
    salt_checks.LOGGER = logger
    started = time.perf_counter()
    settings = _settings()
    results: dict[str, Any] = {}
    _note("steady column tables")
    results["steady"] = steady_tables(settings)
    _note("transient column tables")
    results["transient"] = transient_tables(settings)
    results["scheme_properties"] = scheme_properties()
    _note("sign tests")
    results["sign_tests"] = sign_tests()
    _note("T14 with three denominators (standard upwind)")
    results["t14_three_denominators"] = {
        name: record["three_denominators"]
        for name, record in salt_checks.check_balance().items()
    }
    names = ["salt_column_2a.json", *SIGN_CONFIGS]
    results["metadata"] = {
        "configurations": {
            name: json.loads((CONFIGS / name).read_text(encoding="utf-8")) for name in names
        },
        "other_configurations": "configs/salt_t13.json, salt_constant*.json, salt_front.json, "
        "salt_evaporation.json, salt_front_refine.json (aquitard_scheme set by transport_overrides)",
        "git_commit": _git_commit(ROOT),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy_version,
        "run_time_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": time.perf_counter() - started,
    }
    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Aquitard column scheme checks.")
    parser.add_argument("--json", type=Path, default=ROOT / "results" / "json" / "salt_2a_column.json")
    parser.add_argument("--log", type=Path, default=ROOT / "results" / "log" / "salt_2a_column.log")
    args = parser.parse_args()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("aquisalt.aquitard_scheme_checks")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(args.log, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        results = run_all(logger)
    finally:
        handler.close()
        logger.removeHandler(handler)
    with args.json.open("w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
