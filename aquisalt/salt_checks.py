"""Property checks of the salt model, written to one JSON file.

Every check reads its inputs from ``configs/salt_*.json`` and computes its numbers
itself; ``tests/test_transport.py`` and ``tests/test_column.py`` call the same
functions and assert the acceptance criteria.
"""

from __future__ import annotations

import json
import logging
import math
import platform
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import __version__ as scipy_version
from scipy.sparse.linalg import spsolve

from .aquitard_column import (
    column_operator,
    column_peclet,
    condense,
    steady_flux,
    steady_profile,
    thomas_solve,
)
from .coupling import run_coupled
from .flow import FlowModel, _git_commit
from .params import load_config
from .transport import TransportModel, assemble_full_system, m_matrix_report


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
# Relative flux errors below this are treated as rounding (no observed order).
ROUNDING_FLOOR = 1e-11


LOGGER: logging.Logger | None = None


TRANSPORT_OVERRIDES: dict[str, Any] = {}


@contextmanager
def transport_overrides(**values: Any):
    """Temporarily set numerical transport flags (e.g. aquitard_scheme) in every loaded config.

    Only numerical switches are meant here; physical parameters stay in the JSON files.
    The applied flags are recorded in ``config["transport"]`` and thus in the metadata.
    """
    previous = dict(TRANSPORT_OVERRIDES)
    TRANSPORT_OVERRIDES.update(values)
    try:
        yield
    finally:
        TRANSPORT_OVERRIDES.clear()
        TRANSPORT_OVERRIDES.update(previous)


def _load(name: str) -> dict[str, Any]:
    config = load_config(CONFIGS / name)
    if TRANSPORT_OVERRIDES and "transport" in config:
        config["transport"].update(TRANSPORT_OVERRIDES)
    return config


def _logger(name: str) -> logging.Logger | None:
    """Step log (sublayer count M, max Pe', balance) of each run goes to the main log."""
    if LOGGER is not None:
        LOGGER.info("run %s", name)
    return LOGGER


def _all_concentrations(model: TransportModel) -> np.ndarray:
    return np.concatenate((model.c1.ravel(), model.c2.ravel(), model.cprime.ravel()))


# ---------------------------------------------------------------- T13
def check_t13(name: str = "salt_t13.json") -> dict[str, Any]:
    """Full (c1, c2, c') system versus the condensed 2x2-block system, one step."""
    config = _load(name)
    flow = FlowModel(config)
    step = next(flow.iterate_steps(transport_fluxes=True))
    full_model = TransportModel(config, flow.grid)
    condensed_model = TransportModel(config, flow.grid)
    result = condensed_model.advance(step, return_system=True)
    system = result["system"]
    operator = system["operator"]
    matrix, rhs = assemble_full_system(full_model, step, operator, system["cprime_old"])
    full = spsolve(matrix.tocsc(), rhs)
    size = flow.grid.size
    count = operator.diagonal.shape[1]
    c1_full, c2_full = full[:size], full[size : 2 * size]
    cprime_full = full[2 * size :].reshape(size, count)
    condensed = np.concatenate(
        (condensed_model.c1.ravel(), condensed_model.c2.ravel(), condensed_model.cprime.ravel())
    )
    difference = np.abs(condensed - full)
    scale = float(np.max(np.abs(full)))
    # J+/J- from the full solution versus the condensed linear expressions.
    condensation = system["condensation"]
    top_full = operator.top_forward * c1_full - operator.top_backward * cprime_full[:, 0]
    bottom_full = operator.bottom_forward * cprime_full[:, -1] - operator.bottom_backward * c2_full
    top_condensed = (
        condensation.top_c1 * c1_full + condensation.top_c2 * c2_full + condensation.top_constant
    )
    bottom_condensed = (
        condensation.bottom_c1 * c1_full
        + condensation.bottom_c2 * c2_full
        + condensation.bottom_constant
    )
    flux_scale = max(float(np.max(np.abs(top_full))), float(np.max(np.abs(bottom_full))), 1e-300)
    qL = step["fluxes"]["qL_m_per_day"]
    return {
        "config": name,
        "grid_shape": list(flow.grid.shape),
        "sublayers": int(count),
        "unknowns_full": int(full.size),
        "unknowns_condensed": int(2 * size),
        "qL_min_m_per_day": float(np.min(qL)),
        "qL_max_m_per_day": float(np.max(qL)),
        "max_abs_difference_g_per_l": float(np.max(difference)),
        "max_relative_difference": float(np.max(difference) / scale),
        "relative_difference_definition": "max|c_condensed - c_full| / max|c_full| over c1, c2, c'",
        "J_top_max_relative_difference": float(
            np.max(np.abs(top_full - top_condensed)) / flux_scale
        ),
        "J_bottom_max_relative_difference": float(
            np.max(np.abs(bottom_full - bottom_condensed)) / flux_scale
        ),
    }


# ------------------------------------------------- constant concentration
def check_constant(
    name: str = "salt_constant.json", broken: str = "salt_constant_inconsistent_W2.json"
) -> dict[str, Any]:
    """c1 = c2 = c' = c_R = c_e = c_Q stays constant only with the consistent W2."""
    result: dict[str, Any] = {}
    for label, config_name in (("consistent", name), ("without_S2_term_in_W2", broken)):
        config = _load(config_name)
        reference = float(config["transport"]["recharge_concentration_g_per_l"])
        deviations: list[float] = []

        def callback(step, salt, model, deviations=deviations, reference=reference) -> None:
            deviations.append(float(np.max(np.abs(_all_concentrations(model) - reference))))

        run = run_coupled(config, logger=_logger(config_name), step_callback=callback)
        steps = run["steps"]
        result[label] = {
            "config": config_name,
            "steps": len(steps),
            "reference_concentration_g_per_l": reference,
            "max_abs_deviation_g_per_l": max(deviations),
            "max_relative_deviation": max(deviations) / reference,
            "final_abs_deviation_g_per_l": deviations[-1],
            "max_salt_relative_balance_residual": max(
                s["salt_balance"]["relative_residual"] for s in steps
            ),
            "max_water_cell_consistency_residual": max(
                s["water_cell_consistency_residual"] for s in steps
            ),
            "aquitard_sublayers": run["aquitard_sublayers"],
            "H_range_m": [
                float(np.min(run["outputs"][-1]["H_m"])),
                float(np.max(run["outputs"][-1]["H_m"])),
            ],
        }
    return result


# ------------------------------------------------------- balance (T14)
def check_balance(
    names: tuple[str, ...] = (
        "salt_t13.json",
        "salt_constant.json",
        "salt_front.json",
        "salt_evaporation.json",
        "salt_front_refine.json",
    ),
) -> dict[str, Any]:
    """Absolute and relative salt balance of every step of several runs."""
    result: dict[str, Any] = {}
    for name in names:
        run = run_coupled(_load(name), logger=_logger(name))
        balances = [s["salt_balance"] for s in run["steps"]]
        worst = max(balances, key=lambda b: b["relative_residual"])
        result[name] = {
            "steps": len(balances),
            "max_abs_residual_kg": max(abs(b["residual_kg"]) for b in balances),
            "max_relative_residual": worst["relative_residual"],
            "max_relative_residual_to_total_mass": max(
                b["relative_residual_to_total_mass"] for b in balances
            ),
            "min_wells_extracted_salt_kg_per_step": min(
                b["wells_extracted_salt_kg"] for b in balances
            ),
            "reference_at_max": worst["reference_kg"],
            "reference_definition_at_max": worst["reference_definition"],
            "total_wells_extracted_salt_kg": sum(b["wells_extracted_salt_kg"] for b in balances),
            "total_recharge_salt_kg": sum(b["recharge_salt_kg"] for b in balances),
            "total_boundary_inflow_salt_kg": sum(b["boundary_inflow_salt_kg"] for b in balances),
            "aquitard_sublayers_final": run["aquitard_sublayers"],
            "aquitard_sublayers_minimum": int(_load(name)["transport"]["aquitard"]["M_min"]),
            "aquitard_max_peclet_prime": run["aquitard_max_peclet_prime"],
        }
        # 2a: the same residuals with three denominators.
        cumulative = [s["salt_balance_cumulative"] for s in run["steps"]]
        to_cumulative = [
            c["relative_residual_to_cumulative_wells"]
            for c in cumulative
            if c["relative_residual_to_cumulative_wells"] is not None
        ]
        per_step_wells = [
            abs(b["residual_kg"]) / b["wells_extracted_salt_kg"]
            for b in balances
            if b["wells_extracted_salt_kg"] > 0
        ]
        final = cumulative[-1]
        result[name]["three_denominators"] = {
            "max_relative_to_step_well_salt": max(per_step_wells) if per_step_wells else None,
            "max_relative_to_cumulative_well_salt": max(to_cumulative) if to_cumulative else None,
            "max_relative_to_total_mass": result[name]["max_relative_residual_to_total_mass"],
            "final_cumulative_residual_kg": final["cumulative_residual_kg"],
            "final_cumulative_well_salt_kg": final["cumulative_wells_extracted_salt_kg"],
            "final_abs_cumulative_residual_over_cumulative_well_salt": (
                abs(final["cumulative_residual_kg"]) / final["cumulative_wells_extracted_salt_kg"]
                if final["cumulative_wells_extracted_salt_kg"] > 0
                else None
            ),
            "definitions": {
                "step": "|R_n| / (salt extracted by wells in step n)",
                "cumulative": "|R_n| / (salt extracted by wells from t=0 to step n)",
                "total_mass": "|R_n| / (total salt mass at time n+1)",
            },
        }
    return result


# ------------------------------- nonnegativity, M-matrix, maximum principle
def _bounds_sources(config: dict[str, Any]) -> list[float]:
    transport = config["transport"]
    values = [float(transport["recharge_concentration_g_per_l"])]
    values += [float(v) for v in transport["boundary_inflow_concentration_g_per_l"].values()]
    if any(float(w["rate_m3_per_day"]) < 0 for w in config["forcing"].get("wells", [])):
        values.append(float(transport["injection_concentration_g_per_l"]))
    return values


def check_front(name: str = "salt_front.json") -> dict[str, Any]:
    """Sharp front, tau = 100 days: min c, M-matrix of every step, maximum principle."""
    config = _load(name)
    sources = _bounds_sources(config)
    records: list[dict[str, Any]] = []

    def callback(step, salt, model) -> None:
        system = salt["system"]
        report = m_matrix_report(system["matrix"])
        condensation = system["condensation"]
        operator = system["operator"]
        lower_bound = min([salt["previous_min_g_per_l"]] + sources)
        upper_bound = max([salt["previous_max_g_per_l"]] + sources)
        # Physical sign (rules 7): qL > 0 and c1 > c2 must give a downward salt flux J+ > 0.
        qL = step["fluxes"]["qL_m_per_day"].ravel()
        c1, c2 = model.c1.ravel(), model.c2.ravel()
        top = salt["J_top_g_per_m2_day"]
        downward = (qL > 0) & (c1 > c2)
        records.append(
            {
                "time_day": salt["time_day"],
                "min_concentration_g_per_l": salt["min_concentration_g_per_l"],
                "max_concentration_g_per_l": salt["max_concentration_g_per_l"],
                "cells_qL_positive_c1_gt_c2": int(np.count_nonzero(downward)),
                "of_which_J_top_positive": int(np.count_nonzero(downward & (top > 0))),
                "cells_qL_negative": int(np.count_nonzero(qL < 0)),
                "max_J_top_where_qL_positive_c1_gt_c2": float(np.max(top[downward], initial=0.0)),
                "lower_bound_g_per_l": lower_bound,
                "upper_bound_g_per_l": upper_bound,
                "max_principle_violation_g_per_l": max(
                    lower_bound - salt["min_concentration_g_per_l"],
                    salt["max_concentration_g_per_l"] - upper_bound,
                    0.0,
                ),
                "matrix": report,
                "block_2x2": {
                    "min_dJtop_dc1": float(np.min(condensation.top_c1)),
                    "max_dJtop_dc2": float(np.max(condensation.top_c2)),
                    "min_dJbottom_dc1": float(np.min(condensation.bottom_c1)),
                    # Lower-row diagonal contribution is -A dJ-/dc2.
                    "min_minus_dJbottom_dc2": float(np.min(-condensation.bottom_c2)),
                    "min_a": float(np.min(condensation.a)),
                    "min_b": float(np.min(condensation.b)),
                    "min_g": float(np.min(condensation.g)),
                    "max_a_plus_b": float(np.max(condensation.a + condensation.b)),
                },
                "column": {
                    "min_diagonal": float(np.min(operator.diagonal)),
                    "max_off_diagonal": float(
                        max(np.max(operator.lower[:, 1:], initial=-np.inf),
                            np.max(operator.upper[:, :-1], initial=-np.inf))
                    ),
                },
                "salt_relative_balance_residual": salt["salt_balance"]["relative_residual"],
            }
        )

    run = run_coupled(config, logger=_logger(name), step_callback=callback, return_system=True)
    return {
        "config": name,
        "times_day": [r["time_day"] for r in records],
        "steps": records,
        "min_concentration_g_per_l": min(r["min_concentration_g_per_l"] for r in records),
        "max_concentration_g_per_l": max(r["max_concentration_g_per_l"] for r in records),
        "max_principle_max_violation_g_per_l": max(
            r["max_principle_violation_g_per_l"] for r in records
        ),
        "min_matrix_diagonal": min(r["matrix"]["min_diagonal"] for r in records),
        "positive_off_diagonal_count": sum(
            r["matrix"]["positive_off_diagonal_count"] for r in records
        ),
        "max_off_diagonal": max(r["matrix"]["max_off_diagonal"] for r in records),
        "min_row_dominance_margin": min(r["matrix"]["min_row_dominance_margin"] for r in records),
        "min_column_dominance_margin": min(
            r["matrix"]["min_column_dominance_margin"] for r in records
        ),
        "aquitard_sublayers": run["aquitard_sublayers"],
        "aquitard_max_peclet_prime": run["aquitard_max_peclet_prime"],
        "final_masses_kg": run["outputs"][-1]["masses_kg"],
    }


def check_front_variant(name: str) -> dict[str, Any]:
    """Full dispersion tensor or TVD variant of the front case (comparison only)."""
    config = _load(name)
    sources = _bounds_sources(config)
    records: list[dict[str, Any]] = []

    def callback(step, salt, model) -> None:
        report = m_matrix_report(salt["system"]["matrix"])
        lower_bound = min([salt["previous_min_g_per_l"]] + sources)
        upper_bound = max([salt["previous_max_g_per_l"]] + sources)
        records.append(
            {
                "time_day": salt["time_day"],
                "min_concentration_g_per_l": salt["min_concentration_g_per_l"],
                "max_concentration_g_per_l": salt["max_concentration_g_per_l"],
                "max_principle_violation_g_per_l": max(
                    lower_bound - salt["min_concentration_g_per_l"],
                    salt["max_concentration_g_per_l"] - upper_bound,
                    0.0,
                ),
                "positive_off_diagonal_count": report["positive_off_diagonal_count"],
                "max_off_diagonal": report["max_off_diagonal"],
                "min_row_dominance_margin": report["min_row_dominance_margin"],
                "tvd_iterations": salt["tvd_iterations"],
                "salt_relative_balance_residual": salt["salt_balance"]["relative_residual"],
            }
        )

    run = run_coupled(config, logger=_logger(name), step_callback=callback, return_system=True)
    return {
        "config": name,
        "steps": records,
        "min_concentration_g_per_l": min(r["min_concentration_g_per_l"] for r in records),
        "max_concentration_g_per_l": max(r["max_concentration_g_per_l"] for r in records),
        "max_principle_max_violation_g_per_l": max(
            r["max_principle_violation_g_per_l"] for r in records
        ),
        "positive_off_diagonal_count": sum(r["positive_off_diagonal_count"] for r in records),
        "max_off_diagonal": max(r["max_off_diagonal"] for r in records),
        "max_salt_relative_balance_residual": max(
            r["salt_relative_balance_residual"] for r in records
        ),
        "final_c1_g_per_l": run["outputs"][-1]["c1_g_per_l"],
    }


def compare_front_variants(base: dict[str, Any], other: dict[str, Any], label: str) -> dict[str, Any]:
    """Max |c1 difference| at the final output between the upwind case and a variant."""
    run_base = run_coupled(_load(base["config"]))
    c1_base = np.asarray(run_base["outputs"][-1]["c1_g_per_l"])
    c1_other = np.asarray(other["final_c1_g_per_l"])
    return {
        "variant": label,
        "max_abs_c1_difference_final_g_per_l": float(np.max(np.abs(c1_other - c1_base))),
    }


# ---------------------------------------------------------- evaporation
def check_evaporation(name: str = "salt_evaporation.json") -> dict[str, Any]:
    """Closed domain, R = 0, no wells, E > 0: c1 rises, total salt is conserved."""
    config = _load(name)
    flow = FlowModel(config)
    model = TransportModel(config, flow.grid)
    initial_mass = sum(model.masses(flow.h0, flow.H0).values())
    initial_c1 = float(np.mean(model.c1))
    run = run_coupled(config, logger=_logger(name))
    outputs = []
    for output in run["outputs"]:
        mass = sum(output["masses_kg"].values())
        c1 = np.asarray(output["c1_g_per_l"])
        outputs.append(
            {
                "time_day": output["time_day"],
                "mean_c1_g_per_l": float(np.mean(c1)),
                "min_c1_g_per_l": float(np.min(c1)),
                "mean_h_m": float(np.mean(output["h_m"])),
                "total_mass_kg": mass,
                "relative_mass_change": (mass - initial_mass) / initial_mass,
            }
        )
    return {
        "config": name,
        "initial_mean_c1_g_per_l": initial_c1,
        "initial_total_mass_kg": initial_mass,
        "outputs": outputs,
        "max_abs_relative_mass_change": max(abs(o["relative_mass_change"]) for o in outputs),
        "max_salt_relative_balance_residual": max(
            s["salt_balance"]["relative_residual"] for s in run["steps"]
        ),
    }


# --------------------------------------------------------------- column
def check_column(name: str = "salt_column.json") -> dict[str, Any]:
    """Steady aquitard profile and flux versus the analytical solution."""
    settings = json.loads((CONFIGS / name).read_text(encoding="utf-8"))["column"]
    bprime = float(settings["bprime_m"])
    nprime = float(settings["nprime"])
    alpha = float(settings["alphaprime_z_m"])
    dstar = float(settings["Dprime_star_m2_per_day"])
    c1 = float(settings["c1_g_per_l"])
    c2 = float(settings["c2_g_per_l"])
    minimum = int(settings["M_min"])
    counts = [int(value) for value in settings["sublayer_counts"]]
    cases = []
    for peclet in settings["peclet_values"]:
        peclet = float(peclet)
        if peclet * alpha >= bprime:
            raise ValueError("Pe' cannot exceed b'/alpha'_z")
        qL = peclet * nprime * dstar / (bprime - peclet * alpha)
        exact_flux = steady_flux(qL, c1, c2, peclet)
        rule = max(minimum, math.ceil(peclet / 4.0))
        rows = []
        for count in sorted(set(counts + [rule, math.ceil(peclet / 4.0)])):
            arrays = [np.array([value]) for value in (qL, nprime, bprime, alpha, dstar)]
            operator = column_operator(*arrays, count, math.inf)
            rhs = np.zeros((1, count))
            rhs[0, 0] += operator.top_forward[0] * c1
            rhs[0, -1] += operator.bottom_backward[0] * c2
            profile = thomas_solve(operator.lower, operator.diagonal, operator.upper, rhs)[0]
            delta = bprime / count
            centres = (np.arange(count) + 0.5) * delta
            exact = steady_profile(centres, bprime, c1, c2, peclet)
            top = operator.top_forward[0] * c1 - operator.top_backward[0] * profile[0]
            bottom = operator.bottom_forward[0] * profile[-1] - operator.bottom_backward[0] * c2
            rows.append(
                {
                    "M": count,
                    "grid_peclet": peclet / count,
                    "profile_max_abs_error_g_per_l": float(np.max(np.abs(profile - exact))),
                    "J_top_relative_error": (top - exact_flux) / exact_flux,
                    "J_bottom_relative_error": (bottom - exact_flux) / exact_flux,
                    "is_rule_M": count == rule,
                    "is_ceil_peclet_over_4": count == math.ceil(peclet / 4.0),
                }
            )
        doubling = [r for r in rows if r["M"] in counts]
        for coarse, fine in zip(doubling[:-1], doubling[1:]):
            if fine["M"] == 2 * coarse["M"]:
                # Orders are not computed once the flux error reaches rounding level.
                if min(abs(coarse["J_top_relative_error"]), abs(fine["J_top_relative_error"])) > ROUNDING_FLOOR:
                    fine["order_J_top"] = math.log2(
                        abs(coarse["J_top_relative_error"]) / abs(fine["J_top_relative_error"])
                    )
                else:
                    fine["order_J_top"] = None
                fine["order_profile"] = math.log2(
                    coarse["profile_max_abs_error_g_per_l"] / fine["profile_max_abs_error_g_per_l"]
                )
        computed_peclet = float(
            column_peclet(*[np.array([v]) for v in (qL, nprime, bprime, alpha, dstar)])[0]
        )
        cases.append(
            {
                "peclet_prime": peclet,
                "computed_peclet_prime": computed_peclet,
                "qL_m_per_day": qL,
                "exact_J_g_per_m2_day": exact_flux,
                "rule_M": rule,
                "rows": rows,
            }
        )
    return {"config": name, "settings": settings, "cases": cases}


# ------------------------------------------------------------------ main
def run_all(logger: logging.Logger | None = None) -> dict[str, Any]:
    def note(message: str) -> None:
        if logger is not None:
            logger.info(message)

    global LOGGER
    LOGGER = logger
    started = time.perf_counter()
    results: dict[str, Any] = {}
    note("T13 full versus condensed")
    results["t13_full_vs_condensed"] = check_t13()
    note("constant concentration")
    results["constant_concentration"] = check_constant()
    note("salt balance")
    results["salt_balance"] = check_balance()
    note("sharp front: nonnegativity, M-matrix, maximum principle")
    front = check_front()
    results["front_upwind_diagonal"] = front
    note("full dispersion tensor variant")
    full = check_front_variant("salt_front_full_tensor.json")
    note("TVD variant")
    tvd = check_front_variant("salt_front_tvd.json")
    results["front_full_tensor"] = {k: v for k, v in full.items() if k != "final_c1_g_per_l"}
    results["front_tvd_van_leer"] = {k: v for k, v in tvd.items() if k != "final_c1_g_per_l"}
    results["front_variant_differences"] = [
        compare_front_variants(front, full, "full_tensor"),
        compare_front_variants(front, tvd, "tvd_van_leer"),
    ]
    note("evaporation")
    results["evaporation"] = check_evaporation()
    note("aquitard column")
    results["aquitard_column"] = check_column()
    configs = sorted(path.name for path in CONFIGS.glob("salt_*.json"))
    results["metadata"] = {
        "configurations": {
            name: json.loads((CONFIGS / name).read_text(encoding="utf-8")) for name in configs
        },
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

    parser = argparse.ArgumentParser(description="Run the salt property checks.")
    parser.add_argument("--json", type=Path, default=ROOT / "results" / "json" / "salt_2_checks.json")
    parser.add_argument("--log", type=Path, default=ROOT / "results" / "log" / "salt_2_checks.log")
    args = parser.parse_args()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("aquisalt.salt_checks")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(args.log, encoding="utf-8")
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
