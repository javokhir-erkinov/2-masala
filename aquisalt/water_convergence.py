"""Physical-parameter water benchmark and spatial-convergence report."""

from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import __version__ as scipy_version
from scipy.special import exp1, k0

from .analytical import hantush_jacob_well_function, theis_well_function
from .flow import run_simulation
from .grid import Grid
from .params import load_config


ROOT = Path(__file__).resolve().parents[1]
RADII_M = (100.0, 200.0, 500.0, 1000.0)
TIMES_DAY = (1.0, 10.0, 100.0)
SPACINGS_M = (100.0, 50.0, 25.0, 12.5)
QUADRATURE_ORDER = 8
TIME_CHECK_RADII_M = (200.0, 500.0, 1000.0)


def _analytic_drawdown(
    kind: str, distance_m: float, time_day: float, config: dict[str, Any]
) -> float:
    fields = config["fields"]
    well = config["forcing"]["wells"][0]
    transmissivity = float(fields["T2_m2_per_day"])
    storage = float(fields["S2"])
    rate = float(well["rate_m3_per_day"])
    u = distance_m * distance_m * storage / (4.0 * transmissivity * time_day)
    if kind == "hantush":
        leakance_length = math.sqrt(
            transmissivity
            * float(fields["bprime_m"])
            / float(fields["Kprime_m_per_day"])
        )
        well_function = hantush_jacob_well_function(u, distance_m / leakance_length)
    else:
        well_function = theis_well_function(u)
    return rate * well_function / (4.0 * math.pi * transmissivity)


def _cell_average_drawdown(
    kind: str,
    x_centre_m: float,
    y_centre_m: float,
    dx_m: float,
    dy_m: float,
    time_day: float,
    config: dict[str, Any],
    quadrature_nodes: np.ndarray,
    quadrature_weights: np.ndarray,
) -> float:
    well = config["forcing"]["wells"][0]
    x_nodes = x_centre_m + 0.5 * dx_m * quadrature_nodes
    y_nodes = y_centre_m + 0.5 * dy_m * quadrature_nodes
    integral = 0.0
    for y_index, y_node in enumerate(y_nodes):
        for x_index, x_node in enumerate(x_nodes):
            distance = math.hypot(
                float(x_node) - float(well["x_m"]),
                float(y_node) - float(well["y_m"]),
            )
            integral += (
                quadrature_weights[x_index]
                * quadrature_weights[y_index]
                * _analytic_drawdown(kind, distance, time_day, config)
            )
    return integral / 4.0


def _config_name(kind: str, spacing_m: float) -> str:
    spacing = f"{spacing_m:g}".replace(".", "_")
    return f"benchmark_{kind}_S1e-4_dx{spacing}.json"


def _run_grid_case(
    config_path: Path, kind: str, logger: logging.Logger
) -> dict[str, Any]:
    config = load_config(config_path)
    grid = Grid.from_config(config)
    started = time.perf_counter()
    result = run_simulation(config, store_fluxes=False, logger=logger)
    wall_seconds = time.perf_counter() - started
    well = config["forcing"]["wells"][0]
    initial_head = float(config["initial"]["H_m"])
    outputs = {float(item["time_day"]): item for item in result["outputs"]}
    nodes, weights = leggauss(QUADRATURE_ORDER)
    records: list[dict[str, Any]] = []

    for radius_m in RADII_M:
        row, column = grid.nearest_cell(
            float(well["x_m"]) + radius_m, float(well["y_m"])
        )
        dx_m = float(grid.dx_m[column])
        dy_m = float(grid.dy_m[row])
        centre_x = float(grid.x_centres_m[column])
        centre_y = float(grid.y_centres_m[row])
        radius_cells = column - grid.nearest_cell(
            float(well["x_m"]), float(well["y_m"])
        )[1]
        for time_day in TIMES_DAY:
            output = outputs[time_day]
            H = np.asarray(output["H_m"], dtype=float)
            well_row, well_column = grid.nearest_cell(
                float(well["x_m"]), float(well["y_m"])
            )
            sample_heads = (
                H[row, column],
                H[row, well_column - radius_cells],
                H[row + radius_cells, well_column],
                H[row - radius_cells, well_column],
            )
            numerical = initial_head - float(np.mean(sample_heads))
            analytical_point = _analytic_drawdown(
                kind, radius_m, time_day, config
            )
            analytical_cell = _cell_average_drawdown(
                kind,
                centre_x,
                centre_y,
                dx_m,
                dy_m,
                time_day,
                config,
                nodes,
                weights,
            )
            abs_point = abs(numerical - analytical_point)
            abs_cell = abs(numerical - analytical_cell)
            records.append(
                {
                    "r_m": radius_m,
                    "t_day": time_day,
                    "near_point_source": radius_m == 100.0,
                    "numerical_drawdown_m": numerical,
                    "point_analytical_drawdown_m": analytical_point,
                    "point_signed_err_m": numerical - analytical_point,
                    "cell_average_signed_err_m": numerical - analytical_cell,
                    "signed_error_convention": "+ means the model gives more drawdown than the reference",
                    "point_abs_err_m": abs_point,
                    "point_rel_err": abs_point / abs(analytical_point),
                    "cell_average_analytical_drawdown_m": analytical_cell,
                    "cell_average_abs_err_m": abs_cell,
                    "cell_average_rel_err": abs_cell / abs(analytical_cell),
                    "error_formula": "abs_err = abs(numerical drawdown - analytical drawdown), m",
                    "relative_error_formula": "rel_err = abs_err / analytical drawdown at the same r and t",
                    "normalization_drawdown_m": analytical_point,
                    "cell_average_normalization_drawdown_m": analytical_cell,
                }
            )

    max_balance = max(
        float(step["relative_balance_residual"]) for step in result["steps"]
    )
    return {
        "configuration": config,
        "metadata": result["metadata"],
        "grid_shape": result["grid_shape"],
        "cell_count": grid.size,
        "max_relative_water_balance_residual": max_balance,
        "max_abs_water_balance_residual_m3": max(
            abs(float(step["water_balance_residual_m3"])) for step in result["steps"]
        ),
        "max_picard_iterations": max(
            int(step["picard_iterations"]) for step in result["steps"]
        ),
        "max_normalized_linear_residual": max(
            float(step["normalized_linear_residual"]) for step in result["steps"]
        ),
        "time_steps": {
            "count": len(result["steps"]),
            "dt_day": [float(step["dt_day"]) for step in result["steps"]],
            "end_day": [float(step["time_day"]) for step in result["steps"]],
            "max_growth_ratio": max(
                float(b["dt_day"]) / float(a["dt_day"])
                for a, b in zip(result["steps"][:-1], result["steps"][1:])
            ),
        },
        "solver_stats": result["solver_stats"],
        "wall_seconds": wall_seconds,
        "records": records,
    }


def _record(case: dict[str, Any], radius_m: float, time_day: float) -> dict[str, Any]:
    return next(
        row
        for row in case["records"]
        if row["r_m"] == radius_m and row["t_day"] == time_day
    )


def _time_step_check(cases: dict[str, Any], kind: str) -> dict[str, Any]:
    """Compare the finest grid at the base and at the halved time-step schedule."""
    base = cases[f"{kind}_dx12.5"]
    fine_time = cases[f"{kind}_dx12.5_dtfine"]
    coarser_grid = cases[f"{kind}_dx25"]
    rows = []
    for radius_m in TIME_CHECK_RADII_M:
        for time_day in TIMES_DAY:
            s_base = float(_record(base, radius_m, time_day)["numerical_drawdown_m"])
            s_fine = float(
                _record(fine_time, radius_m, time_day)["numerical_drawdown_m"]
            )
            s_coarse = float(
                _record(coarser_grid, radius_m, time_day)["numerical_drawdown_m"]
            )
            time_difference = abs(s_base - s_fine)
            grid_difference = abs(s_base - s_coarse)
            analytic_error = float(_record(base, radius_m, time_day)["point_abs_err_m"])
            rows.append(
                {
                    "r_m": radius_m,
                    "t_day": time_day,
                    "drawdown_base_dt_m": s_base,
                    "drawdown_half_dt_m": s_fine,
                    "drawdown_dx25_base_dt_m": s_coarse,
                    "time_difference_m": time_difference,
                    "time_difference_signed_m": s_base - s_fine,
                    "time_difference_rel": time_difference / abs(s_base),
                    "grid_difference_dx25_dx12_5_m": grid_difference,
                    "point_abs_err_dx12_5_m": analytic_error,
                    "ratio_to_grid_difference": time_difference / grid_difference,
                    "ratio_to_point_abs_err": time_difference / analytic_error,
                    "passes_grid_difference_criterion": time_difference
                    < 0.1 * grid_difference,
                    "passes_point_error_criterion": time_difference
                    < 0.1 * analytic_error,
                }
            )
    return {
        "kind": kind,
        "base_schedule": base["configuration"]["time"]["step_schedule"],
        "half_schedule": fine_time["configuration"]["time"]["step_schedule"],
        "base_step_count": base["time_steps"]["count"],
        "half_step_count": fine_time["time_steps"]["count"],
        "time_difference_formula": "abs(s(dx=12.5, base dt) - s(dx=12.5, halved dt)), m",
        "grid_error_formula_primary": "abs(s(dx=12.5) - s(dx=25)), same base dt, m",
        "grid_error_formula_secondary": "point_abs_err at dx=12.5 versus the analytical drawdown, m",
        "criterion": "time_difference < 0.1 * grid error",
        "all_pass_grid_difference_criterion": all(
            row["passes_grid_difference_criterion"] for row in rows
        ),
        "all_pass_point_error_criterion": all(
            row["passes_point_error_criterion"] for row in rows
        ),
        "rows": rows,
    }


def _same_time_steps(cases: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    reference = cases[keys[0]]["time_steps"]
    identical = all(
        cases[key]["time_steps"]["dt_day"] == reference["dt_day"]
        and cases[key]["time_steps"]["end_day"] == reference["end_day"]
        for key in keys
    )
    return {"cases": keys, "bitwise_identical_dt_and_end_times": identical}


def _well_function_identities() -> list[dict[str, Any]]:
    """Independent checks of the quadrature W(u, beta) (relative tolerance 1e-8)."""
    checks = [
        ("W(0.1,0) = E1(0.1)", hantush_jacob_well_function(0.1, 0.0), float(exp1(0.1))),
        ("W(1,0) = E1(1)", hantush_jacob_well_function(1.0, 0.0), float(exp1(1.0))),
        (
            "W(1e-9,2) = 2 K0(2)",
            hantush_jacob_well_function(1e-9, 2.0),
            2.0 * float(k0(2.0)),
        ),
        ("W(0.1,0.5) external value", hantush_jacob_well_function(0.1, 0.5), 1.442195722),
        ("W(1,1) external value", hantush_jacob_well_function(1.0, 1.0), 0.1854748106),
        ("W(0.01,2) external value", hantush_jacob_well_function(0.01, 2.0), 0.2277877455),
    ]
    rows = []
    for label, value, reference in checks:
        relative = abs(value - reference) / abs(reference)
        # External values are quoted to 10 significant digits, so their own
        # rounding (<= 0.5e-9 absolute) is part of the tolerance.
        tolerance = 1e-8
        rows.append(
            {
                "identity": label,
                "quadrature_value": value,
                "reference_value": reference,
                "relative_difference": relative,
                "tolerance_relative": tolerance,
                "passes": relative < tolerance,
            }
        )
    return rows


def _attach_observed_orders(cases: dict[str, Any]) -> None:
    for kind in ("hantush", "theis"):
        for radius_m in RADII_M:
            for time_day in TIMES_DAY:
                previous_point: float | None = None
                previous_cell: float | None = None
                for spacing_m in SPACINGS_M:
                    case = cases[f"{kind}_dx{spacing_m:g}"]
                    record = next(
                        item
                        for item in case["records"]
                        if item["r_m"] == radius_m and item["t_day"] == time_day
                    )
                    point_error = float(record["point_abs_err_m"])
                    cell_error = float(record["cell_average_abs_err_m"])
                    if previous_point is not None:
                        record["point_observed_order"] = (
                            math.log2(previous_point / point_error)
                            if point_error > 0
                            else None
                        )
                        record["cell_average_observed_order"] = (
                            math.log2(previous_cell / cell_error)
                            if cell_error > 0 and previous_cell is not None
                            else None
                        )
                    previous_point = point_error
                    previous_cell = cell_error

        for spacing_m in SPACINGS_M:
            case = cases[f"{kind}_dx{spacing_m:g}"]
            relevant = [
                row for row in case["records"] if row["r_m"] != 100.0
            ]
            case["global_error"] = {
                "scope": "r=200,500,1000 m; t=1,10,100 day",
                "point_max_abs_err_m": max(
                    float(row["point_abs_err_m"]) for row in relevant
                ),
                "cell_average_max_abs_err_m": max(
                    float(row["cell_average_abs_err_m"]) for row in relevant
                ),
                "point_max_rel_err": max(
                    float(row["point_rel_err"]) for row in relevant
                ),
                "cell_average_max_rel_err": max(
                    float(row["cell_average_rel_err"]) for row in relevant
                ),
            }
        for coarse_spacing, fine_spacing in zip(
            SPACINGS_M[:-1], SPACINGS_M[1:]
        ):
            coarse = cases[f"{kind}_dx{coarse_spacing:g}"]["global_error"]
            fine = cases[f"{kind}_dx{fine_spacing:g}"]["global_error"]
            fine["point_observed_order"] = math.log2(
                coarse["point_max_abs_err_m"] / fine["point_max_abs_err_m"]
            )
            fine["cell_average_observed_order"] = math.log2(
                coarse["cell_average_max_abs_err_m"]
                / fine["cell_average_max_abs_err_m"]
            )


def _boundary_record(
    short_case: dict[str, Any], long_case: dict[str, Any], kind: str
) -> dict[str, Any]:
    def drawdown(case: dict[str, Any]) -> float:
        record = next(
            row
            for row in case["records"]
            if row["r_m"] == 500.0 and row["t_day"] == 100.0
        )
        return float(record["numerical_drawdown_m"])

    short_drawdown = drawdown(short_case)
    long_drawdown = drawdown(long_case)
    return {
        "kind": kind,
        "r_m": 500.0,
        "t_day": 100.0,
        "L_m": float(short_case["configuration"]["domain"]["length_x_m"]),
        "2L_m": float(long_case["configuration"]["domain"]["length_x_m"]),
        "drawdown_L_m": short_drawdown,
        "drawdown_2L_m": long_drawdown,
        "abs_difference_m": abs(short_drawdown - long_drawdown),
        "relative_difference_pct": 100.0
        * abs(short_drawdown - long_drawdown)
        / abs(long_drawdown),
        "formula": "100 * abs(drawdown_L - drawdown_2L) / abs(drawdown_2L)",
    }


def _git_commit() -> str | None:
    from .flow import _git_commit as git_commit

    return git_commit(ROOT)


def run_benchmarks(output_path: Path, log_path: Path) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("aquisalt.water_convergence")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        cases: dict[str, Any] = {}
        for kind in ("hantush", "theis"):
            for spacing_m in SPACINGS_M:
                key = f"{kind}_dx{spacing_m:g}"
                logger.info("Starting %s", key)
                cases[key] = _run_grid_case(
                    ROOT / "configs" / _config_name(kind, spacing_m), kind, logger
                )
            key = f"{kind}_L320km_dx100"
            logger.info("Starting %s", key)
            cases[key] = _run_grid_case(
                ROOT
                / "configs"
                / f"benchmark_{kind}_S1e-4_L320km_dx100.json",
                kind,
                logger,
            )
            key = f"{kind}_dx12.5_dtfine"
            logger.info("Starting %s", key)
            cases[key] = _run_grid_case(
                ROOT / "configs" / f"benchmark_{kind}_S1e-4_dx12_5_dtfine.json",
                kind,
                logger,
            )
        _attach_observed_orders(cases)
        boundary = [
            _boundary_record(
                cases[f"{kind}_dx100"], cases[f"{kind}_L320km_dx100"], kind
            )
            for kind in ("hantush", "theis")
        ]
        base_schedule_keys = [
            f"{kind}_dx{spacing_m:g}"
            for kind in ("hantush", "theis")
            for spacing_m in SPACINGS_M
        ] + [f"{kind}_L320km_dx100" for kind in ("hantush", "theis")]
        time_step_identity = _same_time_steps(cases, base_schedule_keys)
        time_step_checks = [
            _time_step_check(cases, kind) for kind in ("hantush", "theis")
        ]
        well_function_checks = _well_function_identities()
        result = {
            "metadata": {
                "git_commit": _git_commit(),
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "scipy_version": scipy_version,
                "run_time_utc": datetime.now(timezone.utc).isoformat(),
            },
            "parameters": {
                "radii_m": list(RADII_M),
                "times_day": list(TIMES_DAY),
                "central_spacings_m": list(SPACINGS_M),
                "cell_average_quadrature": "8x8 Gauss-Legendre",
                "point_relative_error_denominator": "analytical drawdown at the same r and t",
            },
            "cases": cases,
            "boundary_effect": boundary,
            "time_step_identity_across_grids": time_step_identity,
            "time_step_error_check": time_step_checks,
            "well_function_identities": well_function_checks,
        }
        with output_path.open("w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        return result
    finally:
        handler.close()
        logger.removeHandler(handler)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the physical-parameter water analytical benchmarks."
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=ROOT / "results" / "json" / "water_1a_convergence.json",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=ROOT / "results" / "log" / "water_1a_convergence.log",
    )
    args = parser.parse_args()
    result = run_benchmarks(args.json, args.log)
    for row in result["boundary_effect"]:
        print(
            f"{row['kind']}: boundary difference "
            f"{row['relative_difference_pct']:.8g}%"
        )
    for check in result["time_step_error_check"]:
        print(
            f"{check['kind']}: time-step check passes "
            f"(grid difference) = {check['all_pass_grid_difference_criterion']}"
        )
    print(
        "identical time steps on all grids: "
        f"{result['time_step_identity_across_grids']['bitwise_identical_dt_and_end_times']}"
    )


if __name__ == "__main__":
    main()
