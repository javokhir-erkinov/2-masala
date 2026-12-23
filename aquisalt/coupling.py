"""Sequential water-salt coupling: water step n -> n+1, then salt with that step's flows."""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray
from scipy import __version__ as scipy_version

from .flow import FlowModel, _git_commit
from .params import load_config
from .transport import TransportModel


FloatArray = NDArray[np.float64]


def water_consistency(model: FlowModel, step: dict[str, Any]) -> float:
    """Max per-cell |storage change - net inflow| (m3/day) relative to the largest gross flow.

    The denominator is the largest absolute face, boundary, well, leakage, recharge,
    evaporation or storage flow of the step (net flows tend to zero near steady
    state, gross flows do not). This is the residual that the salt step sees: it is
    zero up to the linear-solver residual when the flows are those of the solved
    water system.
    """
    fluxes = step["fluxes"]
    dt = step["dt_day"]
    area = model.grid.area_m2
    terms = []
    residuals = []
    for layer, old, new, storage in (
        ("upper", step["old_h"], step["h"], model.Sy),
        ("lower", step["old_H"], step["H"], model.S2),
    ):
        net = np.zeros(model.grid.shape)
        east = fluxes[f"{layer}_east_face_m3_per_day"]
        north = fluxes[f"{layer}_north_face_m3_per_day"]
        net[:, :-1] -= east
        net[:, 1:] += east
        net[:-1, :] -= north
        net[1:, :] += north
        net[:, 0] += fluxes[f"{layer}_west_boundary_m3_per_day"]
        net[:, -1] += fluxes[f"{layer}_east_boundary_m3_per_day"]
        net[0, :] += fluxes[f"{layer}_south_boundary_m3_per_day"]
        net[-1, :] += fluxes[f"{layer}_north_boundary_m3_per_day"]
        net -= fluxes[f"{layer}_well_m3_per_day"]
        if layer == "upper":
            net += fluxes["recharge_m3_per_day"] - fluxes["evaporation_m3_per_day"]
            net -= fluxes["qL_m3_per_day"]
        else:
            net += fluxes["qL_m3_per_day"]
        change = storage * (new - old) * area / dt
        residuals.append(np.abs(change - net))
        terms.append(np.abs(change))
        for key, values in fluxes.items():
            if key.endswith("m3_per_day") and values.size:
                terms.append(np.abs(values))
    scale = max(max(float(np.max(term)) for term in terms), 1e-300)
    return float(max(float(np.max(item)) for item in residuals) / scale)


def set_density_mean(flow: FlowModel, transport: TransportModel) -> None:
    """Pass the current concentrations to the density leakage term (if it is on).

    Aquifer columns (default): c1, c2 and the mean of the aquitard sublayer profile.
    Otherwise (6a expression) one mean: "aquifers" (c1 + c2)/2 or "aquitard" the profile mean."""
    if flow.density is None:
        return
    if flow.aquifer_columns:
        # c1, c2 and the aquitard profile mean, each from the step start
        shape = flow.grid.shape
        flow.density_columns = {
            "c1": np.asarray(transport.c1, dtype=float).reshape(shape).copy(),
            "c2": np.asarray(transport.c2, dtype=float).reshape(shape).copy(),
            "cprime_mean": np.mean(transport.cprime, axis=1).reshape(shape),
        }
        return
    if str(flow.density.get("c_mean", "aquifers")) == "aquitard":
        flow.density_c_mean = np.mean(transport.cprime, axis=1).reshape(flow.grid.shape)
    else:
        flow.density_c_mean = 0.5 * (transport.c1 + transport.c2).reshape(flow.grid.shape)


def run_coupled(
    config: dict[str, Any],
    logger: logging.Logger | None = None,
    step_callback: Callable[[dict[str, Any], dict[str, Any], TransportModel], None] | None = None,
    return_system: bool = False,
) -> dict[str, Any]:
    """Run water and salt together; outputs only at the exact requested times."""
    flow = FlowModel(config)
    transport = TransportModel(config, flow.grid, logger=logger)
    if logger is not None:
        logger.info(
            "coupled run %s: aquitard scheme %s, sublayers start at M=%d (rule %s); raised to "
            "at least ceil(max Pe'/4) over all columns when a step needs it",
            config.get("name", ""),
            transport.aquitard_scheme,
            transport.sublayers,
            transport.M_rule,
        )
    outputs: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    cumulative_wells = 0.0
    cumulative_residual = 0.0
    set_density_mean(flow, transport)
    for step in flow.iterate_steps(transport_fluxes=True):
        consistency = water_consistency(flow, step)
        salt = transport.advance(step, return_system=return_system)
        set_density_mean(flow, transport)  # start-of-step value for the next water step
        if step_callback is not None:
            step_callback(step, salt, transport)
        balance = salt["salt_balance"]
        # T14 with three denominators: step well salt (in balance), well salt
        # accumulated since t = 0, and total salt mass (in balance).
        cumulative_wells += balance["wells_extracted_salt_kg"]
        cumulative_residual += balance["residual_kg"]
        record_cumulative = {
            "cumulative_wells_extracted_salt_kg": cumulative_wells,
            "cumulative_residual_kg": cumulative_residual,
            "relative_residual_to_cumulative_wells": (
                abs(balance["residual_kg"]) / cumulative_wells if cumulative_wells > 0 else None
            ),
        }
        record = {
            "salt_balance_cumulative": record_cumulative,
            "time_day": salt["time_day"],
            "dt_day": salt["dt_day"],
            "picard_iterations": step["log"]["picard_iterations"],
            "water_relative_balance_residual": step["log"]["relative_balance_residual"],
            "water_cell_consistency_residual": consistency,
            "sublayers": salt["sublayers"],
            "max_peclet_prime": salt["max_peclet_prime"],
            "tvd_iterations": salt["tvd_iterations"],
            "salt_relative_linear_residual": salt["relative_linear_residual"],
            "min_concentration_g_per_l": salt["min_concentration_g_per_l"],
            "max_concentration_g_per_l": salt["max_concentration_g_per_l"],
            "previous_min_g_per_l": salt["previous_min_g_per_l"],
            "previous_max_g_per_l": salt["previous_max_g_per_l"],
            "salt_balance": balance,
        }
        steps.append(record)
        if logger is not None:
            logger.info(
                "t=%.12g day dt=%.12g day M=%d Pe'=%.4g water_cell=%.3e salt_residual=%.6e kg "
                "(relative=%.6e) c in [%.6g, %.6g]",
                record["time_day"],
                record["dt_day"],
                record["sublayers"],
                record["max_peclet_prime"],
                consistency,
                balance["residual_kg"],
                balance["relative_residual"],
                record["min_concentration_g_per_l"],
                record["max_concentration_g_per_l"],
            )
        if step["is_output"]:
            outputs.append(
                {
                    "time_day": salt["time_day"],
                    "c1_g_per_l": transport.c1.tolist(),
                    "c2_g_per_l": transport.c2.tolist(),
                    "cprime_mean_g_per_l": transport.cprime.mean(axis=1)
                    .reshape(flow.grid.shape)
                    .tolist(),
                    "J_top_g_per_m2_day": salt["J_top_g_per_m2_day"].reshape(flow.grid.shape).tolist(),
                    "J_bottom_g_per_m2_day": salt["J_bottom_g_per_m2_day"]
                    .reshape(flow.grid.shape)
                    .tolist(),
                    "h_m": step["h"].tolist(),
                    "H_m": step["H"].tolist(),
                    "masses_kg": transport.masses(step["h"], step["H"]),
                }
            )
    return {
        "output_times_day": [float(value) for value in config["time"]["output_days"]],
        "outputs": outputs,
        "steps": steps,
        "aquitard_sublayers": transport.sublayers,
        "aquitard_max_peclet_prime": transport.max_peclet,
        "aquitard_scheme": transport.aquitard_scheme,
        "aquitard_scheme_role": "comparison" if transport.aquitard_scheme == "upwind" else "standard",
        "aquitard_M_rule": transport.sublayer_report(),
        "water_solver_stats": dict(flow.solver_stats),
        "metadata": metadata(config),
    }


def metadata(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "configuration": config,
        "git_commit": _git_commit(Path.cwd()),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy_version,
        "run_time_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run a coupled aquisalt water-salt configuration.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"aquisalt.coupled.{args.json.stem}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(args.log, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        result = run_coupled(load_config(args.config), logger=logger)
    finally:
        handler.close()
        logger.removeHandler(handler)
    with args.json.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
