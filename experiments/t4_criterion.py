"""Water conservation of T4 independently of the Picard stopping rule.

T4 (configs/t4_balance_3a.json, 20 years, 760 steps) is run
- with the default Picard rule (head change < 1e-8 m, normalized linear residual < 1e-10,
  water-balance relative residual < 1e-10), and
- without the water-balance condition (``picard_balance_tol`` = null) for the head-change and
  linear-residual tolerance tol = 1e-6, 1e-8, 1e-10, 1e-12 (the same value for both).

Per step and run:
- package water balance: storage change - external flows (m3) and its relative value
  (``aquisalt.balance.water_balance``; denominator: well extraction of the step);
- algebraic balance from the inter-cell flows: per cell storage change - (face flows in - out
  + boundary + recharge - evaporation - wells -/+ leakage), (a) with the flows of the solved
  linear system (conductances and evaporation at the system head) and (b) with all flows at the
  final heads of the step; max |cell residual| and the global sum, both relative to the gross
  water turnover of the step (sum of |terms| x dt). The interior face flows enter two cells with
  opposite sign; their contribution to the global sum is reported separately;
- salt balance residual of the step (transport, T14) and Picard iterations.
A run whose Picard iteration fails is recorded with the failure time and message.

Output: results/json/t4_criterion.json, results/log/t4_criterion.log.
"""

from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save


def _cell_balance(model, fluxes: dict[str, np.ndarray], old_h, h, old_H, H, dt: float) -> dict[str, float]:
    """Per-cell algebraic water balance (m3 per step) from the given flows (m3/day)."""
    area = model.grid.area_m2
    residuals = []
    interior = 0.0
    gross = 0.0
    for layer, old, new, storage in (("upper", old_h, h, model.Sy), ("lower", old_H, H, model.S2)):
        east = fluxes[f"{layer}_east_face_m3_per_day"]
        north = fluxes[f"{layer}_north_face_m3_per_day"]
        face = np.zeros(model.grid.shape)
        face[:, :-1] -= east
        face[:, 1:] += east
        face[:-1, :] -= north
        face[1:, :] += north
        interior += float(np.sum(face))
        net = face.copy()
        boundary = {side: fluxes[f"{layer}_{side}_boundary_m3_per_day"] for side in ("west", "east", "south", "north")}
        net[:, 0] += boundary["west"]
        net[:, -1] += boundary["east"]
        net[0, :] += boundary["south"]
        net[-1, :] += boundary["north"]
        well = fluxes[f"{layer}_well_m3_per_day"]
        net -= well
        if layer == "upper":
            net += fluxes["recharge_m3_per_day"] - fluxes["evaporation_m3_per_day"]
            net -= fluxes["qL_m3_per_day"]
            gross += float(np.sum(np.abs(fluxes["recharge_m3_per_day"])) + np.sum(np.abs(fluxes["evaporation_m3_per_day"])))
        else:
            net += fluxes["qL_m3_per_day"]
        change = storage * (new - old) * area / dt
        residuals.append((change - net) * dt)
        gross += float(sum(np.sum(np.abs(v)) for v in boundary.values()) + np.sum(np.abs(well)) + np.sum(np.abs(change)))
    gross *= dt
    cell = np.concatenate([r.ravel() for r in residuals])
    total = float(np.sum(cell))
    return {
        "max_abs_cell_residual_m3": float(np.max(np.abs(cell))),
        "global_sum_residual_m3": total,
        "interior_face_sum_m3": interior * dt,
        "gross_turnover_m3": gross,
        "max_abs_cell_residual_relative": float(np.max(np.abs(cell))) / gross,
        "global_sum_residual_relative": abs(total) / gross,
    }


def run_case(label: str, config: dict[str, Any]) -> dict[str, Any]:
    from aquisalt.coupling import run_coupled
    from aquisalt.flow import FlowModel, evaporation_rate

    started = time.perf_counter()
    model = FlowModel(config)
    ev = config["forcing"]["evaporation"]
    rows: list[dict[str, Any]] = []

    def record(step: dict[str, Any], salt: dict[str, Any], transport) -> None:
        dt = step["dt_day"]
        h, H, old_h, old_H = step["h"], step["H"], step["old_h"], step["old_H"]
        system = _cell_balance(model, step["fluxes"], old_h, h, old_H, H, dt)
        final = model._face_fluxes(h, H, model.K1 * (h - model.z1))
        area = model.grid.area_m2
        final.update({
            "qL_m3_per_day": step["fluxes"]["qL_m3_per_day"],
            "recharge_m3_per_day": step["fluxes"]["recharge_m3_per_day"],
            "evaporation_m3_per_day": evaporation_rate(h, model.zs, float(ev["E0_m_per_day"]),
                                                       float(ev["delta_critical_m"]), float(ev["nu"])) * area,
            "upper_well_m3_per_day": step["fluxes"]["upper_well_m3_per_day"],
            "lower_well_m3_per_day": step["fluxes"]["lower_well_m3_per_day"],
        })
        at_final = _cell_balance(model, final, old_h, h, old_H, H, dt)
        water = step["log"]["water_balance"]
        balance = salt["salt_balance"]
        wells_salt = balance["wells_extracted_salt_kg"]
        rows.append({
            "time_day": step["time_day"],
            "dt_day": dt,
            "picard_iterations": step["log"]["picard_iterations"],
            "max_head_change_m": step["log"]["max_head_change_m"],
            "normalized_linear_residual": step["log"]["normalized_linear_residual"],
            "package_water_residual_m3": water["residual_m3"],
            "package_water_relative_residual": abs(water["residual_m3"]) / water["wells_extracted_m3"],
            "algebraic_system_flows": system,
            "algebraic_final_heads": at_final,
            "salt_residual_kg": balance["residual_kg"],
            "salt_relative_residual": abs(balance["residual_kg"]) / wells_salt if wells_salt > 0 else None,
        })

    failure = None
    try:
        run_coupled(config, step_callback=record)
    except RuntimeError as error:
        failure = {"after_time_day": rows[-1]["time_day"] if rows else 0.0, "message": str(error)}

    def peak(key, sub=None):
        values = [abs(r[key][sub]) if sub else abs(r[key]) for r in rows if (r[key] if not sub else r[key][sub]) is not None]
        return max(values) if values else None

    summary = {
        "steps": len(rows),
        "failure": failure,
        "picard_iterations_total": int(sum(r["picard_iterations"] for r in rows)),
        "picard_iterations_max": int(max(r["picard_iterations"] for r in rows)) if rows else None,
        "max_package_water_relative_residual": peak("package_water_relative_residual"),
        "max_package_water_residual_m3": peak("package_water_residual_m3"),
        "max_salt_relative_residual": peak("salt_relative_residual"),
    }
    for name in ("algebraic_system_flows", "algebraic_final_heads"):
        for sub in ("max_abs_cell_residual_relative", "global_sum_residual_relative", "max_abs_cell_residual_m3",
                    "global_sum_residual_m3", "interior_face_sum_m3"):
            summary[f"max|{name}|{sub}"] = peak(name, sub)
    return {"label": label, "summary": summary, "rows": rows, "wall_time_s": time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description="T4 conservation independent of the Picard rule.")
    parser.add_argument("--config", default="t4_criterion.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t4_criterion.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t4_criterion.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t4_criterion", args.log)
    try:
        settings = load(args.config)
        base = load(settings["base_config"])
        cases: dict[str, dict[str, Any]] = {}
        default = copy.deepcopy(base)
        default["time"].update(settings["default_rule"])
        default["time"]["max_picard_iterations"] = int(settings["max_picard_iterations"])
        cases["default_rule"] = default
        for tol in settings["tolerances"]:
            config = copy.deepcopy(base)
            config["time"].update({"picard_head_change_tol_m": float(tol), "picard_residual_tol": float(tol),
                                   "picard_balance_tol": None,
                                   "max_picard_iterations": int(settings["max_picard_iterations"])})
            cases[f"no_balance_tol_{tol:g}"] = config
        with ProcessPoolExecutor(max_workers=int(settings["parallel_processes"])) as pool:
            futures = {k: pool.submit(run_case, k, c) for k, c in cases.items()}
            results = {k: f.result() for k, f in futures.items()}
        for k, r in results.items():
            note(logger, f"{k}: {r['summary']}")
        save(args.json, {"description": settings["description"], "cases": results,
                         "picard_rule_source": "aquisalt/flow.py, FlowModel._advance (config keys time.picard_*)"},
             settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
