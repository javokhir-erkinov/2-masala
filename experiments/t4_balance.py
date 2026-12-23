"""T4: water and salt balance of every step over 20 years (base scenario with salt).

Residuals (absolute and relative) per step:
  water: storage change - external flows (m3); denominator: volume extracted by the
         wells in the step;
  salt:  T14 residual (kg); denominator: salt mass extracted by the wells in the step.
The figure is drawn separately from the JSON (``experiments/f_t4_balance.py``).

Output: results/json/t4_balance.json, results/log/t4_balance.log.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from aquisalt.coupling import run_coupled
from aquisalt.params import validate_config

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save


def main() -> None:
    parser = argparse.ArgumentParser(description="T4: per-step water and salt balance over 20 years.")
    parser.add_argument("--config", default="t4_balance.json")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    stem = Path(args.config).stem
    args.json = args.json or JSON_DIR / f"{stem}.json"
    args.log = args.log or LOG_DIR / f"{stem}.log"
    started = time.perf_counter()
    config = load(args.config)
    validate_config(config)
    logger = logger_for("t4", args.log)
    rows: list[dict[str, Any]] = []

    def record(step: dict[str, Any], salt: dict[str, Any], transport) -> None:
        water = step["log"]["water_balance"]
        balance = salt["salt_balance"]
        wells_salt = balance["wells_extracted_salt_kg"]
        rows.append(
            {
                "time_day": step["time_day"],
                "dt_day": step["dt_day"],
                "water_residual_m3": water["residual_m3"],
                "water_wells_extracted_m3": water["wells_extracted_m3"],
                "water_relative_residual": abs(water["residual_m3"]) / water["wells_extracted_m3"],
                "salt_residual_kg": balance["residual_kg"],
                "salt_wells_extracted_kg": wells_salt,
                "salt_relative_residual": abs(balance["residual_kg"]) / wells_salt if wells_salt > 0 else None,
                "salt_total_mass_kg": balance.get("total_mass_kg"),
            }
        )

    try:
        result = run_coupled(config, logger=logger, step_callback=record)
        water_rel = [r["water_relative_residual"] for r in rows]
        salt_rel = [r["salt_relative_residual"] for r in rows if r["salt_relative_residual"] is not None]
        summary = {
            "steps": len(rows),
            "max_abs_water_residual_m3": max(abs(r["water_residual_m3"]) for r in rows),
            "max_water_relative_residual": max(water_rel),
            "max_abs_salt_residual_kg": max(abs(r["salt_residual_kg"]) for r in rows),
            "max_salt_relative_residual": max(salt_rel),
            "time_of_max_salt_relative_residual_day": max(rows, key=lambda r: r["salt_relative_residual"] or 0.0)[
                "time_day"
            ],
            "min_salt_wells_extracted_kg": min(r["salt_wells_extracted_kg"] for r in rows),
            "steps_with_salt_relative_residual_ge_1e-10": sum(1 for v in salt_rel if v >= 1e-10),
            "steps_with_water_relative_residual_ge_1e-10": sum(1 for v in water_rel if v >= 1e-10),
            "aquitard_sublayers": result["aquitard_sublayers"],
            "aquitard_max_peclet_prime": result["aquitard_max_peclet_prime"],
            "min_concentration_g_per_l": min(s["min_concentration_g_per_l"] for s in result["steps"]),
        }
        if "aquitard_M_rule" in result:
            summary["aquitard_M_rule"] = result["aquitard_M_rule"]
        note(logger, f"T4 summary: {summary}")
        save(
            args.json,
            {
                "description": "T4 per-step balance residuals; relative = |residual| / well extraction of the step",
                "summary": summary,
                "rows": rows,
                "final_masses_kg": result["outputs"][-1]["masses_kg"],
            },
            config,
            started,
        )
        note(logger, f"T4 written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
