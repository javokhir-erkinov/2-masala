"""T11b sensitivity to sand porosity and alpha_L (not a fit).

For every sand porosity and alpha_L of configs/t11b_sensitivity_4a.json the flux-inlet
reference (Laplace, de Hoog; Euler as a check) gives C/C0 at 38 days for the low velocity
and the peak C/C0 for the high-velocity pulse. The result states only whether the text
values (0.35 and 0.72) fall inside the range of the family.

Output: results/json/t11b_sensitivity_4a.json, results/log/t11b_sensitivity_4a.log.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np

from ._common import JSON_DIR, LOG_DIR, close_logger, load, logger_for, note, save
from .t11b_sudicky_3a import features, output_days, reference


def main() -> None:
    parser = argparse.ArgumentParser(description="T11b sensitivity to sand porosity and alpha_L.")
    parser.add_argument("--config", default="t11b_sensitivity_4a.json")
    parser.add_argument("--json", type=Path, default=JSON_DIR / "t11b_sensitivity_4a.json")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t11b_sensitivity_4a.log")
    args = parser.parse_args()
    started = time.perf_counter()
    logger = logger_for("t11b_4a", args.log)
    try:
        settings = load(args.config)
        base = load(settings["base_config"])
        cases = {case["name"]: case for case in base["cases"]}
        rows = []
        for porosity in settings["sand_porosity"]:
            for alpha in settings["alpha_L_m"]:
                config = copy.deepcopy(base)
                config["laboratory"]["sand_porosity"] = porosity
                row = {"sand_porosity": porosity, "alpha_L_m": alpha}
                for name in ("low", "high"):
                    case = cases[name]
                    times = output_days(case)
                    values = reference(config, case, times, alpha)
                    check = reference(config, case, times, alpha, method="euler")
                    row[name] = {
                        "features": features(config, case, times, values),
                        "dehoog_minus_euler_max_abs": float(np.max(np.abs(values - check))),
                    }
                rows.append(row)
                note(logger, f"T11b-4a n={porosity} aL={alpha}: low end {row['low']['features']['C_over_C0_at_end']:.4f}, "
                     f"high peak {row['high']['features']['peak_C_over_C0']:.4f}")
        low = [r["low"]["features"]["C_over_C0_at_end"] for r in rows]
        high = [r["high"]["features"]["peak_C_over_C0"] for r in rows]
        text = settings["text_values"]
        summary = {
            "low_C_over_C0_at_38_day_range": [min(low), max(low)],
            "high_peak_range": [min(high), max(high)],
            "text_low_inside": bool(min(low) <= text["low_C_over_C0_at_38_day"] <= max(low)),
            "text_high_inside": bool(min(high) <= text["high_peak_C_over_C0"] <= max(high)),
        }
        note(logger, f"T11b-4a summary: {summary}")
        save(args.json, {"description": settings["description"], "rows": rows, "summary": summary,
                         "text_values": text, "method": "flux-inlet reference, de Hoog (Euler check)"}, settings, started)
        note(logger, f"written to {args.json}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
