"""Series 14c: salt masses of the base scenario, no new simulation.

Masses come from t14a_base_models.json (series 14a). The change of the aquitard salt is the net salt
through its upper face minus the net salt through its lower face. c2 of the well cell at 1 and 5 years
is not in that file; it is read from the stored runs of t14a_runs, whose value at 20 years is compared
with the file.

Output: results/json/t14c_base_masses.json, results/csv/t14c_base_masses.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._common import JSON_DIR, LOG_DIR, ROOT, close_logger, load, logger_for, note, save
from .t14a_base_models import stored_run
from .t14a_runs import stage_configs


def main() -> None:
    parser = argparse.ArgumentParser(description="Series 14c: masses of the base scenario.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="cache of t14a_runs")
    parser.add_argument("--out-dir", type=Path, default=JSON_DIR)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "results/csv")
    parser.add_argument("--log", type=Path, default=LOG_DIR / "t14c_base_masses.log")
    args = parser.parse_args()
    started, settings = time.perf_counter(), load("t14c_base_masses.json")
    logger = logger_for("t14c_base_masses", args.log)
    try:
        source = json.loads((JSON_DIR / settings["source"]).read_text(encoding="utf-8"))
        runs_file = json.loads((JSON_DIR / settings["source_runs"]).read_text(encoding="utf-8"))
        table = {(r["time_day"], r["model"], r["region"]): r for r in source["rows"]}
        config = stage_configs("base")[1]["base"]
        well, check = {}, {}
        for m in settings["models"]:
            run = stored_run(args.cache_dir, "base", m, config)
            t, c = np.asarray(run["well_time_day"]), np.asarray(run["well_c2_g_per_l"])
            for day in settings["days"]:
                k = int(np.argmin(np.abs(t - day)))
                if abs(t[k] - day) > 1e-6:
                    raise ValueError(f"no step ends at {day} days")
                well[day, m] = float(c[k])
            check[m] = abs(well[settings["days"][-1], m] - source["well"][m]["c2_end_g_per_l"])
        rows, ratios = [], []
        for region in settings["regions"]:
            for day in settings["days"]:
                base = table[day, "M0", region]["dm2_kg"]
                for m in settings["models"]:
                    r = table[day, m, region]
                    rows.append({"region": region, "time_day": day, "years": day / 365.0, "model": m, "dm2_kg": r["dm2_kg"], "gross_lower_kg": r["gross_lower_kg"], "gross_upper_kg": r["gross_upper_kg"],
                                 "aquitard_change_kg": r["net_upper_kg"] - r["net_lower_kg"], "net_upper_kg": r["net_upper_kg"], "net_lower_kg": r["net_lower_kg"], "c2_well_g_per_l": well[day, m],
                                 "dm2_over_gross_upper": r["dm2_kg"] / r["gross_upper_kg"], "gross_lower_over_gross_upper": r["gross_lower_kg"] / r["gross_upper_kg"]})
                ratios.append({"region": region, "time_day": day, "dm2_M0_kg": base, "dm2_M0_over_scale": table[day, "M0", region]["dm2_M0_over_scale"], "eps_Delta_defined": table[day, "M0", region]["eps_Delta_defined"],
                               **{f"{m}_over_M0": table[day, m, region]["dm2_kg"] / base if base > 0.0 else None for m in settings["models"][1:]}})
        quality = {m: {k: r[k] for k in ("max_water_relative_residual", "max_salt_relative_residual", "steps", "M_final")} for m, r in runs_file["runs"]["base"].items()}
        save(args.out_dir / "t14c_base_masses.json", {"description": settings["description"], "quantities": settings["quantities"], "rows": rows, "ratios_to_M0": ratios,
                                                      "c2_well_difference_from_t14a": check, "run_quality": quality}, settings, started)
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        with (args.csv_dir / "t14c_base_masses.csv").open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            note(logger, f"{r['region']} {r['years']:g} y {r['model']}: dm2 {r['dm2_kg']:.4e}, gross below {r['gross_lower_kg']:.4e}, gross above {r['gross_upper_kg']:.4e}, aquitard {r['aquitard_change_kg']:.4e} kg, c2 well {r['c2_well_g_per_l']:.5f}")
        for r in ratios:
            note(logger, str(r))
        note(logger, f"c2 well against t14a: {check}")
    finally:
        close_logger(logger)


if __name__ == "__main__":
    main()
